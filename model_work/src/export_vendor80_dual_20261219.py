#!/usr/bin/env python3
"""Export dual-class (0=fire, 1=smoke) YOLOv8n to Drop-in vendor80 ONNX (ch7=fire, ch8=smoke).

Output ABI matches K230 `single_owner_vision.cc` 100%:
  - Input:  [1, 3, 640, 640] float32 (0..1) -> nncase quantizes uint8 input
  - Output: [1, 84, 8400] float32
      * channels 0..3: bbox (cx, cy, w, h)
      * channel 7 (COCO slot 3): fire   (100% Drop-in with existing C++!)
      * channel 8 (COCO slot 4): smoke  (optional dual-class channel!)
      * all remaining 78 class channels: strictly 0.0
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from PIL import Image

from eval_board_parity_20261219 import decode_fire_boxes, preprocess_image, sha256_file

FIRE_OUT_CH = 7
SMOKE_OUT_CH = 8


def adapt_dual_to_vendor80(src_onnx: Path, dst_onnx: Path, overwrite: bool = False) -> dict[str, Any]:
    if dst_onnx.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite: {dst_onnx}")
    model = onnx.load(str(src_onnx))
    graph = model.graph
    if len(graph.output) != 1:
        raise ValueError(f"Expected 1 output, got {len(graph.output)}")
    orig_out = graph.output[0]
    orig_name = orig_out.name
    dims = [d.dim_value for d in orig_out.type.tensor_type.shape.dim]
    if len(dims) != 3 or dims[1] != 6:
        raise ValueError(f"Expected dual-class [1, 6, N] ONNX output, got {dims}")
    n_anchors = dims[2]

    # Slice box [0:4], fire [4:5], smoke [5:6], pad zeros: [3 zeros (ch4..6)] + fire(ch7) + smoke(ch8) + [75 zeros (ch9..83)]
    inits = [
        helper.make_tensor("v80_s0", TensorProto.INT64, [1], [0]),
        helper.make_tensor("v80_s4", TensorProto.INT64, [1], [4]),
        helper.make_tensor("v80_s5", TensorProto.INT64, [1], [5]),
        helper.make_tensor("v80_s6", TensorProto.INT64, [1], [6]),
        helper.make_tensor("v80_ax1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("v80_z3", TensorProto.FLOAT, [1, 3, n_anchors], np.zeros((1, 3, n_anchors), dtype=np.float32).flatten()),
        helper.make_tensor("v80_z75", TensorProto.FLOAT, [1, 75, n_anchors], np.zeros((1, 75, n_anchors), dtype=np.float32).flatten()),
    ]
    graph.initializer.extend(inits)

    nodes = [
        helper.make_node("Slice", [orig_name, "v80_s0", "v80_s4", "v80_ax1"], ["v80_boxes"], name="v80_slice_boxes"),
        helper.make_node("Slice", [orig_name, "v80_s4", "v80_s5", "v80_ax1"], ["v80_fire"], name="v80_slice_fire"),
        helper.make_node("Slice", [orig_name, "v80_s5", "v80_s6", "v80_ax1"], ["v80_smoke"], name="v80_slice_smoke"),
        helper.make_node(
            "Concat",
            ["v80_boxes", "v80_z3", "v80_fire", "v80_smoke", "v80_z75"],
            ["output0_vendor80"],
            axis=1,
            name="v80_concat_dual",
        ),
    ]
    graph.node.extend(nodes)

    new_out = helper.make_tensor_value_info("output0_vendor80", TensorProto.FLOAT, [1, 84, n_anchors])
    del graph.output[:]
    graph.output.append(new_out)
    onnx.checker.check_model(model)
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))
    return {"input_dims": dims, "output_dims": [1, 84, n_anchors], "fire_channel": FIRE_OUT_CH, "smoke_channel": SMOKE_OUT_CH}


def dual_zero_channels_max_abs(raw: np.ndarray, fire_ch: int = FIRE_OUT_CH, smoke_ch: int = SMOKE_OUT_CH) -> float:
    mask = np.ones(raw.shape[1], dtype=bool)
    mask[:4] = False
    mask[fire_ch] = False
    mask[smoke_ch] = False
    return float(np.max(np.abs(raw[:, mask, :]))) if np.any(mask) else 0.0


def export_dual_dropin_onnx(
    weights_pt: Path,
    out_dir: Path,
    stem: str,
    parity_images: list[Path],
    size: int = 640,
    opset: int = 12,
    overwrite: bool = False,
) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    dual_onnx = out_dir / f"{stem}_{size}_dual.onnx"
    v80_onnx = out_dir / f"{stem}_{size}_vendor80.onnx"

    t0 = time.monotonic()
    exported = Path(
        YOLO(str(weights_pt)).export(
            format="onnx", imgsz=size, opset=opset, dynamic=False, simplify=True, half=False, device="cpu"
        )
    )
    if dual_onnx.exists() and not overwrite:
        raise FileExistsError(dual_onnx)
    shutil.copy2(exported, dual_onnx)
    adapt_info = adapt_dual_to_vendor80(dual_onnx, v80_onnx, overwrite=overwrite)

    pt_model = YOLO(str(weights_pt)).model.eval().cpu().float()
    sess_d = ort.InferenceSession(str(dual_onnx), providers=["CPUExecutionProvider"])
    sess_v = ort.InferenceSession(str(v80_onnx), providers=["CPUExecutionProvider"])
    in_d = sess_d.get_inputs()[0].name
    in_v = sess_v.get_inputs()[0].name

    max_diff = 0.0
    max_z = 0.0
    rows = []
    with torch.no_grad():
        for ip in parity_images:
            with Image.open(ip) as im:
                nchw, meta = preprocess_image(im, size=size, mode="board_top")
            x = nchw.astype(np.float32) / 255.0
            pt_out = pt_model(torch.from_numpy(x))
            if isinstance(pt_out, (tuple, list)):
                pt_out = pt_out[0]
            pt_np = pt_out.detach().cpu().numpy().astype(np.float32)
            d_np = np.asarray(sess_d.run(None, {in_d: x})[0], dtype=np.float32)
            v_np = np.asarray(sess_v.run(None, {in_v: x})[0], dtype=np.float32)

            diff_pt = float(np.max(np.abs(pt_np - d_np)))
            diff_box = float(np.max(np.abs(d_np[:, 0:4, :] - v_np[:, 0:4, :])))
            diff_fire = float(np.max(np.abs(d_np[:, 4, :] - v_np[:, FIRE_OUT_CH, :])))
            diff_smoke = float(np.max(np.abs(d_np[:, 5, :] - v_np[:, SMOKE_OUT_CH, :])))
            z_abs = dual_zero_channels_max_abs(v_np)
            max_diff = max(max_diff, diff_pt, diff_box, diff_fire, diff_smoke)
            max_z = max(max_z, z_abs)
            rows.append(
                {
                    "image": ip.name,
                    "diff_pt_dual": diff_pt,
                    "diff_fire": diff_fire,
                    "diff_smoke": diff_smoke,
                    "zero_78_max_abs": z_abs,
                    "fire_boxes_025": len(decode_fire_boxes(v_np, meta, conf_thres=0.25, iou_thres=0.6, fire_channel=FIRE_OUT_CH)),
                    "smoke_boxes_025": len(decode_fire_boxes(v_np, meta, conf_thres=0.25, iou_thres=0.6, fire_channel=SMOKE_OUT_CH)),
                }
            )

    receipt = {
        "weights_pt": str(weights_pt),
        "weights_pt_sha256": sha256_file(weights_pt),
        "dual_onnx": str(dual_onnx),
        "dual_onnx_sha256": sha256_file(dual_onnx),
        "vendor80_onnx": str(v80_onnx),
        "vendor80_onnx_sha256": sha256_file(v80_onnx),
        "adapt_info": adapt_info,
        "max_raw_diff": max_diff,
        "zero_78_max_abs": max_z,
        "parity_pass": (max_diff < 1e-2) and (max_z == 0.0),
        "parity_rows": rows,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / f"{stem}_{size}_export_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(f"DUAL_EXPORT_DONE stem={stem} parity_pass={receipt['parity_pass']} max_diff={max_diff:.6f} zero78={max_z}", flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Export dual-class YOLOv8n to vendor80 (ch7=fire, ch8=smoke)")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--stem", required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    blue_dir = Path(__file__).resolve().parents[2] / "model_work/data/commons_blue_review_20260927"
    parity_imgs = sorted(blue_dir.glob("*.jpg"))[:3]
    export_dual_dropin_onnx(args.weights, args.out_dir, args.stem, parity_imgs, size=args.size, overwrite=args.overwrite)


if __name__ == "__main__":
    main()

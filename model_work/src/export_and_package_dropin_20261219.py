#!/usr/bin/env python3
"""Export a single-class fire YOLOv8n checkpoint to FP32 ONNX + vendor80 ONNX with parity check.

Produces:
  - <out_dir>/<stem>_640_single.onnx    (static [1,3,640,640] -> [1,5,8400])
  - <out_dir>/<stem>_640_vendor80.onnx  (static [1,3,640,640] -> [1,84,8400], fire=channel 7)
  - <out_dir>/<stem>_export_receipt.json (SHA-256 + PyTorch vs ONNX parity stats)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from eval_board_parity_20261219 import decode_fire_boxes, preprocess_image, sha256_file, zero_channel_max_abs
from make_vendor80_onnx_yolov8n_20261120 import convert_file as adapt_to_vendor80


def export_dropin_onnx(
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

    if not weights_pt.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {weights_pt}")
    out_dir.mkdir(parents=True, exist_ok=True)
    single_onnx = out_dir / f"{stem}_{size}_single.onnx"
    vendor80_onnx = out_dir / f"{stem}_{size}_vendor80.onnx"

    t0 = time.monotonic()
    model = YOLO(str(weights_pt))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=size,
            opset=opset,
            dynamic=False,
            simplify=True,
            half=False,
            device="cpu",
        )
    )
    if not exported.is_file():
        raise RuntimeError(f"Ultralytics export did not produce ONNX: {exported}")
    if single_onnx.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing ONNX: {single_onnx}")
    shutil.copy2(exported, single_onnx)

    adapt_info = adapt_to_vendor80(single_onnx, vendor80_onnx, overwrite=overwrite)

    # Verify numerical parity: PyTorch FP32 (raw Detect head) vs single ONNX vs vendor80 ONNX
    pt_model = YOLO(str(weights_pt)).model.eval().cpu().float()
    sess_single = ort.InferenceSession(str(single_onnx), providers=["CPUExecutionProvider"])
    sess_v80 = ort.InferenceSession(str(vendor80_onnx), providers=["CPUExecutionProvider"])
    in_s = sess_single.get_inputs()[0].name
    in_v = sess_v80.get_inputs()[0].name

    parity_rows = []
    max_raw_diff = 0.0
    max_v80_zero_abs = 0.0
    all_boxes_exact = True

    with torch.no_grad():
        for img_path in parity_images:
            with Image.open(img_path) as im:
                nchw_u8, meta = preprocess_image(im, size=size, mode="board_top")
            x_f32 = nchw_u8.astype(np.float32) / 255.0
            pt_out = pt_model(torch.from_numpy(x_f32))
            if isinstance(pt_out, (tuple, list)):
                pt_out = pt_out[0]
            pt_np = pt_out.detach().cpu().numpy().astype(np.float32)
            s_np = np.asarray(sess_single.run(None, {in_s: x_f32})[0], dtype=np.float32)
            v_np = np.asarray(sess_v80.run(None, {in_v: x_f32})[0], dtype=np.float32)

            diff_pt_s = float(np.max(np.abs(pt_np - s_np)))
            diff_s_v_box = float(np.max(np.abs(s_np[:, 0:4, :] - v_np[:, 0:4, :])))
            diff_s_v_cls = float(np.max(np.abs(s_np[:, 4, :] - v_np[:, 7, :])))
            z_abs = zero_channel_max_abs(v_np, 7)

            max_raw_diff = max(max_raw_diff, diff_pt_s, diff_s_v_box, diff_s_v_cls)
            max_v80_zero_abs = max(max_v80_zero_abs, z_abs)

            b_s = decode_fire_boxes(s_np, meta, conf_thres=0.25, iou_thres=0.6, fire_channel=4)
            b_v = decode_fire_boxes(v_np, meta, conf_thres=0.25, iou_thres=0.6, fire_channel=7)
            if len(b_s) != len(b_v):
                all_boxes_exact = False
            parity_rows.append(
                {
                    "image": img_path.name,
                    "diff_pt_vs_single": diff_pt_s,
                    "diff_single_vs_v80_box": diff_s_v_box,
                    "diff_single_vs_v80_fire": diff_s_v_cls,
                    "v80_zero_max_abs": z_abs,
                    "boxes_025_single": len(b_s),
                    "boxes_025_v80": len(b_v),
                }
            )

    receipt = {
        "weights_pt": str(weights_pt),
        "weights_pt_sha256": sha256_file(weights_pt),
        "single_onnx": str(single_onnx),
        "single_onnx_sha256": sha256_file(single_onnx),
        "single_onnx_bytes": single_onnx.stat().st_size,
        "vendor80_onnx": str(vendor80_onnx),
        "vendor80_onnx_sha256": sha256_file(vendor80_onnx),
        "vendor80_onnx_bytes": vendor80_onnx.stat().st_size,
        "adapt_info": adapt_info,
        "size": size,
        "opset": opset,
        "max_raw_diff": max_raw_diff,
        "max_v80_zero_abs": max_v80_zero_abs,
        "all_boxes_exact": all_boxes_exact,
        "parity_pass": (max_raw_diff < 1e-2) and (max_v80_zero_abs == 0.0) and all_boxes_exact,
        "parity_rows": parity_rows,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    receipt_path = out_dir / f"{stem}_{size}_export_receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        f"EXPORT_DONE stem={stem} parity_pass={receipt['parity_pass']} "
        f"max_raw_diff={max_raw_diff:.6f} zero_abs={max_v80_zero_abs}",
        flush=True,
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLOv8n fire checkpoint to Drop-in vendor80 ONNX")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--stem", required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--parity-image", action="append", type=Path, default=[])
    args = parser.parse_args()

    parity_imgs = args.parity_image
    if not parity_imgs:
        blue_dir = Path(__file__).resolve().parents[2] / "model_work/data/commons_blue_review_20260927"
        parity_imgs = sorted(blue_dir.glob("*.jpg"))[:3]

    export_dropin_onnx(
        weights_pt=args.weights,
        out_dir=args.out_dir,
        stem=args.stem,
        parity_images=parity_imgs,
        size=args.size,
        opset=args.opset,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Tools for static 384x640 native1 [1,5,5040] Fast ABI: export, eval, and WSL nncase 2.9.0 compile.

Why 384x640 native1 [1,5,5040] for K230 200/400 MHz:
  - 1280x720 (16:9) camera -> 640x360 exact 2x2 box average + only 24 rows of 114 gray padding
    (eliminates 256 wasted gray rows = -40% FLOPs with ZERO pixel loss on 16:9 camera frames).
  - Native [1,5,5040] float32 output = 0.10 MB/frame (-96.4% vs vendor80 [1,84,8400] = 2.82 MB/frame).
  - KModel shrinks ~45% (6.04 MB -> ~3.33 MB) by eliminating baked zero-padding tensors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from eval_board_parity_20261219 import (
    DEFAULT_THRESHOLDS,
    compute_ap50,
    decode_fire_boxes,
    evaluate_at_threshold,
    load_dataset_items,
    make_runner,
    sha256_file,
    stratified_subset,
)

RECT_W = 640
RECT_H = 384


def preprocess_board_top_rect(
    image: Image.Image, target_w: int = RECT_W, target_h: int = RECT_H
) -> tuple[np.ndarray, dict[str, Any]]:
    """Top-aligned 114-padded preprocessing to target_w x target_h (default 640x384)."""
    rgb = image.convert("RGB")
    ow, oh = rgb.size
    scale = min(target_w / float(ow), target_h / float(oh))
    nw = max(1, int(round(ow * scale)))
    nh = max(1, int(round(oh * scale)))
    if (ow, oh) == (1280, 720) and (nw, nh) == (640, 360):
        arr = np.asarray(rgb, dtype=np.uint16).reshape(360, 2, 640, 2, 3)
        res = (arr.sum(axis=(1, 3)) // 4).astype(np.uint8)
    else:
        resample = Image.Resampling.BOX if scale < 1.0 else Image.Resampling.BILINEAR
        res = np.asarray(rgb.resize((nw, nh), resample), dtype=np.uint8)
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw, :] = res
    nchw = np.transpose(canvas, (2, 0, 1))[None, ...].copy()
    meta = {
        "orig_w": ow,
        "orig_h": oh,
        "size_w": target_w,
        "size_h": target_h,
        "scale_x": scale,
        "scale_y": scale,
        "pad_x": 0.0,
        "pad_y": 0.0,
        "new_w": nw,
        "new_h": nh,
        "mode": "board_top_rect384",
    }
    return nchw, meta


def export_rect384_native1_onnx(
    weights_pt: Path, out_dir: Path, stem: str, parity_images: list[Path], overwrite: bool = False
) -> dict[str, Any]:
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    dst_onnx = out_dir / f"{stem}_384x640_native1.onnx"
    if dst_onnx.exists() and not overwrite:
        raise FileExistsError(dst_onnx)

    t0 = time.monotonic()
    # Export from a temporary copy so we never pollute the checkpoint's source directory
    tmp_pt = out_dir / f".tmp_{stem}_export.pt"
    shutil.copy2(weights_pt, tmp_pt)
    try:
        exported = Path(
            YOLO(str(tmp_pt)).export(
                format="onnx", imgsz=(RECT_H, RECT_W), opset=12, dynamic=False, simplify=True, half=False, device="cpu"
            )
        )
        shutil.copy2(exported, dst_onnx)
        exported.unlink(missing_ok=True)
    finally:
        tmp_pt.unlink(missing_ok=True)

    pt_model = YOLO(str(weights_pt)).model.eval().cpu().float()
    sess = ort.InferenceSession(str(dst_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    in_shape = list(sess.get_inputs()[0].shape)
    out_shape = list(sess.get_outputs()[0].shape)
    if in_shape != [1, 3, RECT_H, RECT_W] or out_shape != [1, 5, 5040]:
        raise RuntimeError(f"Unexpected shapes: in={in_shape} out={out_shape}")

    max_diff = 0.0
    rows = []
    with torch.no_grad():
        for ip in parity_images:
            with Image.open(ip) as im:
                nchw, meta = preprocess_board_top_rect(im)
            x = nchw.astype(np.float32) / 255.0
            pt_out = pt_model(torch.from_numpy(x))
            if isinstance(pt_out, (tuple, list)):
                pt_out = pt_out[0]
            pt_np = pt_out.detach().cpu().numpy().astype(np.float32)
            o_np = np.asarray(sess.run(None, {in_name: x})[0], dtype=np.float32)
            d = float(np.max(np.abs(pt_np - o_np)))
            max_diff = max(max_diff, d)
            rows.append(
                {
                    "image": ip.name,
                    "max_raw_diff": d,
                    "boxes_025": len(decode_fire_boxes(o_np, meta, conf_thres=0.25, iou_thres=0.6, fire_channel=4)),
                }
            )

    receipt = {
        "weights_pt": str(weights_pt),
        "weights_pt_sha256": sha256_file(weights_pt),
        "onnx": str(dst_onnx),
        "onnx_sha256": sha256_file(dst_onnx),
        "onnx_bytes": dst_onnx.stat().st_size,
        "input_shape": in_shape,
        "output_shape": out_shape,
        "max_raw_diff": max_diff,
        "parity_pass": max_diff < 1e-2,
        "parity_rows": rows,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / f"{stem}_384x640_export_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(f"RECT384_EXPORT_DONE stem={stem} parity_pass={receipt['parity_pass']} max_diff={max_diff:.6f}", flush=True)
    return receipt


def eval_rect384(
    model_path: Path, backend: str, dataset_spec: str, max_images: int = 0, out_path: Path | None = None
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    items = stratified_subset(load_dataset_items(dataset_spec, root), max_images)
    runner = make_runner(backend, model_path)
    preds: dict[str, list[dict[str, float]]] = {}
    per_image: dict[str, dict[str, Any]] = {}
    t0 = time.monotonic()

    for idx, it in enumerate(items, 1):
        with Image.open(it["image"]) as im:
            nchw, meta = preprocess_board_top_rect(im)
        t1 = time.monotonic()
        raw = runner(nchw)
        dt_ms = (time.monotonic() - t1) * 1000.0
        boxes = decode_fire_boxes(raw, meta, conf_thres=0.001, iou_thres=0.6, max_pre_nms=300, max_det=100, fire_channel=4)
        preds[it["id"]] = boxes
        per_image[it["id"]] = {
            "source": it["source"],
            "gt_count": len(it["gt_xyxy"]),
            "max_fire_score": float(np.max(raw[0, 4, :])),
            "boxes_025": [b for b in boxes if b["score"] >= 0.25],
            "infer_ms": round(dt_ms, 2),
        }
        if idx % 25 == 0 or idx == len(items):
            print(f"[rect384:{backend}:{dataset_spec}] {idx}/{len(items)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    ap50 = compute_ap50(items, preds, iou_thres=0.5)
    sweep = [evaluate_at_threshold(items, preds, th) for th in DEFAULT_THRESHOLDS]
    best = max(sweep, key=lambda r: (r["f1"], -r["empty_fp_images"], r["conf"]))
    r025 = next(r for r in sweep if abs(r["conf"] - 0.25) < 1e-9)
    res = {
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "backend": backend,
        "dataset": dataset_spec,
        "evaluated_images": len(items),
        "input_shape": [1, 3, RECT_H, RECT_W],
        "output_shape": [1, 5, 5040],
        "ap50": round(ap50, 6),
        "at_025": r025,
        "best_f1": best,
        "total_seconds": round(time.monotonic() - t0, 2),
        "per_image": per_image,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        f"RECT384_EVAL_DONE {backend} {dataset_spec}: AP50={res['ap50']:.4f} "
        f"F1@0.25={r025['f1']:.4f} bestF1={best['f1']:.4f}@{best['conf']} "
        f"eFP={r025['empty_fp_images']}/{r025['empty_images']}",
        flush=True,
    )
    return res


def compile_rect384_kmodel(
    onnx_path: Path,
    calib_dir: Path,
    out_kmodel: Path,
    calib_count: int = 200,
    seed: int = 20261224,
    calibrate_method: str = "NoClip",
    smoke_count: int = 5,
) -> dict[str, Any]:
    import nncase
    import onnxruntime as ort
    from compile_kmodel_board_aligned_20261219 import select_stratified_calibration_images

    chosen = select_stratified_calibration_images(list(calib_dir.glob("*.*")), count=calib_count, seed=seed)
    source_counts = dict(sorted(Counter(c["source"] for c in chosen).items()))
    samples = []
    for item in chosen:
        with Image.open(item["path"]) as im:
            nchw, _meta = preprocess_board_top_rect(im)
        samples.append([nchw])
        item["sha256"] = sha256_file(Path(item["path"]))

    print(
        f"RECT384_PTQ_START onnx={onnx_path.name} shape=384x640 method={calibrate_method} "
        f"samples={len(samples)} sources={source_counts}",
        flush=True,
    )
    compile_opts = nncase.CompileOptions()
    compile_opts.target = "k230"
    compile_opts.input_type = "uint8"
    compile_opts.input_shape = [1, 3, RECT_H, RECT_W]
    compile_opts.input_layout = "NCHW"
    compile_opts.preprocess = True
    compile_opts.input_range = [0, 255]
    compile_opts.mean = [0, 0, 0]
    compile_opts.std = [255, 255, 255]
    compile_opts.swapRB = False

    ptq_opts = nncase.PTQTensorOptions()
    ptq_opts.samples_count = len(samples)
    ptq_opts.calibrate_method = calibrate_method
    ptq_opts.quant_type = "uint8"
    ptq_opts.w_quant_type = "uint8"
    ptq_opts.set_tensor_data(samples)

    t0 = time.monotonic()
    compiler = nncase.Compiler(compile_opts)
    compiler.import_onnx(onnx_path.read_bytes(), nncase.ImportOptions())
    compiler.use_ptq(ptq_opts)
    compiler.compile()
    payload = compiler.gencode_tobytes()
    comp_sec = time.monotonic() - t0
    out_kmodel.parent.mkdir(parents=True, exist_ok=True)
    out_kmodel.write_bytes(payload)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    sim = nncase.Simulator()
    sim.load_model(payload)
    step = max(1, len(chosen) // max(1, smoke_count))
    smoke_checks = []
    for idx in list(range(0, len(chosen), step))[:smoke_count]:
        x = samples[idx][0]
        o = np.asarray(sess.run(None, {in_name: x.astype(np.float32) / 255.0})[0], dtype=np.float32)
        sim.set_input_tensor(0, nncase.RuntimeTensor.from_numpy(x))
        sim.run()
        k = np.asarray(sim.get_output_tensor(0).to_numpy(), dtype=np.float32)
        fd = np.abs(o[0, 4, :] - k[0, 4, :])
        smoke_checks.append(
            {
                "name": chosen[idx]["name"],
                "source": chosen[idx]["source"],
                "fire_max_abs_diff": float(np.max(fd)),
                "fire_mean_abs_diff": float(np.mean(fd)),
                "onnx_max_fire": float(np.max(o[0, 4, :])),
                "kmodel_max_fire": float(np.max(k[0, 4, :])),
            }
        )

    receipt = {
        "source_onnx": str(onnx_path),
        "source_onnx_sha256": sha256_file(onnx_path),
        "kmodel": str(out_kmodel),
        "kmodel_sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "compile_seconds": round(comp_sec, 2),
        "input_shape": [1, 3, RECT_H, RECT_W],
        "output_shape": [1, 5, 5040],
        "calibrate_method": calibrate_method,
        "calibration_count": len(chosen),
        "calibration_seed": seed,
        "calibration_source_counts": source_counts,
        "smoke_checks": smoke_checks,
    }
    out_kmodel.with_suffix(".receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        f"RECT384_PTQ_DONE kmodel={out_kmodel.name} bytes={len(payload)} sec={comp_sec:.1f} "
        f"max_smoke_diff={max(c['fire_max_abs_diff'] for c in smoke_checks):.5f}",
        flush=True,
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="384x640 native1 [1,5,5040] export / eval / compile CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--weights", required=True, type=Path)
    p_exp.add_argument("--out-dir", required=True, type=Path)
    p_exp.add_argument("--stem", required=True)
    p_exp.add_argument("--overwrite", action="store_true")

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--model", required=True, type=Path)
    p_ev.add_argument("--backend", required=True, choices=("onnx", "kmodel"))
    p_ev.add_argument("--dataset", required=True)
    p_ev.add_argument("--max-images", type=int, default=0)
    p_ev.add_argument("--out", required=True, type=Path)

    p_cp = sub.add_parser("compile")
    p_cp.add_argument("--onnx", required=True, type=Path)
    p_cp.add_argument("--calib-dir", required=True, type=Path)
    p_cp.add_argument("--out", required=True, type=Path)
    p_cp.add_argument("--calib-count", type=int, default=200)
    p_cp.add_argument("--seed", type=int, default=20261224)
    p_cp.add_argument("--calibrate-method", choices=("NoClip", "Kld"), default="NoClip")
    p_cp.add_argument("--smoke-count", type=int, default=5)

    args = parser.parse_args()
    if args.cmd == "export":
        blue_dir = Path(__file__).resolve().parents[2] / "model_work/data/commons_blue_review_20260927"
        export_rect384_native1_onnx(args.weights, args.out_dir, args.stem, sorted(blue_dir.glob("*.jpg"))[:3], overwrite=args.overwrite)
    elif args.cmd == "eval":
        eval_rect384(args.model, args.backend, args.dataset, max_images=args.max_images, out_path=args.out)
    elif args.cmd == "compile":
        compile_rect384_kmodel(
            args.onnx, args.calib_dir, args.out,
            calib_count=args.calib_count, seed=args.seed, calibrate_method=args.calibrate_method, smoke_count=args.smoke_count,
        )


if __name__ == "__main__":
    main()

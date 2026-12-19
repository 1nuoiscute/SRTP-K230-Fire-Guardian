#!/usr/bin/env python3
"""Stratified, board-aligned K230 nncase 2.9.0 PTQ KModel compiler.

Fixes two flaws in the historical 2026-11-21 compiler:
  1. Uses deterministic stratified sampling across ALL training source prefixes
     (default 200 images) instead of taking the first 100 alphabetically.
  2. Uses board-exact `board_top` 114-padded letterbox preprocessing matching
     `src/recording_demo/single_owner_vision.cc` instead of aspect-distorting stretch.

Run compilation inside WSL Ubuntu-22.04:
  wsl -d Ubuntu-22.04 -- bash /mnt/d/SRTP_Deploy_20261120/run_env.sh \
    /mnt/c/Users/ASUS/Documents/ChatGPT/SRTP/model_work/src/compile_kmodel_board_aligned_20261219.py \
    --onnx <path.onnx> --calib-dir <train_images_dir> --out <out.kmodel> ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from eval_board_parity_20261219 import (
    PREPROCESS_MODES,
    infer_fire_channel,
    infer_source_prefix,
    preprocess_image,
    sha256_file,
    zero_channel_max_abs,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def select_stratified_calibration_images(
    image_paths: list[Path],
    count: int = 200,
    seed: int = 20261219,
) -> list[dict[str, str]]:
    """Deterministically sample `count` images stratified by source prefix."""
    valid = sorted(p for p in image_paths if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not valid:
        raise ValueError("No valid calibration images found")
    target = min(count, len(valid))

    groups: dict[str, list[Path]] = defaultdict(list)
    for path in valid:
        groups[infer_source_prefix(path.name)].append(path)

    total = len(valid)
    alloc: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for src, rows in sorted(groups.items()):
        exact = len(rows) * target / total
        base = min(len(rows), max(1, int(math.floor(exact))))
        alloc[src] = base
        remainders.append((exact - base, src))

    while sum(alloc.values()) > target:
        largest = max((k for k, v in alloc.items() if v > 1), key=lambda k: (alloc[k], k))
        alloc[largest] -= 1
    for _rem, src in sorted(remainders, key=lambda x: (-x[0], x[1])):
        if sum(alloc.values()) >= target:
            break
        if alloc[src] < len(groups[src]):
            alloc[src] += 1

    rng = random.Random(seed)
    chosen: list[dict[str, str]] = []
    for src, rows in sorted(groups.items()):
        k = alloc[src]
        pool = list(rows)
        rng.shuffle(pool)
        picked = sorted(pool[:k], key=lambda p: p.name)
        for p in picked:
            chosen.append({"path": str(p), "name": p.name, "source": src})
    return chosen


def build_calibration_tensors(
    chosen: list[dict[str, str]],
    size: int = 640,
    preprocess_mode: str = "board_top",
) -> list[list[np.ndarray]]:
    tensors: list[list[np.ndarray]] = []
    for item in chosen:
        with Image.open(item["path"]) as im:
            nchw, _meta = preprocess_image(im, size=size, mode=preprocess_mode)
        tensors.append([nchw])
    return tensors


def compile_kmodel(
    onnx_path: Path,
    calib_dir: Path,
    out_kmodel: Path,
    size: int = 640,
    preprocess_mode: str = "board_top",
    calib_count: int = 200,
    seed: int = 20261219,
    calibrate_method: str = "Kld",
    quant_type: str = "uint8",
    w_quant_type: str = "uint8",
    use_mse_quant_w: bool = False,
    smoke_count: int = 5,
) -> dict[str, Any]:
    import nncase
    import onnxruntime as ort

    if preprocess_mode not in PREPROCESS_MODES:
        raise ValueError(f"Unsupported preprocess mode: {preprocess_mode}")
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Missing ONNX file: {onnx_path}")
    if not calib_dir.is_dir():
        raise FileNotFoundError(f"Missing calibration directory: {calib_dir}")

    chosen = select_stratified_calibration_images(
        list(calib_dir.iterdir()), count=calib_count, seed=seed
    )
    for item in chosen:
        item["sha256"] = sha256_file(Path(item["path"]))
    samples = build_calibration_tensors(chosen, size=size, preprocess_mode=preprocess_mode)

    source_counts = dict(Counter(item["source"] for item in chosen))
    print(
        f"PTQ_COMPILE_START onnx={onnx_path.name} size={size} mode={preprocess_mode} "
        f"method={calibrate_method} q={quant_type}/{w_quant_type} mse_w={use_mse_quant_w} "
        f"samples={len(samples)} sources={source_counts}",
        flush=True,
    )

    options = nncase.CompileOptions()
    options.target = "k230"
    options.preprocess = True
    options.input_shape = [1, 3, size, size]
    options.input_type = "uint8"
    options.input_range = [0, 1]
    options.mean = [0, 0, 0]
    options.std = [1, 1, 1]
    options.swapRB = False
    options.input_layout = "NCHW"

    compiler = nncase.Compiler(options)
    compiler.import_onnx(onnx_path.read_bytes(), nncase.ImportOptions())

    ptq = nncase.PTQTensorOptions()
    ptq.samples_count = len(samples)
    ptq.calibrate_method = calibrate_method
    ptq.quant_type = quant_type
    ptq.w_quant_type = w_quant_type
    if hasattr(ptq, "use_mse_quant_w"):
        ptq.use_mse_quant_w = use_mse_quant_w
    ptq.set_tensor_data(samples)
    compiler.use_ptq(ptq)

    t0 = time.monotonic()
    compiler.compile()
    payload = compiler.gencode_tobytes()
    compile_seconds = time.monotonic() - t0

    out_kmodel.parent.mkdir(parents=True, exist_ok=True)
    out_kmodel.write_bytes(payload)

    # Numerical smoke check on `smoke_count` stratified calibration samples
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    sim = nncase.Simulator()
    sim.load_model(payload)

    step = max(1, len(chosen) // max(1, smoke_count))
    smoke_indices = list(range(0, len(chosen), step))[:smoke_count]
    smoke_checks = []
    for idx in smoke_indices:
        item = chosen[idx]
        x = samples[idx][0]
        onnx_out = np.asarray(
            sess.run(None, {in_name: x.astype(np.float32) / 255.0})[0], dtype=np.float32
        )
        sim.set_input_tensor(0, nncase.RuntimeTensor.from_numpy(x))
        sim.run()
        kmodel_out = np.asarray(sim.get_output_tensor(0).to_numpy(), dtype=np.float32)
        ch = infer_fire_channel(onnx_out.shape)
        fire_diff = np.abs(onnx_out[0, ch, :] - kmodel_out[0, ch, :])
        smoke_checks.append(
            {
                "name": item["name"],
                "source": item["source"],
                "sha256": item["sha256"],
                "fire_max_abs_diff": float(np.max(fire_diff)),
                "fire_mean_abs_diff": float(np.mean(fire_diff)),
                "onnx_max_fire": float(np.max(onnx_out[0, ch, :])),
                "kmodel_max_fire": float(np.max(kmodel_out[0, ch, :])),
                "zero_channels_max_abs": zero_channel_max_abs(kmodel_out, ch),
            }
        )

    receipt = {
        "source_onnx": str(onnx_path),
        "source_onnx_sha256": sha256_file(onnx_path),
        "kmodel": str(out_kmodel),
        "kmodel_sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "compile_seconds": round(compile_seconds, 2),
        "size": size,
        "preprocess": preprocess_mode,
        "calibrate_method": calibrate_method,
        "quant_type": quant_type,
        "w_quant_type": w_quant_type,
        "use_mse_quant_w": use_mse_quant_w,
        "calibration_count": len(chosen),
        "calibration_seed": seed,
        "calibration_source_counts": source_counts,
        "calibration_images": chosen,
        "smoke_checks": smoke_checks,
    }
    receipt_path = out_kmodel.with_suffix(".receipt.json")
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        f"PTQ_COMPILE_DONE kmodel={out_kmodel.name} bytes={len(payload)} "
        f"sec={compile_seconds:.1f} max_smoke_diff="
        f"{max(c['fire_max_abs_diff'] for c in smoke_checks):.5f}",
        flush=True,
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified board-aligned K230 PTQ compiler")
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--calib-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--preprocess", choices=PREPROCESS_MODES, default="board_top")
    parser.add_argument("--calib-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--calibrate-method", choices=("Kld", "NoClip"), default="Kld")
    parser.add_argument("--quant-type", choices=("uint8", "int16"), default="uint8")
    parser.add_argument("--w-quant-type", choices=("uint8", "int16"), default="uint8")
    parser.add_argument("--use-mse-quant-w", action="store_true")
    parser.add_argument("--smoke-count", type=int, default=5)
    args = parser.parse_args()

    compile_kmodel(
        onnx_path=args.onnx,
        calib_dir=args.calib_dir,
        out_kmodel=args.out,
        size=args.size,
        preprocess_mode=args.preprocess,
        calib_count=args.calib_count,
        seed=args.seed,
        calibrate_method=args.calibrate_method,
        quant_type=args.quant_type,
        w_quant_type=args.w_quant_type,
        use_mse_quant_w=args.use_mse_quant_w,
        smoke_count=args.smoke_count,
    )


if __name__ == "__main__":
    main()

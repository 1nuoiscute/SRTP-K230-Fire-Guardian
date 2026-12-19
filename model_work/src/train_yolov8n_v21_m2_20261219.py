#!/usr/bin/env python3
"""Stage M2 training runner for strengthened single-class fire YOLOv8n (K230 Drop-in).

Key upgrades over the 2026-11-20 baseline:
  1. Trains on rebalanced `fire_kitchen_v21_20261219` with deterministic
     `board_top` 640x640 (114-padded) training view mixed in to eliminate the
     -0.327 F1 K230 top-aligned letterbox domain gap found in Stage M0.
  2. Uses blue-flame-safe HSV augmentation (hsv_s=0.25, hsv_v=0.25) so faint
     stove blue flames are not washed out.
  3. Uses Windows-safe memory settings (cache=False, workers=0, batch=16, AMP)
     so full 100-epoch cosine schedule + close_mosaic=15 finishes without OOM.
  4. Never accesses the 4 historical reserved holdout images or the sealed
     PublicDataset independent holdout v1 during training or selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PRETRAINED = ROOT / "model_work/pretrained/yolov8n.pt"
PRETRAINED_SHA = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
DEFAULT_DATA_YAML = Path("D:/SRTP_Datasets/fire_kitchen_v21_20261219/data_board_aligned.yaml")
RESERVED_HOLDOUTS = [
    ROOT / "model_work/out/kitchen_context_queue3_frozen_data_20261003/reserved_holdout/images/context3_02.jpg",
    ROOT / "model_work/out/kitchen_context_queue3_frozen_data_20261003/reserved_holdout/images/context3_03.jpg",
    ROOT / "model_work/out/kitchen_context_queue4_frozen_data_20261003/reserved_holdout/images/context4_01.jpg",
    ROOT / "model_work/out/kitchen_context_queue4_frozen_data_20261003/reserved_holdout/images/context4_10.jpg",
]
SEALED_HOLDOUT_MANIFEST = Path("D:/SRTP_Datasets/fire_independent_holdout_v1_20261219/holdout_manifest.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_preconditions(data_yaml: Path, model_path: Path, expected_sha: str | None) -> dict[str, Any]:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Missing data.yaml: {data_yaml}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing pretrained model: {model_path}")
    model_sha = sha256_file(model_path)
    if expected_sha and model_sha != expected_sha:
        raise ValueError(f"Pretrained model SHA mismatch: {model_sha} != {expected_sha}")
    reserved_shas = {p.name: sha256_file(p) for p in RESERVED_HOLDOUTS if p.is_file()}
    sealed_sha = sha256_file(SEALED_HOLDOUT_MANIFEST) if SEALED_HOLDOUT_MANIFEST.is_file() else None
    return {
        "data_yaml": str(data_yaml),
        "data_yaml_sha256": sha256_file(data_yaml),
        "pretrained": str(model_path),
        "pretrained_sha256": model_sha,
        "reserved_holdout_shas": reserved_shas,
        "sealed_holdout_manifest_sha256": sealed_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage M2 YOLOv8n single-class fire model")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--model", type=Path, default=PRETRAINED)
    parser.add_argument("--no-sha-check", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--optimizer", choices=("SGD", "AdamW"), default="SGD")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--close-mosaic", type=int, default=15)
    parser.add_argument("--mosaic", type=float, default=0.8)
    parser.add_argument("--hsv-h", type=float, default=0.01)
    parser.add_argument("--hsv-s", type=float, default=0.25)
    parser.add_argument("--hsv-v", type=float, default=0.25)
    parser.add_argument("--scale", type=float, default=0.45)
    parser.add_argument("--translate", type=float, default=0.10)
    parser.add_argument("--degrees", type=float, default=5.0)
    parser.add_argument("--save-period", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--smoke-batches", type=int, default=0)
    args = parser.parse_args()

    args.out = args.out.resolve()
    pre = verify_preconditions(
        args.data, args.model, None if args.no_sha_check else PRETRAINED_SHA
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "preconditions.json").write_text(
        json.dumps(pre, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available")

    print(
        f"M2_TRAIN_START out={args.out} model={args.model.name} data={args.data.name} "
        f"epochs={args.epochs} batch={args.batch} imgsz={args.imgsz} opt={args.optimizer} "
        f"lr0={args.lr0} close_mosaic={args.close_mosaic} smoke={args.smoke_batches}",
        flush=True,
    )

    model = YOLO(str(args.model))
    t0 = time.monotonic()

    if args.smoke_batches > 0:
        # Stop after N real optimizer batches to verify data pipeline + VRAM cleanly
        batches_seen = {"n": 0}

        def stop_early(trainer):
            batches_seen["n"] += 1
            if batches_seen["n"] >= args.smoke_batches:
                trainer.stop = True

        model.add_callback("on_train_batch_end", stop_early)

    train_kwargs = dict(
        data=str(args.data),
        epochs=1 if args.smoke_batches > 0 else args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=args.workers,
        cache=False,
        amp=True,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=0.937,
        weight_decay=args.weight_decay,
        cos_lr=True,
        warmup_epochs=3.0,
        patience=args.patience,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        fliplr=0.5,
        flipud=0.0,
        seed=args.seed,
        deterministic=True,
        save=True,
        save_period=args.save_period if args.smoke_batches == 0 else -1,
        val=args.smoke_batches == 0,
        plots=args.smoke_batches == 0,
        project=str(args.out),
        name="native",
        exist_ok=True,
        verbose=True,
    )

    model.train(**train_kwargs)
    elapsed = round(time.monotonic() - t0, 2)

    weights_dir = args.out / "native" / "weights"
    summary: dict[str, Any] = {
        "status": "smoke_ok" if args.smoke_batches > 0 else "complete",
        "elapsed_seconds": elapsed,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "preconditions": pre,
        "train_kwargs": {k: (str(v) if isinstance(v, Path) else v) for k, v in train_kwargs.items()},
        "weights": {},
    }
    if weights_dir.is_dir():
        for pt in sorted(weights_dir.glob("*.pt")):
            summary["weights"][pt.name] = {
                "path": str(pt),
                "bytes": pt.stat().st_size,
                "sha256": sha256_file(pt),
            }
    results_csv = args.out / "native" / "results.csv"
    if results_csv.is_file():
        summary["results_csv_sha256"] = sha256_file(results_csv)

    (args.out / "training_complete.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(f"M2_TRAIN_DONE status={summary['status']} elapsed={elapsed}s weights={list(summary['weights'].keys())}", flush=True)


if __name__ == "__main__":
    main()

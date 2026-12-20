#!/usr/bin/env python3
"""Two-stage native 384x640 training runner for v25 YOLOv8n vs YOLO11n head-to-head showdown.

Stage 1: Multi-scale mosaic training on `data_v25_stage1.yaml` (mixed original + 640x384 board_top views).
Stage 2: True native `[B, 3, 384, 640]` rectangular fine-tuning (`rect=True, mosaic=0.0`) on
         `data_v25_rect384.yaml` where 100% of train & val images are exact 640x384 board_top_rect384 canvases.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO

DATA_ROOT = Path("D:/SRTP_Datasets/fire_kitchen_v25_20261220")
RUNS_ROOT = Path(__file__).resolve().parents[1] / "runs"


def run_two_stage(
    arch: str,
    init_weights: str,
    stage1_epochs: int,
    stage1_lr0: float,
    stage1_close_mosaic: int,
    stage2_epochs: int,
    stage2_lr0: float,
    batch1: int,
    batch2: int,
    workers: int,
    seed: int,
    skip_stage1: bool = False,
) -> dict:
    run_base = (RUNS_ROOT / f"fire-{arch}-v25-rect384-20261220").resolve()
    t0 = time.monotonic()

    if not skip_stage1:
        print(f"\n=== [{arch}] STAGE 1: multi-scale mosaic ({stage1_epochs} ep, lr0={stage1_lr0}, init={init_weights}) ===", flush=True)
        m1 = YOLO(init_weights)
        m1.train(
            data=str(DATA_ROOT / "data_v25_stage1.yaml"),
            epochs=stage1_epochs,
            imgsz=640,
            batch=batch1,
            device=0,
            workers=workers,
            project=str(run_base),
            name="stage1_mosaic",
            exist_ok=True,
            optimizer="SGD",
            lr0=stage1_lr0,
            lrf=0.05,
            cos_lr=True,
            momentum=0.937,
            weight_decay=5e-4,
            warmup_epochs=2.0,
            mosaic=1.0,
            close_mosaic=stage1_close_mosaic,
            hsv_h=0.02,
            hsv_s=0.55,
            hsv_v=0.45,
            scale=0.55,
            translate=0.12,
            fliplr=0.5,
            patience=15,
            save_period=10,
            seed=seed,
            deterministic=True,
            amp=True,
            plots=False,
        )
    t1 = time.monotonic()
    s1_weights = run_base / "stage1_mosaic/weights/last.pt"
    if not s1_weights.is_file():
        s1_weights = run_base / "stage1_mosaic/weights/best.pt"

    print(f"\n=== [{arch}] STAGE 2: NATIVE 384x640 RECT POLISH ({stage2_epochs} ep, lr0={stage2_lr0}, init={s1_weights}) ===", flush=True)
    m2 = YOLO(str(s1_weights))
    m2.train(
        data=str(DATA_ROOT / "data_v25_rect384.yaml"),
        epochs=stage2_epochs,
        imgsz=640,
        rect=True,
        batch=batch2,
        device=0,
        workers=workers,
        project=str(run_base),
        name="stage2_rect384",
        exist_ok=True,
        optimizer="SGD",
        lr0=stage2_lr0,
        lrf=0.05,
        cos_lr=True,
        momentum=0.937,
        weight_decay=5e-4,
        warmup_epochs=1.0,
        mosaic=0.0,
        mixup=0.0,
        hsv_h=0.02,
        hsv_s=0.5,
        hsv_v=0.45,
        scale=0.45,
        translate=0.12,
        fliplr=0.5,
        patience=15,
        save_period=5,
        seed=seed + 1,
        deterministic=True,
        amp=True,
        plots=False,
    )
    t2 = time.monotonic()

    receipt = {
        "arch": arch,
        "init_weights": init_weights,
        "stage1_epochs": stage1_epochs,
        "stage1_seconds": round(t1 - t0, 1),
        "stage2_epochs": stage2_epochs,
        "stage2_seconds": round(t2 - t1, 1),
        "total_seconds": round(t2 - t0, 1),
        "stage1_last": str(run_base / "stage1_mosaic/weights/last.pt"),
        "stage1_best": str(run_base / "stage1_mosaic/weights/best.pt"),
        "stage2_last": str(run_base / "stage2_rect384/weights/last.pt"),
        "stage2_best": str(run_base / "stage2_rect384/weights/best.pt"),
    }
    (run_base / "train_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(f"TRAIN_RACE_DONE [{arch}]", json.dumps(receipt), flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v25 YOLOv8n or YOLO11n with 2-stage native 384x640 pipeline")
    parser.add_argument("--arch", choices=("yolov8n", "yolo11n"), required=True)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-stage1", action="store_true")
    args = parser.parse_args()

    if args.arch == "yolov8n":
        init_w = "model_work/deploy/release_20261220_yolov8n_v24_dual_abi/yolov8n_fire_v24_last.pt"
        run_two_stage(
            arch="yolov8n",
            init_weights=init_w,
            stage1_epochs=24,
            stage1_lr0=0.003,
            stage1_close_mosaic=8,
            stage2_epochs=16,
            stage2_lr0=0.0012,
            batch1=24,
            batch2=32,
            workers=args.workers,
            seed=args.seed,
            skip_stage1=args.skip_stage1,
        )
    else:
        init_w = r"C:\Users\ASUS\.gemini\antigravity\brain\e069ec61-90b6-4ad1-a717-12abec0ce063\scratch\probe_yolo11n_384\yolo11n.pt"
        run_two_stage(
            arch="yolo11n",
            init_weights=init_w,
            stage1_epochs=45,
            stage1_lr0=0.008,
            stage1_close_mosaic=10,
            stage2_epochs=20,
            stage2_lr0=0.0015,
            batch1=24,
            batch2=32,
            workers=args.workers,
            seed=args.seed,
            skip_stage1=args.skip_stage1,
        )


if __name__ == "__main__":
    main()

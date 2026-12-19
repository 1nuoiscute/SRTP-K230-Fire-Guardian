#!/usr/bin/env python3
"""Targeted YOLOv8n refinement after the mosaic-heavy baseline underfit small flames.

The baseline remains in model_work/runs/fire-yolov8n-baseline-r2-20261120.
This refinement starts from its best.pt and disables mosaic, uses a normal
AdamW fine-tuning rate and a smaller scale range.  It is a new directory; no
old weight, dataset, label or experiment is overwritten.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
import time
import cv2
import numpy as np
import torch
from datetime import datetime, timezone
from pathlib import Path
from ultralytics import YOLO
import ultralytics.data.base as base_dataset

import train_yolov8n_fire_20261120 as base

ROOT = Path(__file__).resolve().parents[2]
DATA = base.DATA
VAL_ROOT = base.VAL_ROOT
START = ROOT / "model_work/runs/fire-yolov8n-baseline-r2-20261120/native/weights/best.pt"
SEED = 20261121


def sha256(path: Path) -> str:
    return base.sha256(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Existing output directory; never overwrite")
    if not START.is_file():
        raise ValueError(f"Baseline best.pt missing: {START}")
    print("[refine] verifying approved data...", flush=True)
    data_info = base.verify_data()
    data_info.pop("train_sha256_by_path", None)
    print("[refine] data ok", flush=True)
    out = args.out.resolve()
    out.mkdir(parents=True)
    snapshot = out / "source_snapshot"
    snapshot.mkdir()
    for name in (Path(__file__).name, "train_yolov8n_fire_20261120.py", "data_integrity.py"):
        source = Path(__file__).with_name(name)
        shutil.copyfile(source, snapshot / name)
    environment = base.environment()
    config = dict(
        data=str(DATA / "data.yaml"), epochs=args.epochs, imgsz=640, batch=8,
        patience=args.patience, seed=SEED, deterministic=True, optimizer="AdamW",
        lr0=0.001, lrf=0.01, weight_decay=0.0005, warmup_epochs=1.0,
        cos_lr=True, mosaic=0.0, close_mosaic=0, scale=0.3, fliplr=0.5,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, amp=True, workers=0, cache=False,
        rect=False, multi_scale=0.0, plots=True, save=True, verbose=True,
        pretrained=True, project=str(out), name="native", exist_ok=False,
        device=0, val=True, task="detect",
    )
    protocol = dict(
        role="YOLOv8n small-flame refinement (mosaic off, AdamW 1e-3) from baseline best.pt",
        started_utc=datetime.now(timezone.utc).isoformat(),
        command=" ".join([sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]),
        start_checkpoint=str(START), start_checkpoint_sha256=sha256(START),
        config=config, seed=SEED, environment=environment,
        dataset=dict(manifest=str(DATA / "build_manifest.json"), manifest_sha256=base.MANIFEST_SHA,
                     train_unique_images=1445, train_weighted_entries=2409, val_images=243),
        reserved_holdout_used=False, quarantined_sources_used=False,
        independent_test=False, on_board=False,
    )
    (out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    # Decode a bounded subset of train images plus all val images once.  This
    # avoids the baseline's full-cache memory exhaustion while keeping enough
    # data in RAM for the remaining epochs.
    train_paths = sorted(p for p in (DATA / "images/train").iterdir()
                         if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})[:600]
    val_paths = sorted(p for p in (VAL_ROOT / "images/val").iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    image_paths = train_paths + val_paths

    def decode(path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"decode failed: {path}")
        h0, w0 = image.shape[:2]
        ratio = 640 / max(h0, w0)
        if ratio != 1:
            image = cv2.resize(image, (min(math.ceil(w0 * ratio), 640), min(math.ceil(h0 * ratio), 640)),
                               interpolation=cv2.INTER_LINEAR)
        return image, (h0, w0), (image.shape[0], image.shape[1])

    decoded = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for path, value in zip(image_paths, pool.map(decode, image_paths)):
            decoded[str(path.resolve())] = value
    print(f"[refine] decoded cache: {len(decoded)} images, {sum(v[0].nbytes for v in decoded.values()) / (1 << 30):.2f}GB", flush=True)
    original_load = base_dataset.BaseDataset.load_image

    def load_cached(self, index, rect_mode=True, resize_short=False):
        value = decoded.get(str(Path(self.im_files[index]).resolve()))
        if value is None:
            return original_load(self, index, rect_mode=rect_mode, resize_short=resize_short)
        image, hw0, hw = value
        if self.augment:
            self.ims[index] = image
            self.im_hw0[index] = hw0
            self.im_hw[index] = hw
            self.buffer.append(index)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                oldest = self.buffer.pop(0)
                if self.cache != "ram":
                    self.ims[oldest] = None
        return image.copy(), hw0, hw

    base_dataset.BaseDataset.load_image = load_cached
    cv2.setNumThreads(4)
    torch.set_num_threads(8)
    model = YOLO(str(START))
    if model.task != "detect" or model.names != {0: "fire"}:
        raise ValueError("Start checkpoint is not single-class fire")
    t0 = time.perf_counter()
    model.train(**config)
    elapsed = time.perf_counter() - t0
    native = out / "native"
    results = native / "results.csv"
    rows = []
    with results.open(newline="", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            rows.append({k.strip(): v.strip() for k, v in row.items()})
    best_row = max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    trainer = getattr(model, "trainer", None)
    complete = dict(
        role="YOLOv8n small-flame refinement",
        completed_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=sha256(out / "protocol.json"),
        start_checkpoint_sha256=sha256(START),
        epochs_completed=int(trainer.epoch) + 1 if trainer is not None and trainer.epoch is not None else len(rows),
        best_epoch=int(best_row["epoch"]),
        best_fitness_mAP50_95=float(best_row["metrics/mAP50-95(B)"]),
        training_seconds=elapsed, results_csv=str(results), results_csv_sha256=sha256(results),
        args_yaml_sha256=sha256(native / "args.yaml"),
        weights={name: {"path": str(native / "weights" / name),
                        "sha256": sha256(native / "weights" / name),
                        "bytes": (native / "weights" / name).stat().st_size}
                 for name in ("best.pt", "last.pt")},
        environment=environment, independent_test=False, on_board=False,
    )
    (out / "training_complete.json").write_text(json.dumps(complete, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(complete, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

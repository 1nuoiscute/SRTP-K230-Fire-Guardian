#!/usr/bin/env python3
"""Train a single-class fire YOLOv8n baseline for K230 offline deployment.

This is a new experiment.  It does not touch existing weights, datasets or
experiments.  The only training inputs are the previously approved v20
single-class fire train list and its original 243-image development val split.

Key guarantees:
  * starts from the official Ultralytics yolov8n.pt COCO checkpoint, whose
    SHA-256 and 3,157,200-parameter YOLOv8n architecture are checked before use;
  * verifies the approved data manifest, every image/label byte, the weighted
    train.txt inventory, the single-class data.yaml and the four reserved
    historical holdout images' absence;
  * records the full command, config, environment and all input/output hashes;
  * the smoke mode stops after a small number of real optimizer steps and is
    written to a separate directory from the formal run.

Usage:
  python -B model_work/src/train_yolov8n_fire_20261120.py --out <new-dir> --smoke-batches 3
  python -B model_work/src/train_yolov8n_fire_20261120.py --out <new-dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("D:/SRTP_Datasets/fire_kitchen_source_v20_20261003")
VAL_ROOT = Path("D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927")
MANIFEST_SHA = "15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa"
MODEL = ROOT / "model_work/pretrained/yolov8n.pt"
MODEL_SHA = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
MODEL_PARAMS = 3_157_200
RESERVED = (
    ROOT / "model_work/out/kitchen_context_queue3_frozen_data_20261003/reserved_holdout/images/context3_02.jpg",
    ROOT / "model_work/out/kitchen_context_queue3_frozen_data_20261003/reserved_holdout/images/context3_03.jpg",
    ROOT / "model_work/out/kitchen_context_queue4_frozen_data_20261003/reserved_holdout/images/context4_01.jpg",
    ROOT / "model_work/out/kitchen_context_queue4_frozen_data_20261003/reserved_holdout/images/context4_10.jpg",
)
RESERVED_SHA = {
    "context3_02.jpg": "d58f285d1144b78e97cfe054c7f5d8acabc498f396ccc1315e90163dada2b9c4",
    "context3_03.jpg": "e597dce9b8d3162ff61852632765829a3e49c394d2f9ca669f12de29824794cc",
    "context4_01.jpg": "5449c5c9ec812aea348fed2e6b9d3040d7f0b42c622eed4eb465c1824f828ce3",
    "context4_10.jpg": "642bc4f27e8b0f0b317bcf430cc71bc89ced5a7c245ed290d934b8443c491e3c",
}
SEED = 20261120


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def validate_yolo(text: str) -> None:
    for line in text.splitlines():
        if not line.strip():
            continue
        items = line.split()
        if len(items) != 5:
            raise ValueError("YOLO label needs five fields")
        cls, x, y, w, h = map(float, items)
        if cls != 0 or not 0 < w <= 1 or not 0 < h <= 1 or not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError("Invalid fire-only class or normalized box")
        if x - w / 2 < -1e-6 or y - h / 2 < -1e-6 or x + w / 2 > 1 + 1e-6 or y + h / 2 > 1 + 1e-6:
            raise ValueError("Box exceeds image bounds")


def verify_data() -> dict:
    import yaml

    manifest = DATA / "build_manifest.json"
    if sha256(manifest) != MANIFEST_SHA:
        raise ValueError("Approved training manifest changed")
    meta = read_json(manifest)
    if meta.get("independent_kitchen") or not meta.get("train_diagnostics_exposed"):
        raise ValueError("Unexpected dataset role for the approved development set")
    train_rows = meta["lineage"]
    val_rows = meta["validation"]
    if len(train_rows) != 1445 or len(val_rows) != 243:
        raise ValueError("Unexpected approved row counts")

    hashes: dict[str, str] = {str(manifest): MANIFEST_SHA}
    weights: Counter[Path] = Counter()
    train_sha: set[str] = set()
    val_sha: set[str] = set()
    for split, rows, root, target_sha in (
        ("train", train_rows, DATA, train_sha),
        ("val", val_rows, VAL_ROOT, val_sha),
    ):
        for row in rows:
            image = root / "images" / split / row["image"]
            label = root / "labels" / split / (Path(row["image"]).stem + ".txt")
            for path, expected in ((image, row["sha256"]), (label, row["label_sha256"])):
                actual = sha256(path)
                if actual != expected:
                    raise ValueError(f"Approved data bytes changed: {path}")
                hashes[str(path)] = actual
            validate_yolo(label.read_text(encoding="utf8"))
            target_sha.add(row["sha256"])
            if split == "train":
                weights[image.resolve()] += int(row["weight"])

    listed: Counter[Path] = Counter()
    for line in (DATA / "train.txt").read_text(encoding="utf8").splitlines():
        if line.strip():
            listed[Path(line).resolve()] += 1
    if listed != weights or len(weights) != 1445 or sum(weights.values()) != 2409:
        raise ValueError("Weighted train inventory differs from approved manifest")

    config = yaml.safe_load((DATA / "data.yaml").read_text(encoding="utf8"))
    if (
        Path(config["train"]).resolve() != (DATA / "train.txt").resolve()
        or Path(config["val"]).resolve() != (VAL_ROOT / "images/val").resolve()
        or config["nc"] != 1
        or config["names"] != {0: "fire"}
    ):
        raise ValueError("Dataset config differs from approved single-class fire config")
    hashes[str(DATA / "train.txt")] = sha256(DATA / "train.txt")
    hashes[str(DATA / "data.yaml")] = sha256(DATA / "data.yaml")

    for path in RESERVED:
        digest = sha256(path)
        if digest != RESERVED_SHA[path.name]:
            raise ValueError(f"Reserved holdout identity changed: {path}")
        if digest in train_sha or digest in val_sha:
            raise ValueError(f"Reserved holdout leaked into train/val: {path.name}")
        hashes[str(path)] = digest

    return {
        "manifest": str(manifest),
        "manifest_sha256": MANIFEST_SHA,
        "train_unique_images": len(weights),
        "train_weighted_entries": sum(weights.values()),
        "val_images": len(val_rows),
        "train_sha256_by_path": hashes,
        "reserved_holdout_absent": True,
    }


def verify_pretrained() -> dict:
    import torch

    if not MODEL.is_file():
        raise ValueError(f"Official pretrained weight missing: {MODEL}")
    digest = sha256(MODEL)
    if digest != MODEL_SHA:
        raise ValueError(f"Official yolov8n.pt identity changed: {digest}")
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=False)
    model = checkpoint["model"]
    yaml = model.yaml
    params = sum(p.numel() for p in model.parameters())
    names = list(model.names.values()) if hasattr(model.names, "values") else list(model.names)
    if (
        params != MODEL_PARAMS
        or yaml.get("nc") != 80
        or len(names) != 80
        or yaml.get("depth_multiple") != 0.33
        or yaml.get("width_multiple") != 0.25
        or "C2f" not in [x[2] for x in yaml["backbone"]]
    ):
        raise ValueError("Loaded checkpoint is not the official YOLOv8n COCO model")
    return {
        "path": str(MODEL),
        "sha256": digest,
        "bytes": MODEL.stat().st_size,
        "params": params,
        "nc": yaml["nc"],
        "depth_multiple": yaml["depth_multiple"],
        "width_multiple": yaml["width_multiple"],
        "names_first3": names[:3],
        "architecture": "Ultralytics YOLOv8n (C2f backbone, 129 layers)",
    }


def environment() -> dict:
    import torch
    import ultralytics

    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cudnn": torch.backends.cudnn.version(),
        "amp_supported": torch.cuda.is_available(),
        "nvidia_driver": os.popen("nvidia-smi --query-gpu=driver_version --format=csv,noheader").read().strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-batches", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Resume the same interrupted run from native/weights/last.pt")
    parser.add_argument("--cache-images", type=int, default=0, help="Resume only: number of train images kept in decoded RAM cache (0=all)")
    args = parser.parse_args()
    if args.smoke_batches not in (0, 3, 10, 20):
        raise ValueError("Supported smoke/benchmark batch limits are 3, 10 and 20")
    if args.out.exists() and not args.resume:
        raise ValueError("Existing output directory; never overwrite")
    if not args.out.exists() and args.resume:
        raise ValueError("Resume requires an existing run directory")
    if args.epochs != 100 or args.imgsz != 640:
        raise ValueError("Formal baseline protocol is fixed at epochs=100, imgsz=640")

    out = args.out.resolve()
    started = datetime.now(timezone.utc).isoformat()
    print(f"[yolov8n] out={out}", flush=True)
    print("[yolov8n] verifying approved data...", flush=True)
    data_info = verify_data()
    print(
        f"[yolov8n] data ok: train={data_info['train_unique_images']} unique/"
        f"{data_info['train_weighted_entries']} weighted, val={data_info['val_images']}",
        flush=True,
    )
    pretrained = verify_pretrained()
    print(f"[yolov8n] pretrained ok: {pretrained['params']} params, sha256={pretrained['sha256']}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    sources = [Path(__file__).name, "data_integrity.py"]
    source_hashes = {}
    for name in sources:
        source = Path(__file__).with_name(name)
        shutil.copyfile(source, snapshot / name)
        source_hashes[name] = sha256(source)
    write_json(out / "environment.json", environment())
    write_json(out / "data_identity.json", data_info)
    write_json(out / "pretrained_identity.json", pretrained)

    config = dict(
        resume=args.resume,
        data=str(DATA / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=20,
        seed=SEED,
        deterministic=True,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        cos_lr=True,
        close_mosaic=10,
        amp=True,
        workers=args.workers,
        cache=False,
        rect=False,
        multi_scale=0.0,
        plots=True,
        save=True,
        verbose=True,
        pretrained=True,
        project=str(out),
        name="native",
        exist_ok=bool(args.resume),
        device=0,
        val=True,
        task="detect",
    )
    protocol = {
        "role": "YOLOv8n single-class fire baseline for K230 offline deployment",
        "started_utc": started,
        "command": " ".join([sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]),
        "config": config,
        "seed": SEED,
        "pretrained": pretrained,
        "dataset": {
            "manifest": str(DATA / "build_manifest.json"),
            "manifest_sha256": MANIFEST_SHA,
            "train_unique_images": data_info["train_unique_images"],
            "train_weighted_entries": data_info["train_weighted_entries"],
            "val_images": data_info["val_images"],
            "val_role": "original within-source development split; not an independent test set",
            "reserved_holdout_used": False,
            "quarantined_sources_used": False,
            "independent_test": False,
        },
        "environment": environment(),
        "source_sha256_by_file": source_hashes,
        "smoke_batches": args.smoke_batches,
        "notes": [
            "Full-network fine-tune from official COCO YOLOv8n; no backbone freeze.",
            "Single class fire; smoke remains on its separate existing route.",
            "No development board connection, no firmware work, no board model overwrite.",
        ],
    }
    protocol_path = out / ("protocol_resume.json" if args.resume else "protocol.json")
    write_json(protocol_path, protocol)
    print(f"[yolov8n] protocol written: {protocol_path}", flush=True)

    print("[yolov8n] importing torch/ultralytics...", flush=True)
    import torch
    from ultralytics import YOLO
    from ultralytics.data.dataset import YOLODataset

    # The DSH Windows sandbox forbids multiprocessing pipes, so Ultralytics'
    # default ThreadPool-based RAM cache cannot start.  Fill the same cache
    # arrays serially instead; this changes no image/label content or order.
    def cache_images_serial(self):
        cached_bytes = 0
        for index in range(self.ni):
            self.ims[index], self.im_hw0[index], self.im_hw[index] = self.load_image(index)
            cached_bytes += self.ims[index].nbytes
        print(f"{self.prefix}Caching images ({cached_bytes / (1 << 30):.1f}GB RAM, serial)", flush=True)

    YOLODataset.cache_images = cache_images_serial

    # The sandbox and local OpenCV build make repeated JPEG decoding slow
    # (~20 ms/image).  Decode the approved train/val images once in parallel
    # threads, resize them exactly as Ultralytics' load_image would, and serve
    # copies from RAM.  Originals and labels are untouched.
    import concurrent.futures
    import cv2
    import numpy as np
    import ultralytics.data.base as base_dataset

    print("[yolov8n] building decoded image cache...", flush=True)
    train_paths = sorted(
        p for p in (DATA / "images/train").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    val_paths = sorted(
        p for p in (VAL_ROOT / "images/val").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if args.cache_images and args.resume:
        train_paths = train_paths[:args.cache_images]
    image_paths = train_paths + val_paths

    def decode_resized(path: Path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Image decode failed: {path}")
        h0, w0 = image.shape[:2]
        ratio = 640 / max(h0, w0)
        if ratio != 1:
            w, h = min(math.ceil(w0 * ratio), 640), min(math.ceil(h0 * ratio), 640)
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        return image, (h0, w0), (image.shape[0], image.shape[1])

    decoded: dict[str, tuple[np.ndarray, tuple[int, int], tuple[int, int]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for path, value in zip(image_paths, pool.map(decode_resized, image_paths)):
            decoded[str(path.resolve())] = value

    original_load_image = base_dataset.BaseDataset.load_image

    def load_image_cached(self, index, rect_mode=True, resize_short=False):
        key = str(Path(self.im_files[index]).resolve())
        value = decoded.get(key)
        if value is None:
            return original_load_image(self, index, rect_mode=rect_mode, resize_short=resize_short)
        image, hw_original, hw_resized = value
        if self.augment:
            # Match BaseDataset.load_image's mosaic buffer bookkeeping.
            self.ims[index] = image
            self.im_hw0[index] = hw_original
            self.im_hw[index] = hw_resized
            self.buffer.append(index)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                oldest = self.buffer.pop(0)
                if self.cache != "ram":
                    self.ims[oldest] = None
        return image.copy(), hw_original, hw_resized

    base_dataset.BaseDataset.load_image = load_image_cached
    cv2.setNumThreads(4)
    write_json(
        out / "image_transport_cache.json",
        {
            "role": "in-memory decoded/resized image cache for approved train/val images",
            "images": len(decoded),
            "decoded_bytes": sum(v[0].nbytes for v in decoded.values()),
            "note": "Read-only transport cache; originals and labels untouched; images copied per access.",
        },
    )
    print(
        f"[yolov8n] decoded image cache: {len(decoded)} images, "
        f"{sum(v[0].nbytes for v in decoded.values()) / (1 << 30):.2f}GB",
        flush=True,
    )

    torch.set_num_threads(8)
    start_checkpoint = out / "native/weights/last.pt" if args.resume else MODEL
    if not start_checkpoint.is_file():
        raise ValueError(f"Start checkpoint missing: {start_checkpoint}")
    print(f"[yolov8n] loading YOLO model from {start_checkpoint}...", flush=True)
    model = YOLO(str(start_checkpoint))
    if args.resume:
        if model.task != "detect" or model.names != {0: "fire"}:
            raise ValueError("Resume checkpoint is not a single-class fire detector")
    elif model.task != "detect" or len(model.names) != 80:
        raise ValueError("YOLO object did not load the COCO detection checkpoint")
    print("[yolov8n] starting model.train()...", flush=True)

    batch_records: list[dict] = []
    last_batch_time = [time.perf_counter()]

    class SmokeComplete(Exception):
        pass

    def on_train_batch_end(trainer):
        now = time.perf_counter()
        batch_records.append(
            {
                "epoch": int(trainer.epoch),
                "batch": len(batch_records) + 1,
                "imgsz": int(trainer.args.imgsz),
                "batch_size": int(trainer.batch_size),
                "batch_seconds": now - last_batch_time[0],
                "loss_items": [float(x) for x in (trainer.tloss if trainer.tloss is not None else [])],
                "lr": [float(x["lr"]) for x in trainer.optimizer.param_groups] if trainer.optimizer else [],
            }
        )
        last_batch_time[0] = now
        if args.smoke_batches and len(batch_records) >= args.smoke_batches:
            raise SmokeComplete()

    model.add_callback("on_train_batch_end", on_train_batch_end)

    t0 = time.perf_counter()
    smoke_completed = False
    try:
        results = model.train(**config)
    except SmokeComplete:
        smoke_completed = True
        results = None
        print("[yolov8n] smoke batch limit reached; stopping", flush=True)
    elapsed = time.perf_counter() - t0

    if args.smoke_batches:
        write_json(
            out / "smoke_complete.json",
            {
                "role": "three-batch data/label/GPU smoke rehearsal",
                "batches": batch_records,
                "elapsed_seconds": elapsed,
                "smoke_completed": smoke_completed,
                "protocol_sha256": sha256(out / ("protocol_resume.json" if args.resume else "protocol.json")),
                "environment": environment(),
            },
        )
        print(f"[yolov8n] smoke complete: {len(batch_records)} batches in {elapsed:.1f}s", flush=True)
        return

    native = out / "native"
    results_csv = native / "results.csv"
    weights = native / "weights"
    best = weights / "best.pt"
    last = weights / "last.pt"
    if not best.is_file() or not last.is_file():
        raise ValueError("Formal training did not produce best.pt and last.pt")
    rows = []
    import csv

    with results_csv.open(newline="", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            rows.append({k.strip(): v.strip() for k, v in row.items()})
    map_key = "metrics/mAP50-95(B)"
    best_row = max(rows, key=lambda row: float(row[map_key])) if rows else None
    trainer = getattr(model, "trainer", None)
    completed = {
        "role": "YOLOv8n single-class fire formal baseline",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(out / "protocol.json"),
        "command": protocol["command"],
        "epochs_completed": int(trainer.epoch) + 1 if trainer is not None and trainer.epoch is not None else len(rows),
        "best_epoch": int(best_row["epoch"]) if best_row else None,
        "best_fitness_mAP50_95": float(best_row[map_key]) if best_row else None,
        "training_seconds": elapsed,
        "results_csv": str(results_csv),
        "results_csv_sha256": sha256(results_csv),
        "args_yaml_sha256": sha256(native / "args.yaml"),
        "weights": {
            name: {"path": str(weights / name), "sha256": sha256(weights / name), "bytes": (weights / name).stat().st_size}
            for name in ("best.pt", "last.pt")
        },
        "environment": environment(),
        "independent_test": False,
        "on_board": False,
    }
    write_json(out / "training_complete.json", completed)
    print(json.dumps(completed, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

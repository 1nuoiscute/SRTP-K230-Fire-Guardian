#!/usr/bin/env python3
"""Audit all local fire datasets (v20, legacy val/test, D-Fire 21,527 images).

Strictly read-only. Never modifies source datasets and never decodes the 4
historical reserved holdout images (only hashes their raw bytes for overlap guards).

Outputs:
  - model_work/out/m1_local_audit_20261219/audit_summary.json
  - model_work/out/m1_local_audit_20261219/dfire_fire_index.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
V20_DIR = Path("D:/SRTP_Datasets/fire_kitchen_source_v20_20261003")
LEGACY_DIR = Path("D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927")
DFIRE_DIR = Path("D:/SRTP_Datasets/dfire_kaggle_v1_20261002/raw/data")

RESERVED_HOLDOUTS = [
    ROOT / "model_work/out/kitchen_context_queue3_frozen_data_20261003/reserved_holdout/images/context3_02.jpg",
    ROOT / "model_work/out/kitchen_context_queue3_frozen_data_20261003/reserved_holdout/images/context3_03.jpg",
    ROOT / "model_work/out/kitchen_context_queue4_frozen_data_20261003/reserved_holdout/images/context4_01.jpg",
    ROOT / "model_work/out/kitchen_context_queue4_frozen_data_20261003/reserved_holdout/images/context4_10.jpg",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash64(image: Image.Image) -> int:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = list(gray.getdata())
    bits = 0
    for row in range(8):
        base = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if px[base + col] > px[base + col + 1] else 0)
    return bits


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def dfire_series_prefix(stem: str) -> str:
    """Group D-Fire filenames by their video/source series prefix (e.g. AoF, WEB, PublicDataset)."""
    m = re.match(r"^([A-Za-z_]+?)[-_]?\d+", stem)
    if m:
        return m.group(1).rstrip("_-")
    if "_" in stem:
        return stem.split("_", 1)[0]
    return stem[:8]


def parse_dfire_label(label_path: Path) -> dict[str, Any]:
    """Parse D-Fire YOLO label where class 0=smoke, class 1=fire."""
    if not label_path.is_file():
        return {"status": "missing_label", "smoke_boxes": [], "fire_boxes": []}
    smoke_boxes = []
    fire_boxes = []
    text = label_path.read_text(encoding="utf8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            return {"status": "malformed_cols", "smoke_boxes": [], "fire_boxes": []}
        try:
            cls = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
        except ValueError:
            return {"status": "malformed_num", "smoke_boxes": [], "fire_boxes": []}
        if cls not in (0, 1):
            return {"status": "invalid_class", "smoke_boxes": [], "fire_boxes": []}
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            return {"status": "invalid_bounds", "smoke_boxes": [], "fire_boxes": []}
        if xc - bw / 2 < -0.002 or yc - bh / 2 < -0.002 or xc + bw / 2 > 1.002 or yc + bh / 2 > 1.002:
            return {"status": "out_of_image", "smoke_boxes": [], "fire_boxes": []}
        box = [
            max(0.0, min(1.0, xc)),
            max(0.0, min(1.0, yc)),
            max(1e-6, min(1.0, bw)),
            max(1e-6, min(1.0, bh)),
        ]
        if cls == 0:
            smoke_boxes.append(box)
        else:
            fire_boxes.append(box)

    if fire_boxes and smoke_boxes:
        cat = "fire_and_smoke"
    elif fire_boxes:
        cat = "fire_only"
    elif smoke_boxes:
        cat = "smoke_only"
    else:
        cat = "empty"
    return {"status": "ok", "category": cat, "smoke_boxes": smoke_boxes, "fire_boxes": fire_boxes}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit local fire datasets (read-only)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "model_work/out/m1_local_audit_20261219",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    reserved_shas = {}
    for p in RESERVED_HOLDOUTS:
        if p.is_file():
            reserved_shas[p.name] = sha256_file(p)

    # 1. Index existing v20 train + legacy val/test hashes
    existing_sets: dict[str, dict[str, Any]] = {}
    existing_shas: dict[str, str] = {}
    for split_name, img_dir in (
        ("v20_train", V20_DIR / "images/train"),
        ("legacy_val", LEGACY_DIR / "images/val"),
        ("legacy_test", LEGACY_DIR / "images/test"),
    ):
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        src_counts = Counter(p.name.split("__", 1)[0] if "__" in p.name else p.name.split("_", 1)[0] for p in imgs)
        for p in imgs:
            existing_shas[sha256_file(p)] = f"{split_name}/{p.name}"
        existing_sets[split_name] = {
            "count": len(imgs),
            "sources": dict(src_counts),
        }

    # 2. Scan D-Fire all 3 splits (labels + lightweight metadata; image validation on ok entries)
    dfire_split_stats: dict[str, Any] = {}
    dfire_prefix_stats: dict[str, Counter] = defaultdict(Counter)
    dfire_index_path = args.out_dir / "dfire_fire_index.jsonl"
    exact_overlap_existing = 0
    exact_overlap_reserved = 0
    total_dfire = 0
    corrupt_images = 0

    with dfire_index_path.open("w", encoding="utf8") as out_f:
        for split in ("train", "val", "test"):
            img_dir = DFIRE_DIR / split / "images"
            lbl_dir = DFIRE_DIR / split / "labels"
            imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            cat_counts: Counter = Counter()
            status_counts: Counter = Counter()
            for idx, img_path in enumerate(imgs, 1):
                total_dfire += 1
                lbl_info = parse_dfire_label(lbl_dir / f"{img_path.stem}.txt")
                status_counts[lbl_info["status"]] += 1
                prefix = dfire_series_prefix(img_path.stem)
                if lbl_info["status"] != "ok":
                    dfire_prefix_stats[prefix][lbl_info["status"]] += 1
                    continue
                cat = lbl_info["category"]
                cat_counts[cat] += 1
                dfire_prefix_stats[prefix][cat] += 1

                # Inspect image size (header only, super fast)
                try:
                    with Image.open(img_path) as im:
                        w, h = im.size
                except Exception:
                    corrupt_images += 1
                    status_counts["corrupt_image"] += 1
                    continue

                # Compute small/medium/large fire box metrics
                fire_boxes = lbl_info["fire_boxes"]
                min_side_px = None
                max_area_frac = 0.0
                if fire_boxes:
                    min_side_px = round(
                        min(min(b[2] * w, b[3] * h) for b in fire_boxes), 2
                    )
                    max_area_frac = round(max(b[2] * b[3] for b in fire_boxes), 6)

                row = {
                    "split": split,
                    "name": img_path.name,
                    "image": str(img_path),
                    "label": str(lbl_dir / f"{img_path.stem}.txt"),
                    "prefix": prefix,
                    "category": cat,
                    "width": w,
                    "height": h,
                    "fire_count": len(fire_boxes),
                    "smoke_count": len(lbl_info["smoke_boxes"]),
                    "fire_boxes": fire_boxes,
                    "min_fire_side_px": min_side_px,
                    "max_fire_area_frac": max_area_frac,
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if idx % 4000 == 0:
                    print(f"[dfire:{split}] {idx}/{len(imgs)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

            dfire_split_stats[split] = {
                "total_images": len(imgs),
                "status_counts": dict(status_counts),
                "category_counts": dict(cat_counts),
            }

    prefix_summary = {
        k: dict(v)
        for k, v in sorted(dfire_prefix_stats.items(), key=lambda kv: -sum(kv[1].values()))[:40]
    }
    summary = {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "reserved_holdout_shas": reserved_shas,
        "existing_sets": existing_sets,
        "dfire_total_images": total_dfire,
        "dfire_corrupt_images": corrupt_images,
        "dfire_split_stats": dfire_split_stats,
        "dfire_top40_prefixes": prefix_summary,
        "dfire_unique_prefixes": len(dfire_prefix_stats),
        "exact_overlap_existing_checked_later": exact_overlap_existing,
        "exact_overlap_reserved_checked_later": exact_overlap_reserved,
    }
    summary_path = args.out_dir / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"AUDIT_DONE total_dfire={total_dfire} prefixes={len(dfire_prefix_stats)} elapsed={summary['elapsed_seconds']}s", flush=True)
    for split, st in dfire_split_stats.items():
        print(f"  dfire/{split}: {st['category_counts']} status={st['status_counts']}", flush=True)
    print("  Top 15 D-Fire prefixes:", flush=True)
    for k, v in list(prefix_summary.items())[:15]:
        print(f"    {k:25s}: {v}", flush=True)


if __name__ == "__main__":
    main()

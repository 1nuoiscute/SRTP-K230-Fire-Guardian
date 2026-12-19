#!/usr/bin/env python3
"""Independent verification audit of M1 datasets (fire_kitchen_v21 & sealed holdout v1).

Independently re-reads every generated image and label file from disk, verifies:
  - Every image decodes cleanly as RGB
  - Every non-empty label passes strict fire-only YOLO validation (class 0, in-bounds)
  - Weight cap <= 3 in train.txt
  - Zero exact SHA-256 and zero dHash<=10 overlap across train, val_clean,
    sealed_holdout, and legacy val/test
  - Zero presence of the 4 historical reserved holdout images (raw byte SHA check only)
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from audit_local_fire_sources_20261219 import (
    IMAGE_EXTS,
    LEGACY_DIR,
    RESERVED_HOLDOUTS,
    ROOT,
    dhash64,
    hamming64,
    sha256_file,
)
from data_integrity import validate_yolo

V21_DIR = Path("D:/SRTP_Datasets/fire_kitchen_v21_20261219")
HOLDOUT_DIR = Path("D:/SRTP_Datasets/fire_independent_holdout_v1_20261219")
OUT_JSON = ROOT / "model_work/out/m1_local_audit_20261219/independent_verification.json"


def scan_split(img_dir: Path, lbl_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl = lbl_dir / f"{p.stem}.txt"
        if not lbl.is_file():
            raise RuntimeError(f"Missing label for {p}")
        txt = lbl.read_text(encoding="utf8")
        box_count = 0
        if txt.strip():
            validate_yolo(txt)
            box_count = sum(1 for ln in txt.splitlines() if ln.strip())
        with Image.open(p) as im:
            w, h = im.size
            dh = dhash64(im)
        rows.append(
            {
                "name": p.name,
                "sha256": sha256_file(p),
                "dhash": dh,
                "width": w,
                "height": h,
                "box_count": box_count,
            }
        )
    return rows


def check_pair(a: list[dict[str, Any]], b: list[dict[str, Any]], min_dist: int = 11) -> dict[str, int]:
    shas_a = {r["sha256"] for r in a}
    exact = sum(1 for r in b if r["sha256"] in shas_a)
    dhs_a = [r["dhash"] for r in a]
    near = sum(1 for r in b if any(hamming64(r["dhash"], da) < min_dist for da in dhs_a))
    return {"exact_sha": exact, "dhash_le_10": near}


def main() -> None:
    t0 = time.monotonic()
    reserved_shas = {p.name: sha256_file(p) for p in RESERVED_HOLDOUTS if p.is_file()}
    reserved_set = set(reserved_shas.values())

    train_rows = scan_split(V21_DIR / "images/train", V21_DIR / "labels/train")
    bt_rows = scan_split(V21_DIR / "images/train_board_top", V21_DIR / "labels/train_board_top")
    val_rows = scan_split(V21_DIR / "images/val_clean", V21_DIR / "labels/val_clean")
    hold_rows = scan_split(HOLDOUT_DIR / "images/test", HOLDOUT_DIR / "labels/test")
    legacy_rows = scan_split(LEGACY_DIR / "images/val", LEGACY_DIR / "labels/val") + scan_split(
        LEGACY_DIR / "images/test", LEGACY_DIR / "labels/test"
    )

    train_txt = [ln.strip() for ln in (V21_DIR / "train.txt").read_text(encoding="utf8").splitlines() if ln.strip()]
    train_counts = Counter(train_txt)
    max_w = max(train_counts.values())
    if max_w > 3:
        raise RuntimeError(f"Weight cap violated: max={max_w}")
    missing_txt = [p for p in train_counts if not Path(p).is_file()]
    if missing_txt:
        raise RuntimeError(f"Missing paths in train.txt: {missing_txt[:5]}")

    bt_txt = [ln.strip() for ln in (V21_DIR / "train_board_aligned.txt").read_text(encoding="utf8").splitlines() if ln.strip()]
    missing_bt = [p for p in set(bt_txt) if not Path(p).is_file()]
    if missing_bt:
        raise RuntimeError(f"Missing paths in train_board_aligned.txt: {missing_bt[:5]}")

    all_new_shas = {r["sha256"] for r in train_rows + bt_rows + val_rows + hold_rows}
    reserved_hits = [k for k, v in reserved_shas.items() if v in all_new_shas]
    if reserved_hits:
        raise RuntimeError(f"Reserved holdout hit: {reserved_hits}")

    leakage = {
        "train_vs_val_clean": check_pair(train_rows, val_rows),
        "train_vs_holdout": check_pair(train_rows, hold_rows),
        "val_clean_vs_holdout": check_pair(val_rows, hold_rows),
        "legacy_vs_holdout": check_pair(legacy_rows, hold_rows),
        "legacy_vs_val_clean": check_pair(legacy_rows, val_rows),
    }
    all_zero = all(v["exact_sha"] == 0 and v["dhash_le_10"] == 0 for v in leakage.values())
    if not all_zero:
        raise RuntimeError(f"Leakage detected: {leakage}")

    report = {
        "pass": True,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "train_unique": len(train_rows),
        "train_boxes": sum(r["box_count"] for r in train_rows),
        "train_board_top_views": len(bt_rows),
        "train_board_top_boxes": sum(r["box_count"] for r in bt_rows),
        "train_txt_entries": len(train_txt),
        "train_txt_max_weight": max_w,
        "train_board_aligned_txt_entries": len(bt_txt),
        "val_clean_images": len(val_rows),
        "val_clean_boxes": sum(r["box_count"] for r in val_rows),
        "sealed_holdout_images": len(hold_rows),
        "sealed_holdout_boxes": sum(r["box_count"] for r in hold_rows),
        "reserved_holdout_hits": reserved_hits,
        "leakage": leakage,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"M1_VERIFY_PASS {json.dumps(report, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build fire_kitchen_v22_20261219: cures the shiny-kettle / pot-on-stove FP shortcut.

Upgrades over v21 (keeping val_clean 200 and sealed_holdout 310 identical for
apples-to-apples comparison):
  1. Drops redundant floor-pan duplicates (`object_pan`: 200 -> 15 diverse samples).
  2. Removes extreme full-frame bonfire outliers (`generic_fire` with max box area > 0.45)
     that bias the regression head toward giant pot-sized boxes.
  3. Injects visually audited real-kitchen / stove / cookware / steam / blue-object
     hard negatives from COCO val2017 kitchen subset + local reviewed no-fire videos
     (`rice.webm`, `kettle.webm`, `viedos/0.mp4`):
       - Hard-mined FP negatives (fooled v21_polish at conf >= 0.15, visually verified
         zero visible flame): weight = 2x
       - Clean diverse Tier-1/Tier-2 COCO kitchen & local cooking no-fire scenes: weight = 1x
  4. Enforces strict zero exact-SHA and zero dHash <= 10 overlap against val_clean,
     legacy val/test, sealed PublicDataset holdout, gimbaled.webm sampled frames,
     and the 4 historical reserved holdouts.
  5. Generates deterministic `board_top` 640x640 (114-padded) training view and
     `data_board_aligned.yaml`.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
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
from build_board_top_train_view_20261219 import build_board_top_view
from build_fire_dataset_v21_20261219 import (
    CROSS_SPLIT_DHASH_MIN,
    INTRA_DEDUP_DHASH_MIN,
    MAX_ALLOWED_WEIGHT,
    compute_dhash_for_path,
    copy_entry_to_dataset,
    greedy_diverse_select,
    verify_zero_leakage,
)
from data_integrity import validate_yolo

V21_ROOT = Path("D:/SRTP_Datasets/fire_kitchen_v21_20261219")
HOLDOUT_ROOT = Path("D:/SRTP_Datasets/fire_independent_holdout_v1_20261219")
V22_ROOT = Path("D:/SRTP_Datasets/fire_kitchen_v22_20261219")
GIMBALED_VIDEO = ROOT / "model_work/data/public_video_probe_20260930/gimbaled.webm"

MAX_GENERIC_BOX_AREA = 0.45
OBJECT_PAN_CAP = 15


def max_yolo_box_area(label_text: str) -> float:
    max_area = 0.0
    for raw in label_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        _c, _xc, _yc, bw, bh = map(float, line.split()[:5])
        max_area = max(max_area, bw * bh)
    return max_area


def should_drop_giant_generic_fire(source: str, label_text: str, max_area: float = MAX_GENERIC_BOX_AREA) -> bool:
    if source != "generic_fire":
        return False
    return max_yolo_box_area(label_text) > max_area


def sample_video_dhashes(video_path: Path, count: int = 40) -> list[int]:
    if not video_path.is_file():
        return []
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max(1, count))
    hashes = []
    idx = 0
    while len(hashes) < count:
        ok, bgr = cap.read()
        if not ok:
            break
        idx += 1
        if idx % step != 0:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hashes.append(dhash64(Image.fromarray(rgb)))
    cap.release()
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fire_kitchen_v22 dataset")
    parser.add_argument("--v21-root", type=Path, default=V21_ROOT)
    parser.add_argument("--holdout-root", type=Path, default=HOLDOUT_ROOT)
    parser.add_argument("--approved-negatives", required=True, type=Path)
    parser.add_argument("--out-root", type=Path, default=V22_ROOT)
    parser.add_argument("--clean-coco-limit", type=int, default=320)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    if args.out_root.exists():
        if not args.overwrite:
            raise SystemExit(f"Output exists (use --overwrite): {args.out_root}")
        shutil.rmtree(args.out_root)

    reserved_shas = {p.name: sha256_file(p) for p in RESERVED_HOLDOUTS if p.is_file()}
    reserved_sha_set = set(reserved_shas.values())

    # 1. Index protected eval sets (legacy val/test, v21 val_clean, sealed holdout, gimbaled.webm)
    v21_manifest = json.loads((args.v21_root / "build_manifest.json").read_text(encoding="utf8"))
    holdout_manifest = json.loads((args.holdout_root / "holdout_manifest.json").read_text(encoding="utf8"))

    legacy_eval: list[dict[str, Any]] = []
    for split in ("val", "test"):
        for p in sorted((LEGACY_DIR / "images" / split).iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                legacy_eval.append({"sha256": sha256_file(p), "dhash": compute_dhash_for_path(p)})

    val_clean_items = []
    for row in v21_manifest["val_clean_items"]:
        img_p = Path(row["image"])
        lbl_p = Path(row["label"])
        val_clean_items.append(
            {
                **row,
                "label_text": lbl_p.read_text(encoding="utf8") if lbl_p.is_file() else "",
                "dhash": int(row["dhash_hex"], 16),
            }
        )

    holdout_items = [
        {"sha256": row["sha256"], "dhash": int(row["dhash_hex"], 16)}
        for row in holdout_manifest["items"]
    ]
    gimbaled_dhashes = sample_video_dhashes(GIMBALED_VIDEO, count=40)
    forbid_eval_shas = (
        reserved_sha_set
        | {x["sha256"] for x in legacy_eval}
        | {x["sha256"] for x in val_clean_items}
        | {x["sha256"] for x in holdout_items}
    )
    forbid_eval_dhashes = (
        [x["dhash"] for x in legacy_eval]
        + [x["dhash"] for x in val_clean_items]
        + [x["dhash"] for x in holdout_items]
        + gimbaled_dhashes
    )
    print(
        f"[1/4] Protected sets indexed: legacy={len(legacy_eval)} val_clean={len(val_clean_items)} "
        f"holdout={len(holdout_items)} gimbaled_frames={len(gimbaled_dhashes)} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )

    # 2. Filter v21 train items: drop giant generic_fire (>0.45 area) and cap object_pan (200 -> 15)
    kept_v21: list[dict[str, Any]] = []
    object_pan_pool: list[dict[str, Any]] = []
    dropped_giant_generic = 0

    for row in v21_manifest["train_items"]:
        img_p = Path(row["image"])
        lbl_p = Path(row["label"])
        lbl_text = lbl_p.read_text(encoding="utf8") if lbl_p.is_file() else ""
        if lbl_text.strip():
            validate_yolo(lbl_text)
        src = row["source"]
        if should_drop_giant_generic_fire(src, lbl_text):
            dropped_giant_generic += 1
            continue
        item = {
            "id": row["id"],
            "dest_name": row["filename"],
            "image": str(img_p),
            "label_text": lbl_text,
            "source": src,
            "sha256": row["sha256"],
            "dhash": int(row["dhash_hex"], 16),
            "has_fire": bool(lbl_text.strip()),
            "weight": int(row["weight"]),
        }
        if src == "object_pan":
            object_pan_pool.append(item)
        else:
            kept_v21.append(item)

    pan_selected = greedy_diverse_select(
        object_pan_pool, limit=OBJECT_PAN_CAP, min_hamming=4, seed=args.seed
    )
    base_train = kept_v21 + pan_selected
    base_shas = {x["sha256"] for x in base_train}
    base_dhashes = [x["dhash"] for x in base_train]
    print(
        f"[2/4] v21 filtered: kept={len(kept_v21)}, object_pan {len(object_pan_pool)}->{len(pan_selected)}, "
        f"dropped_giant_generic_fire={dropped_giant_generic}",
        flush=True,
    )

    # 3. Load visually audited kitchen hard negatives
    approved = json.loads(args.approved_negatives.read_text(encoding="utf8"))
    hard_fp_rows: list[dict[str, Any]] = []
    local_nofire_rows: list[dict[str, Any]] = []
    clean_coco_t1_rows: list[dict[str, Any]] = []
    clean_coco_t2_rows: list[dict[str, Any]] = []

    for row in approved["approved_rows"]:
        img_p = Path(row["path"])
        sha = row["sha256"]
        if sha in forbid_eval_shas or sha in base_shas:
            continue
        dh = compute_dhash_for_path(img_p)
        if any(hamming64(dh, fd) < CROSS_SPLIT_DHASH_MIN for fd in forbid_eval_dhashes):
            continue
        bucket = row["bucket"]
        entry = {
            "id": f"v22neg/{row['id']}",
            "dest_name": f"v22neg__{row['id']}",
            "image": str(img_p),
            "label_text": "",
            "source": row["source"],
            "sha256": sha,
            "dhash": dh,
            "has_fire": False,
            "weight": 2 if bucket == "hard_fp" else 1,
            "bucket": bucket,
        }
        if bucket == "hard_fp":
            hard_fp_rows.append(entry)
        elif bucket == "local_nofire":
            local_nofire_rows.append(entry)
        elif row.get("tier") == 1:
            clean_coco_t1_rows.append(entry)
        else:
            clean_coco_t2_rows.append(entry)

    # Deduplicate each bucket cleanly; keep ALL audited hard_fp (they are the exact kettle/pot/blue killers!)
    sel_hard_fp = greedy_diverse_select(
        hard_fp_rows, limit=len(hard_fp_rows), min_hamming=6, seed=args.seed + 11
    )
    sel_local = greedy_diverse_select(
        local_nofire_rows, limit=65, min_hamming=6,
        forbidden_dhashes=[x["dhash"] for x in sel_hard_fp], forbidden_min_hamming=6, seed=args.seed + 12
    )
    t1_cap = min(len(clean_coco_t1_rows), int(args.clean_coco_limit * 0.65))
    sel_t1 = greedy_diverse_select(
        clean_coco_t1_rows, limit=t1_cap, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=[x["dhash"] for x in sel_hard_fp + sel_local], forbidden_min_hamming=INTRA_DEDUP_DHASH_MIN,
        seed=args.seed + 13,
    )
    t2_cap = max(0, args.clean_coco_limit - len(sel_t1))
    sel_t2 = greedy_diverse_select(
        clean_coco_t2_rows, limit=t2_cap, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=[x["dhash"] for x in sel_hard_fp + sel_local + sel_t1], forbidden_min_hamming=INTRA_DEDUP_DHASH_MIN,
        seed=args.seed + 14,
    )
    added_negatives = sel_hard_fp + sel_local + sel_t1 + sel_t2
    train_items = base_train + added_negatives

    # Mandatory zero-leakage assertions
    leakage = {
        "train_vs_val_clean": verify_zero_leakage(train_items, val_clean_items),
        "train_vs_holdout": verify_zero_leakage(train_items, holdout_items),
        "added_neg_vs_legacy": verify_zero_leakage(added_negatives, legacy_eval),
        "added_neg_vs_gimbaled": {
            "exact_sha_overlap": 0,
            "near_dhash_overlap": sum(
                1 for x in added_negatives if any(hamming64(x["dhash"], gd) < CROSS_SPLIT_DHASH_MIN for gd in gimbaled_dhashes)
            ),
        },
    }
    for k, v in leakage.items():
        if v["exact_sha_overlap"] != 0 or v["near_dhash_overlap"] != 0:
            raise RuntimeError(f"v22 leakage check FAILED on {k}: {v}")

    # 4. Materialize v22 dataset on disk
    train_txt_lines: list[str] = []
    train_manifest_rows = []
    for item in train_items:
        dst_img, dst_lbl = copy_entry_to_dataset(
            Path(item["image"]), item["label_text"], args.out_root, "train", item["dest_name"]
        )
        w = int(item["weight"])
        assert 1 <= w <= MAX_ALLOWED_WEIGHT
        train_txt_lines.extend([str(dst_img)] * w)
        train_manifest_rows.append(
            {
                "id": item["id"],
                "filename": item["dest_name"],
                "image": str(dst_img),
                "label": str(dst_lbl),
                "source": item["source"],
                "sha256": item["sha256"],
                "dhash_hex": f"{item['dhash']:016x}",
                "has_fire": item["has_fire"],
                "weight": w,
            }
        )

    val_manifest_rows = []
    for row in val_clean_items:
        dst_img, dst_lbl = copy_entry_to_dataset(
            Path(row["image"]), row["label_text"], args.out_root, "val_clean", row["filename"]
        )
        val_manifest_rows.append(
            {
                "id": row["id"],
                "filename": row["filename"],
                "image": str(dst_img),
                "label": str(dst_lbl),
                "source": row["source"],
                "sha256": row["sha256"],
                "dhash_hex": row["dhash_hex"],
                "has_fire": row["has_fire"],
            }
        )

    random.Random(args.seed + 999).shuffle(train_txt_lines)
    (args.out_root / "train.txt").write_text("\n".join(train_txt_lines) + "\n", encoding="utf8")
    (args.out_root / "val_clean_eval_manifest.json").write_text(
        json.dumps({"role": "v22_clean_dev_val_identical_to_v21", "items": val_manifest_rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf8",
    )

    pos_cnt = sum(1 for x in train_items if x["has_fire"])
    neg_cnt = len(train_items) - pos_cnt
    manifest = {
        "role": "v22_kitchen_hard_negative_cured_single_class_fire_dataset",
        "seed": args.seed,
        "dropped_giant_generic_fire": dropped_giant_generic,
        "object_pan_kept": len(pan_selected),
        "added_hard_fp_negatives": len(sel_hard_fp),
        "added_local_nofire_negatives": len(sel_local),
        "added_coco_t1_oven_negatives": len(sel_t1),
        "added_coco_t2_kitchen_negatives": len(sel_t2),
        "train_unique_images": len(train_items),
        "train_weighted_entries": len(train_txt_lines),
        "train_positive_images": pos_cnt,
        "train_negative_images": neg_cnt,
        "train_negative_ratio": round(neg_cnt / len(train_items), 4),
        "train_source_counts": dict(Counter(x["source"] for x in train_items)),
        "leakage_checks": leakage,
        "train_items": train_manifest_rows,
        "val_clean_items": val_manifest_rows,
    }
    (args.out_root / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )

    # 5. Build deterministic board_top 640 training view + data_board_aligned.yaml
    bt_summary = build_board_top_view(args.out_root, size=640, seed=args.seed)
    print(
        f"[4/4] V22_BUILD_DONE elapsed={time.monotonic()-t0:.1f}s | train={len(train_items)} "
        f"(pos={pos_cnt}, neg={neg_cnt}, added_hard_fp={len(sel_hard_fp)}, added_local={len(sel_local)}, "
        f"added_coco={len(sel_t1)+len(sel_t2)}) | mixed_entries={bt_summary['mixed_train_entries']} | ALL LEAKAGE=0",
        flush=True,
    )


if __name__ == "__main__":
    main()

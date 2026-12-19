#!/usr/bin/env python3
"""Build rebalanced single-class fire dataset v21 and sealed independent holdout v1.

Fixes key data flaws identified in v20:
  1. Downsamples dominant outdoor `generic_fire` (795 -> 250 diverse scenes via dHash).
  2. Caps per-image oversampling weight to <= 3x (eliminating 8x-12x memorization).
  3. Enriches training with dHash-deduplicated small/medium fire positives and clean
     empty hard negatives from local D-Fire (`AoF` + `WEB` only; class 1 -> class 0).
  4. Builds a leakage-checked clean dev validation split (`val_clean`) with strict
     zero exact-SHA and zero dHash<=10 overlap against train.
  5. Freezes a SEALED independent holdout test set (`fire_independent_holdout_v1_20261219`)
     exclusively from the disjoint `D-Fire PublicDataset` source family, verified to
     have zero exact-SHA and zero dHash<=10 overlap against train, val_clean, legacy
     val/test, and the 4 historical reserved holdout images.

Strictly non-destructive: never edits source datasets and never decodes the 4
historical reserved holdout images (only checks raw file SHA-256).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from audit_local_fire_sources_20261219 import (
    DFIRE_DIR,
    IMAGE_EXTS,
    LEGACY_DIR,
    RESERVED_HOLDOUTS,
    ROOT,
    V20_DIR,
    dhash64,
    hamming64,
    sha256_file,
)
from data_integrity import validate_yolo

MAX_ALLOWED_WEIGHT = 3
CROSS_SPLIT_DHASH_MIN = 11  # Require hamming distance >= 11 (i.e. zero pairs <= 10)
INTRA_DEDUP_DHASH_MIN = 9   # Deduplicate near-identical video frames (hamming <= 8)


def greedy_diverse_select(
    candidates: list[dict[str, Any]],
    limit: int,
    min_hamming: int = INTRA_DEDUP_DHASH_MIN,
    forbidden_dhashes: list[int] | None = None,
    forbidden_min_hamming: int = CROSS_SPLIT_DHASH_MIN,
    seed: int = 20261219,
) -> list[dict[str, Any]]:
    """Select up to `limit` diverse items with minimum intra- and cross-set dHash distance."""
    pool = list(candidates)
    rng = random.Random(seed)
    rng.shuffle(pool)
    # Prefer deterministic tie-breaking by sorting after shuffle isn't needed; rng(seed) is deterministic.
    selected: list[dict[str, Any]] = []
    selected_hashes: list[int] = []
    forbid = forbidden_dhashes or []

    for item in pool:
        if len(selected) >= limit:
            break
        dh = item["dhash"]
        if any(hamming64(dh, fh) < forbidden_min_hamming for fh in forbid):
            continue
        if any(hamming64(dh, sh) < min_hamming for sh in selected_hashes):
            continue
        selected.append(item)
        selected_hashes.append(dh)
    return selected


def format_fire_yolo_label(fire_boxes: list[list[float]]) -> str:
    """Format single-class fire boxes (`class 0`) as validated YOLO text."""
    lines = []
    for xc, yc, bw, bh in fire_boxes:
        xc = max(0.0, min(1.0, float(xc)))
        yc = max(0.0, min(1.0, float(yc)))
        bw = max(1e-6, min(1.0, float(bw)))
        bh = max(1e-6, min(1.0, float(bh)))
        # Clamp corners strictly inside [0, 1]
        x1 = max(0.0, xc - bw / 2.0)
        y1 = max(0.0, yc - bh / 2.0)
        x2 = min(1.0, xc + bw / 2.0)
        y2 = min(1.0, yc + bh / 2.0)
        if x2 <= x1 or y2 <= y1:
            continue
        nxc = (x1 + x2) / 2.0
        nyc = (y1 + y2) / 2.0
        nbw = x2 - x1
        nbh = y2 - y1
        lines.append(f"0 {nxc:.6f} {nyc:.6f} {nbw:.6f} {nbh:.6f}")
    text = ("\n".join(lines) + "\n") if lines else ""
    if text:
        validate_yolo(text)
    return text


def assign_v20_weight(source: str) -> int:
    """Assign gentle bounded weight (<= 3) to v20 kitchen sources."""
    if source in {"commons_reviewed", "context_queue3", "context_queue4", "teammate_review", "old_reviewed", "hard_negative"}:
        w = 3
    elif source in {"kitchen_stove_fire", "ks_flame"}:
        w = 2
    else:
        w = 1
    assert 1 <= w <= MAX_ALLOWED_WEIGHT
    return w


def compute_dhash_for_path(path: Path) -> int:
    with Image.open(path) as im:
        return dhash64(im)


def verify_zero_leakage(
    split_a_items: list[dict[str, Any]],
    split_b_items: list[dict[str, Any]],
    min_dhash: int = CROSS_SPLIT_DHASH_MIN,
) -> dict[str, int]:
    """Verify zero exact-SHA and zero dHash < min_dhash overlap between two splits."""
    shas_a = {x["sha256"] for x in split_a_items}
    exact = sum(1 for x in split_b_items if x["sha256"] in shas_a)
    dhashes_a = [x["dhash"] for x in split_a_items]
    near = 0
    for x in split_b_items:
        dh = x["dhash"]
        if any(hamming64(dh, da) < min_dhash for da in dhashes_a):
            near += 1
    return {"exact_sha_overlap": exact, "near_dhash_overlap": near}


def copy_entry_to_dataset(
    src_img: Path,
    label_text: str,
    dest_root: Path,
    split: str,
    dest_name: str,
) -> tuple[Path, Path]:
    img_dir = dest_root / "images" / split
    lbl_dir = dest_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    dst_img = img_dir / dest_name
    dst_lbl = lbl_dir / f"{Path(dest_name).stem}.txt"
    shutil.copy2(src_img, dst_img)
    dst_lbl.write_text(label_text, encoding="utf8")
    return dst_img, dst_lbl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v21 dataset and sealed holdout v1")
    parser.add_argument(
        "--audit-index",
        type=Path,
        default=ROOT / "model_work/out/m1_local_audit_20261219/dfire_fire_index.jsonl",
    )
    parser.add_argument(
        "--out-train-root",
        type=Path,
        default=Path("D:/SRTP_Datasets/fire_kitchen_v21_20261219"),
    )
    parser.add_argument(
        "--out-holdout-root",
        type=Path,
        default=Path("D:/SRTP_Datasets/fire_independent_holdout_v1_20261219"),
    )
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    for out_dir in (args.out_train_root, args.out_holdout_root):
        if out_dir.exists():
            if not args.overwrite:
                raise SystemExit(f"Output directory already exists (use --overwrite): {out_dir}")
            shutil.rmtree(out_dir)

    # 1. Raw-byte SHA protection for the 4 historical reserved holdout images (never decoded)
    reserved_shas = {p.name: sha256_file(p) for p in RESERVED_HOLDOUTS if p.is_file()}
    reserved_sha_set = set(reserved_shas.values())

    # 2. Index legacy val (243) and legacy test (286) to prevent any new D-Fire leakage into them
    legacy_eval_items: list[dict[str, Any]] = []
    for split in ("val", "test"):
        img_dir = LEGACY_DIR / "images" / split
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            legacy_eval_items.append(
                {
                    "id": f"legacy_{split}/{p.name}",
                    "sha256": sha256_file(p),
                    "dhash": compute_dhash_for_path(p),
                }
            )
    legacy_shas = {x["sha256"] for x in legacy_eval_items}
    legacy_dhashes = [x["dhash"] for x in legacy_eval_items]
    print(f"[1/5] Indexed legacy val/test: {len(legacy_eval_items)} images ({time.monotonic()-t0:.1f}s)", flush=True)

    # 3. Load v20 build_manifest.json and separate kitchen core vs generic_fire
    v20_manifest = json.loads((V20_DIR / "build_manifest.json").read_text(encoding="utf8"))
    v20_kitchen_core: list[dict[str, Any]] = []
    v20_generic_pool: list[dict[str, Any]] = []

    for row in v20_manifest["lineage"]:
        fname = row["image"]
        src_name = fname.split("__", 1)[0] if "__" in fname else row.get("origin", "other")
        # Map v20 filename prefixes to canonical source bucket
        if fname.startswith("commons_"):
            src_bucket = "commons_reviewed"
        elif fname.startswith("context3_"):
            src_bucket = "context_queue3"
        elif fname.startswith("context4_"):
            src_bucket = "context_queue4"
        elif fname.startswith("generic_fire__"):
            src_bucket = "generic_fire"
        elif fname.startswith("kitchen_stove_fire__"):
            src_bucket = "kitchen_stove_fire"
        elif fname.startswith("ks_flame__"):
            src_bucket = "ks_flame"
        elif fname.startswith("nofire_real_indoor__"):
            src_bucket = "nofire_real_indoor"
        elif fname.startswith("object_pan__"):
            src_bucket = "object_pan"
        elif "hard_negative" in fname or "crop" in fname:
            src_bucket = "hard_negative"
        elif fname.startswith("teammate_") or fname.startswith("reviewed_"):
            src_bucket = "teammate_review"
        else:
            src_bucket = src_name

        img_path = V20_DIR / "images/train" / fname
        lbl_path = V20_DIR / "labels/train" / f"{Path(fname).stem}.txt"
        lbl_text = lbl_path.read_text(encoding="utf8") if lbl_path.is_file() else ""
        if lbl_text.strip():
            validate_yolo(lbl_text)
        sha = sha256_file(img_path)
        assert sha not in reserved_sha_set, f"Reserved holdout hit in v20: {fname}"
        entry = {
            "id": f"v20/{fname}",
            "dest_name": f"v20__{fname}",
            "image": str(img_path),
            "label_text": lbl_text,
            "source": src_bucket,
            "sha256": sha,
            "dhash": compute_dhash_for_path(img_path),
            "has_fire": bool(lbl_text.strip()),
            "weight": assign_v20_weight(src_bucket),
        }
        if src_bucket == "generic_fire":
            v20_generic_pool.append(entry)
        else:
            v20_kitchen_core.append(entry)

    # Diversified downsample of generic_fire: 795 -> 250
    v20_generic_selected = greedy_diverse_select(
        v20_generic_pool,
        limit=250,
        min_hamming=INTRA_DEDUP_DHASH_MIN,
        seed=args.seed,
    )
    print(
        f"[2/5] v20 kitchen core={len(v20_kitchen_core)}, generic_fire downsampled {len(v20_generic_pool)} -> {len(v20_generic_selected)} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )

    v20_selected = v20_kitchen_core + v20_generic_selected
    v20_shas = {x["sha256"] for x in v20_selected}
    v20_dhashes = [x["dhash"] for x in v20_selected]

    # 4. Load D-Fire index and split STRICTLY by source prefix:
    #    - PublicDataset -> SEALED independent holdout v1 ONLY (never enters train or val_clean!)
    #    - AoF + WEB     -> pool for train enrichment + clean dev val_clean (disjoint by dHash!)
    dfire_rows = [
        json.loads(line)
        for line in args.audit_index.read_text(encoding="utf8").splitlines()
        if line.strip()
    ]

    pub_fire_pool: list[dict[str, Any]] = []
    pub_empty_pool: list[dict[str, Any]] = []
    pub_smoke_neg_pool: list[dict[str, Any]] = []

    dev_fire_small_pool: list[dict[str, Any]] = []
    dev_fire_other_pool: list[dict[str, Any]] = []
    dev_empty_pool: list[dict[str, Any]] = []

    rng = random.Random(args.seed)
    # Pre-sample candidate pools before hashing images to keep runtime fast (~20-30s)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dfire_rows:
        prefix = r["prefix"]
        cat = r["category"]
        if prefix == "PublicDataset":
            if cat in ("fire_only", "fire_and_smoke"):
                by_bucket["pub_fire"].append(r)
            elif cat == "empty":
                by_bucket["pub_empty"].append(r)
            elif cat == "smoke_only":
                by_bucket["pub_smoke_neg"].append(r)
        elif prefix in ("AoF", "WEB"):
            if cat in ("fire_only", "fire_and_smoke"):
                # Prefer realistic indoor/medium-scale flames (area <= 0.35, min side >= 10px)
                if r["max_fire_area_frac"] <= 0.35 and (r["min_fire_side_px"] or 0) >= 10:
                    by_bucket[f"dev_{prefix}_fire_med"].append(r)
                else:
                    by_bucket[f"dev_{prefix}_fire_other"].append(r)
            elif cat == "empty":
                by_bucket[f"dev_{prefix}_empty"].append(r)

    def hydrate(rows: list[dict[str, Any]], cap: int, bucket_tag: str, seed_offset: int) -> list[dict[str, Any]]:
        sub = list(rows)
        random.Random(args.seed + seed_offset).shuffle(sub)
        out: list[dict[str, Any]] = []
        for r in sub[:cap]:
            img_p = Path(r["image"])
            sha = sha256_file(img_p)
            if sha in reserved_sha_set or sha in legacy_shas or sha in v20_shas:
                continue
            dh = compute_dhash_for_path(img_p)
            lbl_text = format_fire_yolo_label(r["fire_boxes"])
            out.append(
                {
                    "id": f"dfire/{r['split']}/{r['name']}",
                    "dest_name": f"dfire_{r['prefix'].lower()}_{r['category']}__{r['name']}",
                    "image": str(img_p),
                    "label_text": lbl_text,
                    "source": f"dfire_{r['prefix'].lower()}_{r['category']}",
                    "dfire_prefix": r["prefix"],
                    "dfire_category": r["category"],
                    "sha256": sha,
                    "dhash": dh,
                    "has_fire": bool(lbl_text.strip()),
                    "weight": 1,
                    "bucket": bucket_tag,
                }
            )
        return out

    # Hydrate PublicDataset (ALL fire + ALL empty + sample 300 smoke_only as no-fire plume distractors)
    pub_fire_pool = hydrate(by_bucket["pub_fire"], 500, "pub_fire", 10)
    pub_empty_pool = hydrate(by_bucket["pub_empty"], 300, "pub_empty", 11)
    pub_smoke_neg_pool = hydrate(by_bucket["pub_smoke_neg"], 300, "pub_smoke_neg", 12)

    # First freeze SEALED Independent Holdout from PublicDataset with strict zero overlap vs v20 & legacy
    forbid_for_holdout = legacy_dhashes + v20_dhashes
    holdout_fire = greedy_diverse_select(
        pub_fire_pool, limit=160, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=forbid_for_holdout, forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 101
    )
    holdout_empty = greedy_diverse_select(
        pub_empty_pool, limit=100, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=forbid_for_holdout + [x["dhash"] for x in holdout_fire],
        forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 102
    )
    holdout_smoke_neg = greedy_diverse_select(
        pub_smoke_neg_pool, limit=80, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=forbid_for_holdout + [x["dhash"] for x in holdout_fire + holdout_empty],
        forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 103
    )
    holdout_items = holdout_fire + holdout_empty + holdout_smoke_neg
    holdout_dhashes = [x["dhash"] for x in holdout_items]
    holdout_shas = {x["sha256"] for x in holdout_items}
    print(
        f"[3/5] Sealed Holdout (PublicDataset): fire={len(holdout_fire)}, empty={len(holdout_empty)}, "
        f"smoke_nofire={len(holdout_smoke_neg)}, total={len(holdout_items)} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )

    # Hydrate AoF + WEB pools (balanced between AoF controlled scenes and WEB diverse scenes)
    aof_fire_pool = hydrate(by_bucket["dev_AoF_fire_med"], 900, "aof_fire", 20)
    web_fire_pool = hydrate(by_bucket["dev_WEB_fire_med"], 1200, "web_fire", 21)
    aof_empty_pool = hydrate(by_bucket["dev_AoF_empty"], 900, "aof_empty", 22)
    web_empty_pool = hydrate(by_bucket["dev_WEB_empty"], 900, "web_empty", 23)

    # Exclude anything near legacy eval or sealed holdout
    global_eval_forbid = legacy_dhashes + holdout_dhashes

    # Carve clean dev validation (`val_clean`, ~200 images) FIRST so it's strictly disjoint from train
    val_forbid = global_eval_forbid + v20_dhashes
    val_aof_fire = greedy_diverse_select(
        aof_fire_pool, limit=50, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=val_forbid, forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 201
    )
    val_web_fire = greedy_diverse_select(
        web_fire_pool, limit=60, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=val_forbid + [x["dhash"] for x in val_aof_fire],
        forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 202
    )
    val_aof_empty = greedy_diverse_select(
        aof_empty_pool, limit=45, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=val_forbid + [x["dhash"] for x in val_aof_fire + val_web_fire],
        forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 203
    )
    val_web_empty = greedy_diverse_select(
        web_empty_pool, limit=45, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=val_forbid + [x["dhash"] for x in val_aof_fire + val_web_fire + val_aof_empty],
        forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 204
    )
    val_clean_items = val_aof_fire + val_web_fire + val_aof_empty + val_web_empty
    val_clean_shas = {x["sha256"] for x in val_clean_items}
    val_clean_dhashes = [x["dhash"] for x in val_clean_items]
    print(
        f"[4/5] Clean Dev-Val (AoF+WEB): fire={len(val_aof_fire)+len(val_web_fire)}, "
        f"empty={len(val_aof_empty)+len(val_web_empty)}, total={len(val_clean_items)} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )

    # Select D-Fire train enrichment strictly disjoint from val_clean, holdout, and legacy eval
    train_forbid = global_eval_forbid + val_clean_dhashes + v20_dhashes
    aof_fire_rem = [x for x in aof_fire_pool if x["sha256"] not in val_clean_shas and x["sha256"] not in holdout_shas]
    web_fire_rem = [x for x in web_fire_pool if x["sha256"] not in val_clean_shas and x["sha256"] not in holdout_shas]
    aof_empty_rem = [x for x in aof_empty_pool if x["sha256"] not in val_clean_shas and x["sha256"] not in holdout_shas]
    web_empty_rem = [x for x in web_empty_pool if x["sha256"] not in val_clean_shas and x["sha256"] not in holdout_shas]

    tr_aof_fire = greedy_diverse_select(
        aof_fire_rem, limit=300, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=train_forbid, forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 301
    )
    tr_web_fire = greedy_diverse_select(
        web_fire_rem, limit=450, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=train_forbid + [x["dhash"] for x in tr_aof_fire],
        forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 302
    )
    tr_aof_empty = greedy_diverse_select(
        aof_empty_rem, limit=150, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=train_forbid + [x["dhash"] for x in tr_aof_fire + tr_web_fire],
        forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 303
    )
    tr_web_empty = greedy_diverse_select(
        web_empty_rem, limit=150, min_hamming=INTRA_DEDUP_DHASH_MIN,
        forbidden_dhashes=train_forbid + [x["dhash"] for x in tr_aof_fire + tr_web_fire + tr_aof_empty],
        forbidden_min_hamming=CROSS_SPLIT_DHASH_MIN, seed=args.seed + 304
    )

    train_items = v20_selected + tr_aof_fire + tr_web_fire + tr_aof_empty + tr_web_empty

    # 5. Mandatory zero-leakage assertions across ALL split pairs
    leakage_checks = {
        "train_vs_val_clean": verify_zero_leakage(train_items, val_clean_items),
        "train_vs_holdout": verify_zero_leakage(train_items, holdout_items),
        "val_clean_vs_holdout": verify_zero_leakage(val_clean_items, holdout_items),
        "legacy_eval_vs_holdout": verify_zero_leakage(legacy_eval_items, holdout_items),
        "legacy_eval_vs_val_clean": verify_zero_leakage(legacy_eval_items, val_clean_items),
    }
    for check_name, res in leakage_checks.items():
        if res["exact_sha_overlap"] != 0 or res["near_dhash_overlap"] != 0:
            raise RuntimeError(f"Leakage check FAILED for {check_name}: {res}")

    # Verify reserved 4 holdout images are strictly absent from EVERY generated split
    all_shas = {x["sha256"] for x in train_items + val_clean_items + holdout_items}
    reserved_hits = sorted(name for name, sha in reserved_shas.items() if sha in all_shas)
    if reserved_hits:
        raise RuntimeError(f"Historical reserved holdout leaked: {reserved_hits}")

    # 6. Materialize v21 dataset on disk
    train_txt_lines: list[str] = []
    train_manifest_rows = []
    for item in train_items:
        dst_img, dst_lbl = copy_entry_to_dataset(
            Path(item["image"]), item["label_text"], args.out_train_root, "train", item["dest_name"]
        )
        w = int(item["weight"])
        assert 1 <= w <= MAX_ALLOWED_WEIGHT
        for _ in range(w):
            train_txt_lines.append(str(dst_img))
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
    for item in val_clean_items:
        dst_img, dst_lbl = copy_entry_to_dataset(
            Path(item["image"]), item["label_text"], args.out_train_root, "val_clean", item["dest_name"]
        )
        val_manifest_rows.append(
            {
                "id": item["id"],
                "filename": item["dest_name"],
                "image": str(dst_img),
                "label": str(dst_lbl),
                "source": item["source"],
                "sha256": item["sha256"],
                "dhash_hex": f"{item['dhash']:016x}",
                "has_fire": item["has_fire"],
            }
        )

    # Shuffle weighted train.txt deterministically
    random.Random(args.seed + 999).shuffle(train_txt_lines)
    train_txt_path = args.out_train_root / "train.txt"
    train_txt_path.write_text("\n".join(train_txt_lines) + "\n", encoding="utf8")

    data_yaml = (
        f"path: {args.out_train_root.as_posix()}\n"
        f"train: {train_txt_path.as_posix()}\n"
        f"val: {(args.out_train_root / 'images/val_clean').as_posix()}\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: fire\n"
    )
    (args.out_train_root / "data.yaml").write_text(data_yaml, encoding="utf8")

    # Also write eval manifest for val_clean (directly consumable by eval_board_parity_20261219.py)
    (args.out_train_root / "val_clean_eval_manifest.json").write_text(
        json.dumps({"role": "v21_clean_dev_val", "items": val_manifest_rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf8",
    )

    train_pos = sum(1 for x in train_items if x["has_fire"])
    train_neg = len(train_items) - train_pos
    v21_manifest = {
        "role": "v21_rebalanced_enriched_single_class_fire_dataset",
        "seed": args.seed,
        "max_allowed_weight": MAX_ALLOWED_WEIGHT,
        "cross_split_dhash_min": CROSS_SPLIT_DHASH_MIN,
        "intra_dedup_dhash_min": INTRA_DEDUP_DHASH_MIN,
        "train_unique_images": len(train_items),
        "train_weighted_entries": len(train_txt_lines),
        "train_positive_images": train_pos,
        "train_negative_images": train_neg,
        "train_negative_ratio": round(train_neg / len(train_items), 4),
        "train_source_counts": dict(Counter(x["source"] for x in train_items)),
        "train_weight_counts": dict(Counter(x["weight"] for x in train_items)),
        "val_clean_images": len(val_clean_items),
        "val_clean_positive_images": sum(1 for x in val_clean_items if x["has_fire"]),
        "val_clean_negative_images": sum(1 for x in val_clean_items if not x["has_fire"]),
        "val_clean_source_counts": dict(Counter(x["source"] for x in val_clean_items)),
        "leakage_checks": leakage_checks,
        "reserved_holdout_shas_protected": reserved_shas,
        "train_items": train_manifest_rows,
        "val_clean_items": val_manifest_rows,
    }
    (args.out_train_root / "build_manifest.json").write_text(
        json.dumps(v21_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )

    # 7. Materialize SEALED Independent Holdout v1
    holdout_manifest_rows = []
    for item in holdout_items:
        dst_img, dst_lbl = copy_entry_to_dataset(
            Path(item["image"]), item["label_text"], args.out_holdout_root, "test", item["dest_name"]
        )
        holdout_manifest_rows.append(
            {
                "id": item["id"],
                "filename": item["dest_name"],
                "image": str(dst_img),
                "label": str(dst_lbl),
                "source": item["source"],
                "dfire_prefix": item["dfire_prefix"],
                "dfire_category": item["dfire_category"],
                "sha256": item["sha256"],
                "dhash_hex": f"{item['dhash']:016x}",
                "has_fire": item["has_fire"],
            }
        )

    holdout_manifest = {
        "role": "SEALED_INDEPENDENT_HOLDOUT_V1_DO_NOT_TRAIN_OR_TUNE",
        "source_policy": "Exclusively disjoint D-Fire PublicDataset source family; zero SHA and zero dHash<=10 overlap with v20/v21/legacy/val_clean",
        "seed": args.seed,
        "total_images": len(holdout_items),
        "positive_images": sum(1 for x in holdout_items if x["has_fire"]),
        "negative_empty_images": sum(1 for x in holdout_items if x["dfire_category"] == "empty"),
        "negative_smoke_plume_images": sum(1 for x in holdout_items if x["dfire_category"] == "smoke_only"),
        "source_counts": dict(Counter(x["source"] for x in holdout_items)),
        "leakage_checks": leakage_checks,
        "items": holdout_manifest_rows,
    }
    (args.out_holdout_root / "holdout_manifest.json").write_text(
        json.dumps(holdout_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )

    print(
        f"[5/5] BUILD_DONE elapsed={time.monotonic()-t0:.1f}s | "
        f"v21 train={len(train_items)} unique ({len(train_txt_lines)} weighted, pos={train_pos}, neg={train_neg}) | "
        f"val_clean={len(val_clean_items)} | sealed_holdout={len(holdout_items)} | ALL LEAKAGE=0",
        flush=True,
    )


if __name__ == "__main__":
    main()

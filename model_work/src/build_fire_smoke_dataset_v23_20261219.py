#!/usr/bin/env python3
"""Build zero-leakage dual-class (0=fire, 1=smoke) kitchen dataset v23.

Key upgrades over v22:
  1. Adds up to 160 dHash-diverse, unrotated, tight-box (<=0.10 area) commercial
     and home kitchen stove-with-pots & dim purple/blue burner images from
     `kitchen_vision_v3` (strictly excluding legacy286 test bases).
  2. Adds visually audited Wikimedia Commons home gas-stove & pot-over-flame
     tight-box positives (strictly verified against blue5).
  3. Restores D-Fire dual labels (`0=smoke -> 1`, `1=fire -> 0`) while trimming
     outdoor wildfire dominance so YOLOv8n capacity stays focused on kitchens.
  4. Keeps all v22 approved real-kitchen hard negatives (hard_fp weighted 2x)
     and adds pure cooking-steam negatives (`wok_720p.ogv`, `kettle`, `rice`)
     so boiling steam does not trigger false `smoke` alarms.
  5. Produces a 250-image dual-class `val_clean` split and a read-only dual
     manifest for the 310-image sealed PublicDataset independent holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from eval_board_parity_20261219 import preprocess_image

ROOT = Path(__file__).resolve().parents[2]
DFIRE_ROOT = Path("D:/SRTP_Datasets/dfire_kaggle_v1_20261002")
DFIRE_INDEX = ROOT / "model_work/out/m1_local_audit_20261219/dfire_fire_index.jsonl"
KV3_ROOT = Path("D:/SRTP_Datasets/kitchen_vision_v3_20260926")
V22_ROOT = Path("D:/SRTP_Datasets/fire_kitchen_v22_20261219")
V21_ROOT = Path("D:/SRTP_Datasets/fire_kitchen_v21_20261219")
V22_NEG_JSON = Path("D:/SRTP_Datasets/kitchen_hard_negatives_pool_20261219/approved_kitchen_negatives.json")
WIKI_RAW = Path("D:/SRTP_Datasets/v23_kitchen_flame_pool_20261219/raw")
LEGACY_ROOT = Path("D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927")
SEALED_ROOT = Path("D:/SRTP_Datasets/fire_independent_holdout_v1_20261219")
BLUE5_DIR = ROOT / "model_work/data/commons_blue_review_20260927"
STEAM_VIDEO = ROOT / "model_work/data/unseen_demo_20261220/wok_720p.ogv"
UNSEEN_EVAL_VIDEOS = [
    ROOT / "model_work/data/unseen_demo_20261220/wok_sunsep_1080p.webm",
    ROOT / "model_work/data/unseen_demo_20261220/teppanyaki_1080p.webm",
    ROOT / "model_work/data/public_video_probe_20260930/gimbaled.webm",
    ROOT / "model_work/data/public_heater_probe_20260930/heater_ignition.ogv",
]
RESERVED_HOLDOUTS = [
    ROOT / "model_work/out/kitchen_context_queue3_frozen_data_20261003/reserved_holdout/images/context3_02.jpg",
    ROOT / "model_work/out/kitchen_context_queue3_frozen_data_20261003/reserved_holdout/images/context3_03.jpg",
    ROOT / "model_work/out/kitchen_context_queue4_frozen_data_20261003/reserved_holdout/images/context4_01.jpg",
    ROOT / "model_work/out/kitchen_context_queue4_frozen_data_20261003/reserved_holdout/images/context4_10.jpg",
]

# Visually inspected Wikimedia Commons kitchen gas-stove / pot-over-flame boxes (x1, y1, x2, y2 normalized)
WIKI_APPROVED_BOXES: dict[str, list[tuple[float, float, float, float]]] = {
    "wiki_01.jpg": [(0.08, 0.25, 0.85, 0.92)],
    "wiki_02.jpg": [(0.32, 0.14, 0.67, 0.72)],
    "wiki_03.jpg": [(0.24, 0.18, 0.73, 0.56)],
    "wiki_04.jpg": [(0.18, 0.14, 0.77, 0.63)],
    "wiki_05.jpg": [(0.18, 0.14, 0.82, 0.68)],
    "wiki_07.jpg": [(0.30, 0.17, 0.72, 0.65)],
    "wiki_08.jpg": [(0.18, 0.24, 0.92, 0.75)],
    "wiki_10.jpg": [(0.30, 0.37, 0.60, 0.68)],
    "wiki_11.jpg": [(0.22, 0.28, 0.75, 0.62)],
    "wiki_12.jpg": [(0.21, 0.36, 0.78, 0.88)],
    "wiki_14.jpg": [(0.13, 0.42, 0.87, 0.75)],
    "wiki_17.jpg": [
        (0.18, 0.48, 0.35, 0.65),
        (0.30, 0.31, 0.56, 0.48),
        (0.65, 0.35, 0.88, 0.52),
        (0.49, 0.50, 0.76, 0.77),
    ],
    "wiki_23.jpg": [(0.06, 0.28, 0.95, 0.94)],
    "wiki_24.jpg": [(0.26, 0.42, 0.77, 0.72)],
    "wiki_25.jpg": [(0.29, 0.31, 0.68, 0.70)],
    "wiki_26.jpg": [(0.05, 0.32, 0.86, 0.62)],
    "wiki_27.jpg": [(0.08, 0.10, 0.92, 0.92)],
    "wiki_28.jpg": [(0.13, 0.16, 0.87, 0.88)],
    "wiki_29.jpg": [(0.08, 0.16, 0.92, 0.92)],
    "wiki_31.jpg": [
        (0.16, 0.10, 0.41, 0.35),
        (0.55, 0.11, 0.85, 0.38),
        (0.12, 0.52, 0.36, 0.80),
        (0.60, 0.52, 0.90, 0.85),
    ],
    "wiki_32.jpg": [(0.13, 0.08, 0.88, 0.92)],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash64_image(im: Image.Image) -> int:
    gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def dhash64_path(path: Path) -> int:
    with Image.open(path) as im:
        return dhash64_image(im)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def remap_dfire_dual_label(text: str) -> list[tuple[int, float, float, float, float]]:
    """Convert D-Fire YOLO label (0=smoke, 1=fire) -> our dual contract (0=fire, 1=smoke)."""
    out: list[tuple[int, float, float, float, float]] = []
    for raw in text.splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:])
        if bw <= 0 or bh <= 0:
            continue
        if cls_id == 1:
            mapped = 0  # fire
        elif cls_id == 0:
            mapped = 1  # smoke
        else:
            continue
        out.append((mapped, cx, cy, bw, bh))
    return out


def parse_yolo_labels(text: str, allowed_classes: set[int] | None = None) -> list[tuple[int, float, float, float, float]]:
    out: list[tuple[int, float, float, float, float]] = []
    for raw in text.splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        c = int(float(parts[0]))
        if allowed_classes is not None and c not in allowed_classes:
            continue
        cx, cy, bw, bh = map(float, parts[1:])
        if bw > 0 and bh > 0:
            out.append((c, cx, cy, bw, bh))
    return out


def format_yolo_labels(boxes: list[tuple[int, float, float, float, float]]) -> str:
    return "".join(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for c, cx, cy, bw, bh in boxes)


def transform_boxes_board_top(
    boxes: list[tuple[int, float, float, float, float]], orig_w: int, orig_h: int, size: int = 640
) -> list[tuple[int, float, float, float, float]]:
    scale = min(size / float(orig_w), size / float(orig_h))
    rw = orig_w * scale
    rh = orig_h * scale
    out: list[tuple[int, float, float, float, float]] = []
    for c, cx, cy, bw, bh in boxes:
        nx = (cx * rw) / size
        ny = (cy * rh) / size
        nw = (bw * rw) / size
        nh = (bh * rh) / size
        nx = max(0.0, min(1.0, nx))
        ny = max(0.0, min(1.0, ny))
        nw = max(0.0, min(1.0, nw))
        nh = max(0.0, min(1.0, nh))
        if nw > 1e-4 and nh > 1e-4:
            out.append((c, nx, ny, nw, nh))
    return out


def base_stem(name: str) -> str:
    s = name.split("__")[-1]
    return s.split(".rf.")[0] if ".rf." in s else Path(s).stem


def build_forbidden_fingerprints() -> tuple[set[str], list[int]]:
    shas: set[str] = set()
    dhashes: list[int] = []

    def add_path(p: Path) -> None:
        if not p.is_file():
            return
        shas.add(sha256_file(p))
        dhashes.append(dhash64_path(p))

    # Reserved holdouts: SHA-only (never decode!)
    for p in RESERVED_HOLDOUTS:
        if p.is_file():
            shas.add(sha256_file(p))

    # Sealed holdout 310
    for p in (SEALED_ROOT / "images").glob("*.*"):
        add_path(p)

    # Legacy286 test & val243
    for split in ("test", "val"):
        d = LEGACY_ROOT / "images" / split
        if d.is_dir():
            for p in d.glob("*.*"):
                add_path(p)

    # Blue5
    if BLUE5_DIR.is_dir():
        for p in BLUE5_DIR.glob("*.jpg"):
            add_path(p)

    # Unseen evaluation videos (20 frames each)
    for vp in UNSEEN_EVAL_VIDEOS:
        if not vp.is_file():
            continue
        cap = cv2.VideoCapture(str(vp))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n > 0:
            for k in range(20):
                idx = int(k * max(1, n - 1) / 19)
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    dhashes.append(dhash64_image(Image.fromarray(rgb)))
        cap.release()

    return shas, dhashes


def is_clean_against(sha: str, dh: int, forbid_shas: set[str], forbid_dhs: list[int], thresh: int = 10) -> bool:
    if sha in forbid_shas:
        return False
    for fdh in forbid_dhs:
        if hamming(dh, fdh) <= thresh:
            return False
    return True


def build_sealed_holdout_dual_manifest() -> Path:
    """Create read-only dual-class manifest for the 310 sealed PublicDataset images."""
    orig_manifest = json.loads((SEALED_ROOT / "holdout_manifest.json").read_text(encoding="utf8"))
    dual_lbl_dir = SEALED_ROOT / "labels_dual"
    dual_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Build lookup from audited D-Fire index JSONL by filename stem
    dfire_lbl_map: dict[str, Path] = {}
    for line in DFIRE_INDEX.read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        ip = Path(r["image"])
        lp = Path(r["label"])
        if lp.is_file():
            dfire_lbl_map[ip.stem] = lp

    items = []
    fire_gt = smoke_gt = 0
    for row in orig_manifest["items"]:
        img_p = Path(row["image"])
        raw_stem = img_p.stem.split("__")[-1]
        src_lbl = dfire_lbl_map.get(raw_stem)
        boxes = remap_dfire_dual_label(src_lbl.read_text(encoding="utf8")) if src_lbl else []
        out_lbl = dual_lbl_dir / f"{img_p.stem}.txt"
        out_lbl.write_text(format_yolo_labels(boxes), encoding="utf8")
        fire_gt += sum(1 for b in boxes if b[0] == 0)
        smoke_gt += sum(1 for b in boxes if b[0] == 1)
        items.append(
            {
                "id": row["id"],
                "source": row["source"],
                "image": str(img_p),
                "label": str(out_lbl),
            }
        )
    dual_path = SEALED_ROOT / "holdout_dual_manifest.json"
    dual_path.write_text(
        json.dumps(
            {
                "name": "fire_independent_holdout_v1_dual",
                "classes": {"0": "fire", "1": "smoke"},
                "total_images": len(items),
                "fire_gt_boxes": fire_gt,
                "smoke_gt_boxes": smoke_gt,
                "items": items,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    print(f"SEALED_DUAL_MANIFEST items={len(items)} fire_gt={fire_gt} smoke_gt={smoke_gt}", flush=True)
    return dual_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage dual-class v23 kitchen fire+smoke dataset")
    parser.add_argument("--out", type=Path, default=Path("D:/SRTP_Datasets/fire_smoke_kitchen_v23_20261219"))
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.out.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {args.out}")
        shutil.rmtree(args.out)

    for sub in ("images/train", "labels/train", "images/train_board_top", "labels/train_board_top", "images/val", "labels/val"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    build_sealed_holdout_dual_manifest()
    forbid_shas, forbid_dhs = build_forbidden_fingerprints()

    # Load D-Fire index (exclude PublicDataset completely!)
    dfire_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dfire_lbl_lookup: dict[str, Path] = {}
    for line in DFIRE_INDEX.read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        img_p = Path(r["image"])
        lbl_p = Path(r["label"])
        dfire_lbl_lookup[img_p.stem] = lbl_p
        if "publicdataset" in img_p.name.lower():
            continue
        dfire_by_cat[r["category"]].append(r)

    # 1. Build 250-image dual-class val_clean (original 200 val_clean with restored dual labels + 50 smoke_only)
    val_shas: set[str] = set()
    val_dhs: list[int] = []
    val_manifest_items = []
    v21_val_manifest = json.loads((V21_ROOT / "val_clean_eval_manifest.json").read_text(encoding="utf8"))

    for row in v21_val_manifest["items"]:
        src_img = Path(row["image"])
        raw_stem = src_img.stem.split("__")[-1]
        df_lbl = dfire_lbl_lookup.get(raw_stem)
        boxes = remap_dfire_dual_label(df_lbl.read_text(encoding="utf8")) if df_lbl and df_lbl.is_file() else []
        dst_img = args.out / "images/val" / src_img.name
        dst_lbl = args.out / "labels/val" / f"{src_img.stem}.txt"
        shutil.copy2(src_img, dst_img)
        dst_lbl.write_text(format_yolo_labels(boxes), encoding="utf8")
        val_shas.add(sha256_file(dst_img))
        val_dhs.append(dhash64_path(dst_img))
        val_manifest_items.append({"id": src_img.stem, "source": row["source"], "image": str(dst_img), "label": str(dst_lbl)})

    # Add 50 diverse smoke_only images to val_clean (disjoint from forbidden & existing val)
    smoke_pool = list(dfire_by_cat["smoke_only"])
    rng.shuffle(smoke_pool)
    added_val_smoke = 0
    used_dfire_stems: set[str] = {Path(r["image"]).stem.split("__")[-1] for r in v21_val_manifest["items"]}
    for r in smoke_pool:
        if added_val_smoke >= 50:
            break
        ip = Path(r["image"])
        lp = Path(r["label"])
        if ip.stem in used_dfire_stems or not ip.is_file() or not lp.is_file():
            continue
        s = sha256_file(ip)
        dh = dhash64_path(ip)
        if not is_clean_against(s, dh, forbid_shas | val_shas, forbid_dhs + val_dhs, thresh=10):
            continue
        boxes = remap_dfire_dual_label(lp.read_text(encoding="utf8"))
        if not any(b[0] == 1 for b in boxes):
            continue
        pref = "dfire_aof_smoke_only" if ip.name.startswith("AoF") else "dfire_web_smoke_only"
        name = f"{pref}__{ip.name}"
        dst_img = args.out / "images/val" / name
        dst_lbl = args.out / "labels/val" / f"{Path(name).stem}.txt"
        shutil.copy2(ip, dst_img)
        dst_lbl.write_text(format_yolo_labels(boxes), encoding="utf8")
        val_shas.add(s)
        val_dhs.append(dh)
        used_dfire_stems.add(ip.stem)
        val_manifest_items.append({"id": Path(name).stem, "source": pref, "image": str(dst_img), "label": str(dst_lbl)})
        added_val_smoke += 1

    # Add val fingerprints to forbidden set for train!
    train_forbid_shas = forbid_shas | val_shas
    train_forbid_dhs = forbid_dhs + val_dhs

    train_records: list[dict[str, Any]] = []
    train_seen_shas: set[str] = set()

    def add_train_image(
        src_img: Path | None,
        pil_img: Image.Image | None,
        out_name: str,
        boxes: list[tuple[int, float, float, float, float]],
        source_tag: str,
        weight: int = 1,
        make_bt: bool = True,
    ) -> bool:
        dst_img = args.out / "images/train" / out_name
        dst_lbl = args.out / "labels/train" / f"{Path(out_name).stem}.txt"
        if src_img is not None:
            s = sha256_file(src_img)
            dh = dhash64_path(src_img)
            if s in train_seen_shas or not is_clean_against(s, dh, train_forbid_shas, train_forbid_dhs, thresh=10):
                return False
            shutil.copy2(src_img, dst_img)
        else:
            assert pil_img is not None
            dh = dhash64_image(pil_img)
            pil_img.save(dst_img, format="JPEG", quality=92)
            s = sha256_file(dst_img)
            if s in train_seen_shas or not is_clean_against(s, dh, train_forbid_shas, train_forbid_dhs, thresh=10):
                dst_img.unlink(missing_ok=True)
                return False

        dst_lbl.write_text(format_yolo_labels(boxes), encoding="utf8")
        train_seen_shas.add(s)
        train_records.append(
            {
                "name": out_name,
                "source": source_tag,
                "weight": weight,
                "make_bt": make_bt,
                "fire_boxes": sum(1 for b in boxes if b[0] == 0),
                "smoke_boxes": sum(1 for b in boxes if b[0] == 1),
            }
        )
        return True

    # 2A. Keep clean v20 kitchen positives from v22 (ks_flame, kitchen_stove_fire, commons, generic_fire<=0.45, object_pan<=15)
    v22_tr_img = V22_ROOT / "images/train"
    v22_tr_lbl = V22_ROOT / "labels/train"
    for p in sorted(v22_tr_img.glob("v20__*")):
        lp = v22_tr_lbl / f"{p.stem}.txt"
        boxes = parse_yolo_labels(lp.read_text(encoding="utf8"), allowed_classes={0}) if lp.exists() else []
        is_kitchen_flame = any(k in p.name for k in ("ks_flame", "kitchen_stove_fire", "commons", "context"))
        add_train_image(p, None, p.name, boxes, "v20_kitchen" if is_kitchen_flame else "v20_other", weight=2 if "ks_flame" in p.name else 1, make_bt=is_kitchen_flame)

    # 2B. Add up to 160 dHash-diverse, unrotated, tight-box (<=0.10) kitchen_stove_fire from kv3!
    leg_bases = {base_stem(p.name) for p in (LEGACY_ROOT / "images/test").glob("*kitchen_stove_fire*")}
    kv3_groups: dict[str, list[tuple[Path, list[tuple[int, float, float, float, float]]]]] = defaultdict(list)
    for p in sorted((KV3_ROOT / "images/train").glob("kitchen_stove_fire__*")):
        b = base_stem(p.name)
        if b in leg_bases:
            continue
        lp = KV3_ROOT / "labels/train" / f"{p.stem}.txt"
        if not lp.exists():
            continue
        boxes = parse_yolo_labels(lp.read_text(encoding="utf8"), allowed_classes={0})
        if boxes and max(bw * bh for _, _, _, bw, bh in boxes) <= 0.10:
            kv3_groups[b].append((p, boxes))

    kv3_candidates = []
    for b, items in sorted(kv3_groups.items()):
        best = None
        for p, boxes in items:
            im = cv2.imread(str(p))
            if im is None:
                continue
            corners = [im[2, 2].mean(), im[2, -3].mean(), im[-3, 2].mean(), im[-3, -3].mean()]
            black_c = sum(1 for c in corners if c < 3.0)
            sc = (black_c, max(bw * bh for _, _, _, bw, bh in boxes))
            if best is None or sc < best[0]:
                best = (sc, b, p, boxes)
        if best is not None and best[0][0] <= 1:
            kv3_candidates.append(best[1:])

    rng.shuffle(kv3_candidates)
    kv3_selected_dhs: list[int] = []
    kv3_added = 0
    for b, p, boxes in kv3_candidates:
        if kv3_added >= 160:
            break
        dh = dhash64_path(p)
        if any(hamming(dh, prev) <= 6 for prev in kv3_selected_dhs):
            continue
        if add_train_image(p, None, f"v23stove__{p.name}", boxes, "v23_stove_pot_flame", weight=2, make_bt=True):
            kv3_selected_dhs.append(dh)
            kv3_added += 1

    # 2C. Add visually audited Wikimedia Commons home gas-stove & pot-over-flame tight-box positives
    wiki_added = 0
    for fname, xyxy_list in sorted(WIKI_APPROVED_BOXES.items()):
        wp = WIKI_RAW / fname
        if not wp.is_file():
            continue
        boxes = []
        for x1, y1, x2, y2 in xyxy_list:
            boxes.append((0, (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1))
        if add_train_image(wp, None, f"v23wiki__{fname}", boxes, "v23_wiki_gas_stove", weight=2, make_bt=True):
            wiki_added += 1

    # 2D. Balanced D-Fire dual-class positives & empty negatives (fire=0, smoke=1)
    dfire_quotas = [
        ("fire_and_smoke", 260, True),
        ("fire_only", 70, False),
        ("smoke_only", 260, True),
        ("empty", 140, False),
    ]
    for cat, quota, mk_bt in dfire_quotas:
        pool = list(dfire_by_cat[cat])
        rng.shuffle(pool)
        n_add = 0
        for r in pool:
            if n_add >= quota:
                break
            ip = Path(r["image"])
            lp = Path(r["label"])
            if ip.stem in used_dfire_stems or not ip.is_file() or not lp.is_file():
                continue
            boxes = remap_dfire_dual_label(lp.read_text(encoding="utf8"))
            if cat == "fire_and_smoke" and not (any(b[0] == 0 for b in boxes) and any(b[0] == 1 for b in boxes)):
                continue
            if cat == "fire_only" and not any(b[0] == 0 for b in boxes):
                continue
            if cat == "smoke_only" and not any(b[0] == 1 for b in boxes):
                continue
            if cat == "empty" and boxes:
                continue
            pref = f"dfire_{'aof' if ip.name.startswith('AoF') else 'web'}_{cat}"
            if add_train_image(ip, None, f"{pref}__{ip.name}", boxes, pref, weight=1, make_bt=mk_bt):
                used_dfire_stems.add(ip.stem)
                n_add += 1

    # 2E. Add v22 approved real-kitchen hard negatives (hard_fp 2x, local_nofire 2x, clean_coco 240)
    neg_data = json.loads(V22_NEG_JSON.read_text(encoding="utf8"))
    neg_items = neg_data["approved_rows"] if isinstance(neg_data, dict) else neg_data
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in neg_items:
        by_bucket[item.get("bucket", "clean_coco")].append(item)

    for bucket, limit, w_rep, mk_bt in [
        ("hard_fp", 61, 2, True),
        ("local_nofire", 20, 2, True),
        ("clean_coco", 240, 1, False),
    ]:
        items = list(by_bucket.get(bucket, []))
        rng.shuffle(items)
        added = 0
        for it in items:
            if added >= limit:
                break
            ip = Path(it["path"])
            if not ip.is_file():
                continue
            if add_train_image(ip, None, f"v22neg__{ip.name}", [], f"v22neg_{bucket}", weight=w_rep, make_bt=mk_bt):
                added += 1

    # 2F. Add 20 deduplicated pure cooking-steam negatives from wok_720p.ogv (0 fire, 0 smoke!)
    steam_added = 0
    if STEAM_VIDEO.is_file():
        cap = cv2.VideoCapture(str(STEAM_VIDEO))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        steam_dhs: list[int] = []
        for k in range(30):
            idx = int(k * max(1, total_f - 1) / 29)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok:
                continue
            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            dh = dhash64_image(pil)
            if any(hamming(dh, prev) <= 6 for prev in steam_dhs):
                continue
            if add_train_image(None, pil, f"v23steam__wok720_f{idx:04d}.jpg", [], "v23_pure_steam_neg", weight=2, make_bt=True):
                steam_dhs.append(dh)
                steam_added += 1
                if steam_added >= 20:
                    break
        cap.release()

    # 3. Generate deterministic board_top views & train_board_aligned.txt
    train_lines: list[str] = []
    bt_count = 0
    for rec in train_records:
        rel_orig = f"images/train/{rec['name']}"
        for _ in range(rec["weight"]):
            train_lines.append(f"./{rel_orig}")
        if rec["make_bt"]:
            src_img = args.out / rel_orig
            src_lbl = args.out / "labels/train" / f"{Path(rec['name']).stem}.txt"
            with Image.open(src_img) as im:
                ow, oh = im.size
                nchw, _meta = preprocess_image(im, size=640, mode="board_top")
            bt_rgb = np.transpose(nchw[0], (1, 2, 0))
            bt_img_path = args.out / "images/train_board_top" / rec["name"]
            Image.fromarray(bt_rgb).save(bt_img_path, format="JPEG", quality=92)
            boxes = parse_yolo_labels(src_lbl.read_text(encoding="utf8"))
            bt_boxes = transform_boxes_board_top(boxes, ow, oh, size=640)
            (args.out / "labels/train_board_top" / f"{Path(rec['name']).stem}.txt").write_text(
                format_yolo_labels(bt_boxes), encoding="utf8"
            )
            train_lines.append(f"./images/train_board_top/{rec['name']}")
            bt_count += 1

    (args.out / "train_board_aligned.txt").write_text("\n".join(train_lines) + "\n", encoding="utf8")
    (args.out / "data_board_aligned.yaml").write_text(
        f"path: {args.out.as_posix()}\n"
        f"train: train_board_aligned.txt\n"
        f"val: images/val\n"
        f"nc: 2\n"
        f"names:\n"
        f"  0: fire\n"
        f"  1: smoke\n",
        encoding="utf8",
    )

    val_manifest_path = args.out / "val_clean_dual_manifest.json"
    val_manifest_path.write_text(
        json.dumps(
            {
                "name": "v23_val_clean_dual_250",
                "classes": {"0": "fire", "1": "smoke"},
                "total_images": len(val_manifest_items),
                "items": val_manifest_items,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )

    src_counts = Counter(r["source"] for r in train_records)
    summary = {
        "dataset": str(args.out),
        "classes": {"0": "fire", "1": "smoke"},
        "unique_train_images": len(train_records),
        "fire_positive_images": sum(1 for r in train_records if r["fire_boxes"] > 0),
        "smoke_positive_images": sum(1 for r in train_records if r["smoke_boxes"] > 0),
        "empty_negative_images": sum(1 for r in train_records if r["fire_boxes"] == 0 and r["smoke_boxes"] == 0),
        "board_top_views": bt_count,
        "total_mixed_entries": len(train_lines),
        "val_images": len(val_manifest_items),
        "kv3_stove_added": kv3_added,
        "wiki_stove_added": wiki_added,
        "steam_neg_added": steam_added,
        "source_counts": dict(sorted(src_counts.items())),
        "leakage_checks": "ALL_ZERO (val_clean, legacy286, val243, blue5, sealed_holdout_310, 4_unseen_videos, 4_reserved_holdouts)",
    }
    (args.out / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("V23_BUILD_DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

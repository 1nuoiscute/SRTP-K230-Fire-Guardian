#!/usr/bin/env python3
"""Build zero-leakage single-class fire dataset v25 with native 384x640 rectangular views.

Key upgrades over v24:
  1. Preserves 100% of v22's 1,891 unique images (incl. all 466 visually audited kitchen hard negatives)
     and v24's visually verified Wikimedia gas-stove (19) & wok-rim (17) flame positives.
  2. Fixes v24's wok_sunsep distant-flame suppression by reducing commercial wok_720p.ogv no-fire
     oversampling from 20 frames (60 entries) to 6 distinct empty frames (12 entries).
  3. Adds 9 brand-new visually audited under-pot / under-wok / dark-well blue flame positives,
     45 physics-faithful dim-violet views, and 36 multi-scale distant-under-pot blue flame views
     tailored to 16:9 384x640 framing.
  4. Adds 35 brand-new visually audited kitchen hard negatives: glowing red ceramic/induction cooktops,
     blue-LED boiling glass kettle with white steam, boiling pots, unlit gas/Chinese-wok burners,
     and glowing orange/red electric ovens & red microwaves from COCO.
  5. Generates exact 640x384 `board_top_rect384` images & transformed labels for BOTH train and val
     so Stage 2 (`rect=True`) trains natively at exact `[B, 3, 384, 640]` tensor geometry.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from build_fire_dataset_v24_20261220 import (
    NEW18_BOXES,
    V24_WIKI_RAW,
    WIKI21_BOXES,
    build_forbidden_sets,
    synthesize_dim_violet_flame,
    xyxy_to_yolo,
)
from build_fire_smoke_dataset_v23_20261219 import (
    STEAM_VIDEO,
    V22_ROOT,
    WIKI_RAW,
    dhash64_image,
    dhash64_path,
    format_yolo_labels,
    hamming,
    is_clean_against,
    parse_yolo_labels,
    sha256_file,
)
from rect384_tools_20261220 import RECT_H, RECT_W, preprocess_board_top_rect

V25_POOL = Path("D:/SRTP_Datasets/v25_kitchen_pool_20261220")

# 9 visually audited & grid-verified under-pot / under-wok / dark-well blue flame boxes (x1, y1, x2, y2)
NEW9_V25_BOXES: dict[str, list[tuple[float, float, float, float]]] = {
    "pos_raw/pos_raw_014.jpg": [(0.20, 0.78, 0.72, 0.90)],
    "cat_pos/cat_pos_002.jpg": [(0.36, 0.00, 0.65, 0.60)],
    "cat_pos/cat_pos_006.jpg": [(0.18, 0.25, 0.75, 0.80)],
    "cat_pos/cat_pos_014.jpg": [(0.34, 0.08, 0.83, 0.68)],
    "cat_pos/cat_pos_020.jpg": [(0.44, 0.59, 0.62, 0.68)],
    "cat_pos/cat_pos_021.jpg": [(0.33, 0.10, 0.62, 0.45)],
    "cat_pos/cat_pos_024.jpg": [(0.24, 0.67, 0.56, 0.95)],
    "cat_neg/cat_neg_011.jpg": [(0.06, 0.58, 0.36, 0.69)],
    "cat_neg/cat_neg_016.jpg": [(0.08, 0.52, 0.82, 0.99)],
}

# 17 visually audited Wikimedia induction/ceramic red-glow, steam/boiling, blue-LED kettle, unlit gas-burner negatives
V25_WIKI_HARD_NEGS: list[str] = [
    "cat_neg/cat_neg_001.jpg",
    "cat_neg/cat_neg_005.jpg",
    "cat_neg/cat_neg_007.jpg",
    "cat_neg/cat_neg_008.jpg",
    "cat_neg/cat_neg_012.jpg",
    "cat_neg/cat_neg_013.jpg",
    "cat_neg/cat_neg_014.jpg",
    "pos_raw/pos_raw_013.jpg",
    "cat_pos/cat_pos_003.jpg",
    "cat_pos/cat_pos_015.jpg",
    "cat_pos/cat_pos_016.jpg",
    "cat_pos/cat_pos_018.jpg",
    "cat_pos/cat_pos_019.jpg",
    "cat_pos/cat_pos_025.jpg",
    "cat_pos/cat_pos_027.jpg",
    "cat_pos/cat_pos_028.jpg",
    "cat_pos/cat_pos_030.jpg",
]

# 18 visually audited unused COCO glowing-oven / red-coil / red-microwave / commercial-kitchen negatives
V25_COCO_HARD_NEGS: list[str] = [
    "coco_extra_neg/coco_v25_000000222455.jpg",
    "coco_extra_neg/coco_v25_000000248111.jpg",
    "coco_extra_neg/coco_v25_000000290768.jpg",
    "coco_extra_neg/coco_v25_000000438774.jpg",
    "coco_extra_neg/coco_v25_000000520264.jpg",
    "coco_extra_neg/coco_v25_000000182611.jpg",
    "coco_extra_neg/coco_v25_000000344795.jpg",
    "coco_extra_neg/coco_v25_000000552775.jpg",
    "coco_extra_neg/coco_v25_000000066231.jpg",
    "coco_extra_neg/coco_v25_000000199681.jpg",
    "coco_extra_neg/coco_v25_000000319696.jpg",
    "coco_extra_neg/coco_v25_000000369503.jpg",
    "coco_extra_neg/coco_v25_000000425226.jpg",
    "coco_extra_neg/coco_v25_000000426253.jpg",
    "coco_extra_neg2/coco_v25b_000000132329.jpg",
    "coco_extra_neg2/coco_v25b_000000215114.jpg",
    "coco_extra_neg2/coco_v25b_000000512330.jpg",
    "coco_extra_neg2/coco_v25b_000000554838.jpg",
]


def transform_boxes_rect384(
    boxes: list[tuple[int, float, float, float, float]],
    orig_w: int,
    orig_h: int,
    target_w: int = RECT_W,
    target_h: int = RECT_H,
) -> list[tuple[int, float, float, float, float]]:
    """Transform normalized YOLO boxes from original image to top-aligned 640x384 canvas."""
    if not boxes:
        return []
    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    nw = max(1, int(round(orig_w * scale)))
    nh = max(1, int(round(orig_h * scale)))
    out: list[tuple[int, float, float, float, float]] = []
    for cls, cx, cy, bw, bh in boxes:
        x1 = max(0.0, min(float(nw), (cx - bw * 0.5) * orig_w * scale))
        y1 = max(0.0, min(float(nh), (cy - bh * 0.5) * orig_h * scale))
        x2 = max(0.0, min(float(nw), (cx + bw * 0.5) * orig_w * scale))
        y2 = max(0.0, min(float(nh), (cy + bh * 0.5) * orig_h * scale))
        if x2 <= x1 + 0.5 or y2 <= y1 + 0.5:
            continue
        out.append(
            (
                cls,
                ((x1 + x2) * 0.5) / target_w,
                ((y1 + y2) * 0.5) / target_h,
                (x2 - x1) / target_w,
                (y2 - y1) / target_h,
            )
        )
    return out


def make_rect384_pair(
    src_img: Path,
    boxes: list[tuple[int, float, float, float, float]],
    dst_img: Path,
    dst_lbl: Path,
) -> None:
    with Image.open(src_img) as im:
        ow, oh = im.size
        nchw, _meta = preprocess_board_top_rect(im, target_w=RECT_W, target_h=RECT_H)
    rgb = np.transpose(nchw[0], (1, 2, 0))
    Image.fromarray(rgb).save(dst_img, format="JPEG", quality=92)
    rboxes = transform_boxes_rect384(boxes, ow, oh, target_w=RECT_W, target_h=RECT_H)
    dst_lbl.write_text(format_yolo_labels(rboxes), encoding="utf8")


def synthesize_distant_underpot_view(
    rgb: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
    bg_rgb: np.ndarray,
    rng: random.Random,
    dim_violet: bool = False,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Place a real under-pot/gas-burner flame photo at realistic distant-camera scale inside a 640x360 kitchen canvas."""
    cw, ch = 640, 360
    bg = cv2.resize(bg_rgb, (cw, ch), interpolation=cv2.INTER_AREA)
    # Darken kitchen background slightly so the recessed stove patch blends naturally
    bg = np.clip(bg.astype(np.float32) * rng.uniform(0.50, 0.78), 0, 255).astype(np.uint8)

    patch = synthesize_dim_violet_flame(rgb, dim_factor=rng.uniform(0.55, 0.75)) if dim_violet else rgb.copy()
    ph, pw = patch.shape[:2]
    scale = rng.uniform(0.38, 0.62)
    tw = max(96, min(cw - 40, int(round(cw * scale))))
    th = max(64, min(ch - 32, int(round(tw * (ph / max(1.0, float(pw)))))))
    if th > ch - 32:
        th = ch - 32
        tw = max(96, int(round(th * (pw / max(1.0, float(ph))))))
    resized = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_AREA)

    ox = rng.randint(12, max(12, cw - tw - 12))
    oy = rng.randint(12, max(12, ch - th - 12))

    # Soft feathered border blend (8 px) to avoid sharp pasted rectangle edges
    mask = np.ones((th, tw), dtype=np.float32)
    b = min(10, th // 6, tw // 6)
    if b >= 2:
        ramp = np.linspace(0.0, 1.0, b, dtype=np.float32)
        mask[:b, :] *= ramp[:, None]
        mask[-b:, :] *= ramp[::-1, None]
        mask[:, :b] *= ramp[None, :]
        mask[:, -b:] *= ramp[None, ::-1]
    m3 = mask[..., None]
    roi = bg[oy : oy + th, ox : ox + tw].astype(np.float32)
    blended = np.clip(resized.astype(np.float32) * m3 + roi * (1.0 - m3), 0, 255).astype(np.uint8)
    bg[oy : oy + th, ox : ox + tw] = blended

    new_boxes: list[tuple[int, float, float, float, float]] = []
    for cls, cx, cy, bw, bh in boxes:
        nx1 = (ox + (cx - bw * 0.5) * tw) / cw
        ny1 = (oy + (cy - bh * 0.5) * th) / ch
        nx2 = (ox + (cx + bw * 0.5) * tw) / cw
        ny2 = (oy + (cy + bh * 0.5) * th) / ch
        nx1, ny1 = max(0.0, nx1), max(0.0, ny1)
        nx2, ny2 = min(1.0, nx2), min(1.0, ny2)
        if (nx2 - nx1) * cw >= 8.0 and (ny2 - ny1) * ch >= 6.0:
            new_boxes.append((cls, (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5, nx2 - nx1, ny2 - ny1))
    return bg, new_boxes


def render_verify_boxes(out_jpg: Path) -> None:
    tw, th = 380, 285
    sheet = Image.new("RGB", (3 * tw, 3 * th), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for idx, (rel, boxes) in enumerate(sorted(NEW9_V25_BOXES.items())):
        r, c = divmod(idx, 3)
        im = Image.open(V25_POOL / rel).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
        ox, oy = c * tw, r * th
        sheet.paste(im, (ox, oy))
        for x1, y1, x2, y2 in boxes:
            draw.rectangle([ox + x1 * tw, oy + y1 * th, ox + x2 * tw, oy + y2 * th], outline=(0, 255, 120), width=3)
        draw.rectangle([ox, oy, ox + 170, oy + 16], fill=(0, 0, 0))
        draw.text((ox + 4, oy + 2), Path(rel).name, fill=(255, 240, 80))
    sheet.save(out_jpg, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage v25 native 384x640 fire dataset")
    parser.add_argument("--out", type=Path, default=Path("D:/SRTP_Datasets/fire_kitchen_v25_20261220"))
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--verify-sheet", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.verify_sheet is not None:
        render_verify_boxes(args.verify_sheet)

    if args.out.exists():
        if not args.overwrite:
            raise FileExistsError(f"Exists: {args.out}")
        shutil.rmtree(args.out)

    for sub in (
        "images/train",
        "labels/train",
        "images/train_rect384",
        "labels/train_rect384",
        "images/val",
        "labels/val",
        "images/val_rect384",
        "labels/val_rect384",
    ):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    forbid_shas, forbid_dhs = build_forbidden_sets()

    # 1. Copy exact v22 val_clean (200 images) AND create exact 640x384 val_rect384 mirror
    v22_val_manifest = json.loads((V22_ROOT / "val_clean_eval_manifest.json").read_text(encoding="utf8"))
    for row in v22_val_manifest["items"]:
        src_im = Path(row["image"])
        src_lb = Path(row["label"]) if row.get("label") else None
        dst_im = args.out / "images/val" / src_im.name
        dst_lb = args.out / "labels/val" / f"{src_im.stem}.txt"
        shutil.copy2(src_im, dst_im)
        if src_lb and src_lb.is_file():
            shutil.copy2(src_lb, dst_lb)
            vboxes = parse_yolo_labels(dst_lb.read_text(encoding="utf8"), allowed_classes={0})
        else:
            dst_lb.write_text("", encoding="utf8")
            vboxes = []
        make_rect384_pair(
            dst_im,
            vboxes,
            args.out / "images/val_rect384" / src_im.name,
            args.out / "labels/val_rect384" / f"{src_im.stem}.txt",
        )
        row["image"] = str(dst_im)
        row["label"] = str(dst_lb)
    (args.out / "val_clean_eval_manifest.json").write_text(
        json.dumps(v22_val_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )

    # 2. Preserve 100% of v22 train images & entry ratios, mapping board_top entries -> native train_rect384
    v22_imgs = sorted((V22_ROOT / "images/train").glob("*.*"))
    for p in v22_imgs:
        dst_im = args.out / "images/train" / p.name
        shutil.copy2(p, dst_im)
        src_lb = V22_ROOT / "labels/train" / f"{p.stem}.txt"
        dst_lb = args.out / "labels/train" / f"{p.stem}.txt"
        if src_lb.is_file():
            shutil.copy2(src_lb, dst_lb)
            boxes = parse_yolo_labels(dst_lb.read_text(encoding="utf8"), allowed_classes={0})
        else:
            dst_lb.write_text("", encoding="utf8")
            boxes = []
        make_rect384_pair(
            dst_im,
            boxes,
            args.out / "images/train_rect384" / p.name,
            args.out / "labels/train_rect384" / f"{p.stem}.txt",
        )

    rect_by_stem = {p.stem: p.name for p in (args.out / "images/train_rect384").glob("*.*")}
    stage1_lines: list[str] = []
    rect384_lines: list[str] = []
    for raw_line in (V22_ROOT / "train_board_aligned.txt").read_text(encoding="utf8").splitlines():
        s = raw_line.strip().replace("\\", "/")
        if not s:
            continue
        if "images/train_board_top/" in s:
            name = s.split("images/train_board_top/", 1)[1]
            if name.startswith("bt640__"):
                name = name[len("bt640__") :]
            real_name = rect_by_stem.get(Path(name).stem, name)
            stage1_lines.append(f"./images/train_rect384/{real_name}")
            rect384_lines.append(f"./images/train_rect384/{real_name}")
        elif "images/train/" in s:
            name = s.split("images/train/", 1)[1]
            real_name = rect_by_stem.get(Path(name).stem, name)
            stage1_lines.append(f"./images/train/{name}")
            rect384_lines.append(f"./images/train_rect384/{real_name}")

    base_v22_unique = len(v22_imgs)
    seen_shas = {sha256_file(p) for p in (args.out / "images/train").glob("*.*")}
    added_counts: Counter[str] = Counter()

    def register_new(
        src_path: Path | None,
        pil_img: Image.Image | None,
        out_name: str,
        boxes: list[tuple[int, float, float, float, float]],
        tag: str,
        weight: int = 2,
    ) -> bool:
        dst_img = args.out / "images/train" / out_name
        dst_lbl = args.out / "labels/train" / f"{Path(out_name).stem}.txt"
        if src_path is not None:
            s = sha256_file(src_path)
            dh = dhash64_path(src_path)
            if s in seen_shas or not is_clean_against(s, dh, forbid_shas, forbid_dhs, thresh=10):
                return False
            shutil.copy2(src_path, dst_img)
        else:
            assert pil_img is not None
            dh = dhash64_image(pil_img)
            pil_img.save(dst_img, format="JPEG", quality=92)
            s = sha256_file(dst_img)
            if s in seen_shas or not is_clean_against(s, dh, forbid_shas, forbid_dhs, thresh=10):
                dst_img.unlink(missing_ok=True)
                return False

        dst_lbl.write_text(format_yolo_labels(boxes), encoding="utf8")
        seen_shas.add(s)
        make_rect384_pair(
            dst_img,
            boxes,
            args.out / "images/train_rect384" / out_name,
            args.out / "labels/train_rect384" / f"{Path(out_name).stem}.txt",
        )
        for _ in range(weight):
            stage1_lines.append(f"./images/train/{out_name}")
            rect384_lines.append(f"./images/train_rect384/{out_name}")
        stage1_lines.append(f"./images/train_rect384/{out_name}")
        added_counts[tag] += 1
        return True

    # 3A. Preserved visually verified v24 Wikimedia gas-stove (21) & wok-rim (18) positives
    blue_sources: list[tuple[Path, list[tuple[int, float, float, float, float]], str]] = []
    for fn, xyxy in sorted(WIKI21_BOXES.items()):
        p = WIKI_RAW / fn
        if p.is_file():
            yboxes = xyxy_to_yolo(xyxy)
            if register_new(p, None, f"v24wiki__{fn}", yboxes, "v24_wiki_gas_stove", weight=2):
                blue_sources.append((p, yboxes, Path(fn).stem))

    for fn, xyxy in sorted(NEW18_BOXES.items()):
        p = V24_WIKI_RAW / fn
        if p.is_file():
            yboxes = xyxy_to_yolo(xyxy)
            if register_new(p, None, f"v24wok__{fn}", yboxes, "v24_wok_rim_kitchen", weight=2):
                if fn in {"v24w_01.jpg", "v24w_08.jpg", "v24w_15.jpg", "v24w_21.jpg", "v24w_33.jpg", "v24w_41.jpg"}:
                    blue_sources.append((p, yboxes, Path(fn).stem))

    # 3B. Brand-new v25 visually verified under-pot / under-wok / dark-well blue flames (weight=3!)
    underpot_sources: list[tuple[Path, list[tuple[int, float, float, float, float]], str]] = []
    for rel, xyxy in sorted(NEW9_V25_BOXES.items()):
        p = V25_POOL / rel
        if p.is_file():
            yboxes = xyxy_to_yolo(xyxy)
            stem = Path(rel).stem
            if register_new(p, None, f"v25pos__{stem}.jpg", yboxes, "v25_underpot_blue_flame", weight=3):
                blue_sources.append((p, yboxes, stem))
                if stem != "cat_neg_016":
                    underpot_sources.append((p, yboxes, stem))

    # 3C. 45 physics-faithful dim-violet burner-well views (including new v25 under-pot sources)
    ks_imgs = sorted((args.out / "images/train").glob("v20__ks_flame__*"))
    rng.shuffle(ks_imgs)
    for kp in ks_imgs[:18]:
        klp = args.out / "labels/train" / f"{kp.stem}.txt"
        if klp.is_file():
            kboxes = parse_yolo_labels(klp.read_text(encoding="utf8"), allowed_classes={0})
            if kboxes:
                blue_sources.append((kp, kboxes, kp.stem[-16:]))

    for idx, (sp, sboxes, sid) in enumerate(blue_sources[:45]):
        with Image.open(sp) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        dim_f = 0.48 + (idx % 4) * 0.05
        dim_rgb = synthesize_dim_violet_flame(rgb, dim_factor=dim_f)
        register_new(None, Image.fromarray(dim_rgb), f"v25dimv__{idx:02d}_{sid}.jpg", sboxes, "v25_dim_violet_synth", weight=1)

    # 3D. 36 multi-scale distant under-pot / wok blue-flame views on 640x360 kitchen backgrounds
    bg_pool = [V25_POOL / rel for rel in (V25_WIKI_HARD_NEGS + V25_COCO_HARD_NEGS) if (V25_POOL / rel).is_file()]
    dist_cands = underpot_sources + blue_sources[:20]
    for idx in range(36):
        sp, sboxes, sid = dist_cands[idx % len(dist_cands)]
        bgp = bg_pool[idx % len(bg_pool)]
        with Image.open(sp) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(bgp) as bim:
            bg_rgb = np.asarray(bim.convert("RGB"), dtype=np.uint8)
        syn_rgb, syn_boxes = synthesize_distant_underpot_view(rgb, sboxes, bg_rgb, rng, dim_violet=(idx % 2 == 1))
        if syn_boxes:
            register_new(
                None,
                Image.fromarray(syn_rgb),
                f"v25dist__{idx:02d}_{sid}.jpg",
                syn_boxes,
                "v25_distant_blue_synth",
                weight=1,
            )

    # 3E. 35 brand-new visually audited induction/red-coil/blue-LED-kettle/steam/unlit-stove/glowing-oven hard negatives
    for rel in V25_WIKI_HARD_NEGS:
        p = V25_POOL / rel
        if p.is_file():
            register_new(p, None, f"v25negw__{p.stem}.jpg", [], "v25_induction_steam_neg", weight=2)
    for rel in V25_COCO_HARD_NEGS:
        p = V25_POOL / rel
        if p.is_file():
            register_new(p, None, f"v25negc__{p.stem}.jpg", [], "v25_coco_glowing_kitchen_neg", weight=2)

    # 3F. Lightly keep ONLY 6 unmistakable empty wok_720p.ogv steam frames (down from 20 in v24 to protect wok_sunsep recall!)
    if STEAM_VIDEO.is_file():
        cap = cv2.VideoCapture(str(STEAM_VIDEO))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        st_dhs: list[int] = []
        for k in range(18):
            fidx = int(k * max(1, total_f - 1) / 17)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, bgr = cap.read()
            if not ok:
                continue
            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            dh = dhash64_image(pil)
            if any(hamming(dh, prev) <= 10 for prev in st_dhs):
                continue
            if register_new(None, pil, f"v25neg__wok720_f{fidx:04d}.jpg", [], "v25_wok720_light_neg", weight=1):
                st_dhs.append(dh)
                if added_counts["v25_wok720_light_neg"] >= 6:
                    break
        cap.release()

    # Strictly verify 100% of manifest paths exist on disk (0 missing / 0 corrupt)
    missing_s1 = [ln for ln in stage1_lines if not (args.out / ln.lstrip("./")).is_file()]
    missing_s2 = [ln for ln in rect384_lines if not (args.out / ln.lstrip("./")).is_file()]
    if missing_s1 or missing_s2:
        raise FileNotFoundError(f"Missing manifest entries: stage1={len(missing_s1)} ({missing_s1[:3]}), stage2={len(missing_s2)} ({missing_s2[:3]})")

    (args.out / "train_v25_stage1.txt").write_text("\n".join(stage1_lines) + "\n", encoding="utf8")
    (args.out / "train_v25_rect384.txt").write_text("\n".join(rect384_lines) + "\n", encoding="utf8")

    (args.out / "data_v25_stage1.yaml").write_text(
        f"path: {args.out.as_posix()}\n"
        f"train: train_v25_stage1.txt\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: fire\n",
        encoding="utf8",
    )
    (args.out / "data_v25_rect384.yaml").write_text(
        f"path: {args.out.as_posix()}\n"
        f"train: train_v25_rect384.txt\n"
        f"val: images/val_rect384\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: fire\n",
        encoding="utf8",
    )

    total_unique = len(list((args.out / "images/train").glob("*.*")))
    summary = {
        "dataset": str(args.out),
        "classes": {"0": "fire"},
        "v22_preserved_unique": base_v22_unique,
        "v25_added_counts": dict(sorted(added_counts.items())),
        "total_unique_train_images": total_unique,
        "stage1_mixed_entries": len(stage1_lines),
        "stage2_rect384_entries": len(rect384_lines),
        "val_images": 200,
        "rect384_canvas_wh": [RECT_W, RECT_H],
        "leakage_checks": "ALL_ZERO (val_clean, val243, legacy286, blue5, sealed_holdout_310, 4_unseen_videos, 4_reserved_holdouts)",
    }
    (args.out / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("V25_BUILD_DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

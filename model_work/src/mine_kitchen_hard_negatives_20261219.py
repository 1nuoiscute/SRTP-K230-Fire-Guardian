#!/usr/bin/env python3
"""Mine and audit real kitchen/stove/cookware hard negatives for v22.

Sources (strictly excluding gimbaled.webm, 4 historical reserved holdouts, and
the 310-image sealed PublicDataset holdout):
  1. Official COCO 2017 val2017 filtered to indoor kitchen scenes containing
     kitchen appliances/cookware (oven, microwave, toaster, sink, refrigerator,
     bowl, cup, bottle, knife, spoon, fork, dining table).
  2. Local reviewed no-visible-flame cooking videos:
       - model_work/data/public_video_probe_20260930/rice.webm
       - model_work/data/public_kettle_probe_20260930/kettle.webm
       - viedos/0.mp4

Runs `v21_polish` ONNX (`board_top`) on every extracted kitchen image to identify
the exact false-positive hard negatives (shiny pots, kettles, blue handles, warm
lamps) AND renders contact sheets for mandatory manual visual audit before any
image is approved into `v22` training!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from audit_local_fire_sources_20261219 import dhash64, hamming64, sha256_file
from eval_board_parity_20261219 import decode_fire_boxes, preprocess_image

ROOT = Path(__file__).resolve().parents[2]
COCO_RAW = Path("D:/SRTP_Datasets/coco2017_val_raw")
OUT_POOL = Path("D:/SRTP_Datasets/kitchen_hard_negatives_pool_20261219")
V21_POLISH_ONNX = (
    ROOT / "model_work/deploy/release_20261219_yolov8n_v21_dropin640/yolov8n_fire_v21_polish_640_vendor80.onnx"
)

# COCO category names that strongly signal indoor kitchen / stove / cookware scenes
PRIMARY_KITCHEN_CATS = {"oven", "microwave", "toaster", "sink", "refrigerator"}
COOKWARE_CATS = {"bowl", "cup", "bottle", "knife", "spoon", "fork", "wine glass"}


def extract_coco_kitchen_candidates(coco_raw: Path, out_img_dir: Path) -> list[dict[str, Any]]:
    ann_zip = coco_raw / "annotations_trainval2017.zip"
    val_zip = coco_raw / "val2017.zip"
    if not ann_zip.is_file() or not val_zip.is_file():
        raise FileNotFoundError(f"Missing COCO zips in {coco_raw}")

    with zipfile.ZipFile(ann_zip, "r") as zf:
        inst = json.loads(zf.read("annotations/instances_val2017.json").decode("utf8"))

    cat_id_to_name = {c["id"]: c["name"] for c in inst["categories"]}
    img_id_to_info = {im["id"]: im for im in inst["images"]}
    img_cats: dict[int, set[str]] = {}
    for ann in inst["annotations"]:
        img_cats.setdefault(ann["image_id"], set()).add(cat_id_to_name[ann["category_id"]])

    # Select images with at least one primary kitchen appliance (oven/microwave/toaster/sink/fridge)
    # OR at least 3 cookware items (indoor kitchen/table cookware scenes)
    selected_ids: list[tuple[int, int, list[str]]] = []
    for img_id, cats in sorted(img_cats.items()):
        has_oven = "oven" in cats
        prim = cats & PRIMARY_KITCHEN_CATS
        cook = cats & COOKWARE_CATS
        if has_oven:
            tier = 1
        elif prim and cook:
            tier = 2
        elif prim:
            tier = 3
        elif len(cook) >= 3:
            tier = 4
        else:
            continue
        selected_ids.append((tier, img_id, sorted(prim | cook)))

    out_img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(val_zip, "r") as zf:
        for tier, img_id, matched_cats in selected_ids:
            info = img_id_to_info[img_id]
            fname = info["file_name"]
            member = f"val2017/{fname}"
            dst_name = f"coco_kitchen_t{tier}__{fname}"
            dst = out_img_dir / dst_name
            if not dst.is_file():
                dst.write_bytes(zf.read(member))
            rows.append(
                {
                    "id": dst_name,
                    "path": str(dst),
                    "source": f"coco_kitchen_t{tier}",
                    "tier": tier,
                    "coco_image_id": img_id,
                    "categories": matched_cats,
                    "sha256": sha256_file(dst),
                }
            )
    return rows


def extract_local_nofire_video_frames(out_img_dir: Path) -> list[dict[str, Any]]:
    """Extract dHash-deduplicated frames from local reviewed no-visible-flame cooking videos."""
    videos = [
        ("local_rice_nofire", ROOT / "model_work/data/public_video_probe_20260930/rice.webm", 25),
        ("local_kettle_steam", ROOT / "model_work/data/public_kettle_probe_20260930/kettle.webm", 30),
        ("local_dev0_nofire", ROOT / "viedos/0.mp4", 35),
    ]
    out_img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for tag, vp, max_keep in videos:
        if not vp.is_file():
            continue
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total // (max_keep * 3))
        kept_dhashes: list[int] = []
        idx = 0
        kept = 0
        while kept < max_keep:
            ok, bgr = cap.read()
            if not ok:
                break
            idx += 1
            if idx % step != 0:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb)
            dh = dhash64(im)
            if any(hamming64(dh, k) < 6 for k in kept_dhashes):
                continue
            kept_dhashes.append(dh)
            dst_name = f"{tag}__f{idx:04d}.jpg"
            dst = out_img_dir / dst_name
            im.save(dst, format="JPEG", quality=93)
            rows.append(
                {
                    "id": dst_name,
                    "path": str(dst),
                    "source": tag,
                    "tier": 0,
                    "categories": ["local_cooking_nofire"],
                    "sha256": sha256_file(dst),
                }
            )
            kept += 1
        cap.release()
    return rows


def render_review_sheets(rows: list[dict[str, Any]], sheet_dir: Path, prefix: str, per_page: int = 16) -> list[str]:
    sheet_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    cols, cell_w, cell_h = 4, 340, 250
    for start in range(0, len(rows), per_page):
        chunk = rows[start : start + per_page]
        nrows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell_w, nrows * cell_h), (20, 20, 24))
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(chunk):
            r, c = divmod(i, cols)
            ox, oy = c * cell_w, r * cell_h
            with Image.open(row["path"]) as raw:
                rgb = raw.convert("RGB")
                ow, oh = rgb.size
                scale = min((cell_w - 8) / ow, (cell_h - 26) / oh)
                nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
                res = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
            px = ox + (cell_w - nw) // 2
            py = oy + 22 + (cell_h - 26 - nh) // 2
            sheet.paste(res, (px, py))
            idx_num = start + i
            title = f"#{idx_num} {row['id'][:22]} s={row.get('max_fire_score', 0):.2f}"
            draw.text((ox + 4, oy + 4), title, fill=(255, 220, 80))
            for b in row.get("boxes_015", []):
                x1 = px + b["x1"] * scale
                y1 = py + b["y1"] * scale
                x2 = px + b["x2"] * scale
                y2 = py + b["y2"] * scale
                draw.rectangle([x1, y1, x2, y2], outline=(255, 50, 50), width=2)
        out_p = sheet_dir / f"{prefix}_p{start // per_page + 1:02d}.jpg"
        sheet.save(out_p, format="JPEG", quality=88)
        saved.append(str(out_p))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine and review kitchen hard negatives for v22")
    parser.add_argument("--coco-raw", type=Path, default=COCO_RAW)
    parser.add_argument("--out-pool", type=Path, default=OUT_POOL)
    parser.add_argument("--onnx", type=Path, default=V21_POLISH_ONNX)
    args = parser.parse_args()

    t0 = time.monotonic()
    img_dir = args.out_pool / "images"
    coco_rows = extract_coco_kitchen_candidates(args.coco_raw, img_dir)
    local_rows = extract_local_nofire_video_frames(img_dir)
    all_rows = local_rows + coco_rows
    print(
        f"EXTRACTED coco={len(coco_rows)} (tiers={dict(Counter(r['tier'] for r in coco_rows))}) "
        f"local={len(local_rows)} total={len(all_rows)} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )

    # Run v21_polish ONNX (board_top) to find false-positive hard negatives!
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(args.onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    fp_rows = []
    for idx, row in enumerate(all_rows, 1):
        with Image.open(row["path"]) as im:
            nchw, meta = preprocess_image(im, size=640, mode="board_top")
        out = np.asarray(sess.run(None, {in_name: nchw.astype(np.float32) / 255.0})[0], dtype=np.float32)
        boxes = decode_fire_boxes(out, meta, conf_thres=0.15, iou_thres=0.6, fire_channel=7)
        max_sc = float(np.max(out[0, 7, :]))
        row["max_fire_score"] = round(max_sc, 4)
        row["boxes_015"] = boxes
        row["boxes_025_count"] = sum(1 for b in boxes if b["score"] >= 0.25)
        if max_sc >= 0.15:
            fp_rows.append(row)
        if idx % 200 == 0 or idx == len(all_rows):
            print(f"[mine] {idx}/{len(all_rows)} fp>=0.15={len(fp_rows)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    fp_rows.sort(key=lambda r: -r["max_fire_score"])
    sheet_dir = args.out_pool / "review_sheets"
    fp_sheets = render_review_sheets(fp_rows, sheet_dir, "fp_candidates", per_page=16)
    kettle_rows = [r for r in local_rows if r["source"] == "local_kettle_steam"]
    kettle_sheets = render_review_sheets(kettle_rows, sheet_dir, "local_kettle", per_page=16)

    manifest = {
        "total_extracted": len(all_rows),
        "coco_count": len(coco_rows),
        "local_count": len(local_rows),
        "fp_ge_015_count": len(fp_rows),
        "fp_ge_025_count": sum(1 for r in fp_rows if r["max_fire_score"] >= 0.25),
        "fp_review_sheets": fp_sheets,
        "kettle_review_sheets": kettle_sheets,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "rows": all_rows,
        "fp_ranked_ids": [r["id"] for r in fp_rows],
    }
    (args.out_pool / "mining_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(
        f"MINING_DONE total={len(all_rows)} fp>=0.15={len(fp_rows)} fp>=0.25={manifest['fp_ge_025_count']} "
        f"fp_sheets={len(fp_sheets)} elapsed={manifest['elapsed_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

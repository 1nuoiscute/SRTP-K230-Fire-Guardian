#!/usr/bin/env python3
"""Create deterministic K230 board_top (640x640 top-aligned 114-padded) training view.

Why:
  M0 proved that K230 `single_owner_vision.cc` feeds 16:9 camera frames placed at
  top-left (y=0..359) with 280px of gray-114 padding at the bottom, causing a
  standard center-letterboxed YOLOv8n to suffer a -0.327 F1 drop on 16:9 ks_flame.

This script deterministically generates exact `board_top` 640x640 padded images
and analytically transformed YOLO labels for non-square training images in
`fire_kitchen_v21_20261219`, and writes `train_board_aligned.txt` + `data_board_aligned.yaml`
mixing original images with board-top aligned images while keeping total per-source
exposure balanced and NEVER touching `val_clean`, `legacy`, or `sealed_holdout`.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from data_integrity import validate_yolo
from eval_board_parity_20261219 import preprocess_image

V21_ROOT = Path("D:/SRTP_Datasets/fire_kitchen_v21_20261219")


def transform_yolo_boxes_to_board_top(
    label_text: str,
    meta: dict[str, Any],
) -> str:
    """Analytically transform normalized YOLO boxes from original image to board_top canvas."""
    if not label_text.strip():
        return ""
    orig_w = float(meta["orig_w"])
    orig_h = float(meta["orig_h"])
    scale_x = float(meta["scale_x"])
    scale_y = float(meta["scale_y"])
    pad_x = float(meta["pad_x"])
    pad_y = float(meta["pad_y"])
    size = float(meta["size"])

    out_lines: list[str] = []
    for raw in label_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        cls, xc, yc, bw, bh = map(float, line.split()[:5])
        assert int(cls) == 0, f"Expected single-class fire (0), got {cls}"
        x1 = (xc - bw / 2.0) * orig_w * scale_x + pad_x
        y1 = (yc - bh / 2.0) * orig_h * scale_y + pad_y
        x2 = (xc + bw / 2.0) * orig_w * scale_x + pad_x
        y2 = (yc + bh / 2.0) * orig_h * scale_y + pad_y
        x1 = max(0.0, min(size, x1))
        y1 = max(0.0, min(size, y1))
        x2 = max(0.0, min(size, x2))
        y2 = max(0.0, min(size, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        nxc = ((x1 + x2) / 2.0) / size
        nyc = ((y1 + y2) / 2.0) / size
        nbw = (x2 - x1) / size
        nbh = (y2 - y1) / size
        out_lines.append(f"0 {nxc:.6f} {nyc:.6f} {nbw:.6f} {nbh:.6f}")

    result = ("\n".join(out_lines) + "\n") if out_lines else ""
    if result:
        validate_yolo(result)
    return result


def build_board_top_view(v21_root: Path, size: int = 640, seed: int = 20261219) -> dict[str, Any]:
    t0 = time.monotonic()
    manifest = json.loads((v21_root / "build_manifest.json").read_text(encoding="utf8"))
    img_out_dir = v21_root / "images" / "train_board_top"
    lbl_out_dir = v21_root / "labels" / "train_board_top"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    mixed_lines: list[str] = []
    bt_created = 0
    bt_skipped_square = 0
    src_bt_counts: Counter = Counter()

    for row in manifest["train_items"]:
        orig_img = Path(row["image"])
        orig_lbl = Path(row["label"])
        weight = int(row["weight"])
        src = row["source"]
        lbl_text = orig_lbl.read_text(encoding="utf8") if orig_lbl.is_file() else ""

        with Image.open(orig_img) as im:
            orig_w, orig_h = im.size
            # Non-square images (e.g. 16:9, 4:3, portrait) experience padding asymmetry on K230!
            aspect_diff = abs(orig_w - orig_h) / max(orig_w, orig_h)
            make_bt = aspect_diff >= 0.08
            if make_bt:
                nchw, meta = preprocess_image(im, size=size, mode="board_top", pad_value=114)
                hwc = nchw[0].transpose(1, 2, 0)
                bt_name = f"bt640__{orig_img.stem}.jpg"
                bt_img_path = img_out_dir / bt_name
                bt_lbl_path = lbl_out_dir / f"{Path(bt_name).stem}.txt"
                Image.fromarray(hwc, mode="RGB").save(bt_img_path, format="JPEG", quality=95)
                bt_lbl_text = transform_yolo_boxes_to_board_top(lbl_text, meta)
                bt_lbl_path.write_text(bt_lbl_text, encoding="utf8")
                bt_created += 1
                src_bt_counts[src] += 1

                # Preserve total weight budget: for weight>=2 split between orig & board_top;
                # for weight==1 include orig + board_top for kitchen/nofire and 50% for generic/dfire
                if weight >= 2:
                    bt_w = weight // 2
                    orig_w_cnt = weight - bt_w
                    mixed_lines.extend([str(orig_img)] * orig_w_cnt)
                    mixed_lines.extend([str(bt_img_path)] * bt_w)
                else:
                    mixed_lines.append(str(orig_img))
                    mixed_lines.append(str(bt_img_path))
            else:
                bt_skipped_square += 1
                mixed_lines.extend([str(orig_img)] * weight)

    random.Random(seed + 777).shuffle(mixed_lines)
    mixed_txt = v21_root / "train_board_aligned.txt"
    mixed_txt.write_text("\n".join(mixed_lines) + "\n", encoding="utf8")

    data_yaml = (
        f"path: {v21_root.as_posix()}\n"
        f"train: {mixed_txt.as_posix()}\n"
        f"val: {(v21_root / 'images/val_clean').as_posix()}\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: fire\n"
    )
    (v21_root / "data_board_aligned.yaml").write_text(data_yaml, encoding="utf8")

    summary = {
        "v21_root": str(v21_root),
        "size": size,
        "board_top_images_created": bt_created,
        "square_images_kept_as_is": bt_skipped_square,
        "mixed_train_entries": len(mixed_lines),
        "board_top_by_source": dict(src_bt_counts),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (v21_root / "board_top_view_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(f"BOARD_TOP_VIEW_DONE {summary}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build board-top 640 training view for v21")
    parser.add_argument("--v21-root", type=Path, default=V21_ROOT)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    build_board_top_view(args.v21_root, size=args.size, seed=args.seed)


if __name__ == "__main__":
    main()

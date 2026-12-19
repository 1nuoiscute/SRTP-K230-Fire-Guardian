#!/usr/bin/env python3
"""Render side-by-side visual comparison panels (Old Baseline vs New M2 Drop-in).

Draws Ground Truth (green), Old Deployed Baseline (orange), and New M2 Model (red)
on representative blue-flame, stove-flame, and indoor-nofire images evaluated under
exact K230 `board_top` preprocessing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from eval_board_parity_20261219 import load_dataset_items


def draw_panel(
    img_path: Path,
    gt_boxes: list[list[float]],
    pred_boxes: list[dict[str, float]],
    title: str,
    pred_color: tuple[int, int, int],
    panel_w: int = 480,
    panel_h: int = 320,
) -> Image.Image:
    with Image.open(img_path) as raw:
        rgb = raw.convert("RGB")
        ow, oh = rgb.size
        scale = min(panel_w / ow, (panel_h - 24) / oh)
        nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
        resized = rgb.resize((nw, nh), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (panel_w, panel_h), (28, 28, 32))
    ox = (panel_w - nw) // 2
    oy = 24 + (panel_h - 24 - nh) // 2
    canvas.paste(resized, (ox, oy))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, panel_w, 23], fill=(18, 18, 22))
    draw.text((6, 5), title[:72], fill=(235, 235, 240))

    for g in gt_boxes:
        x1, y1, x2, y2 = [ox + g[0] * scale, oy + g[1] * scale, ox + g[2] * scale, oy + g[3] * scale]
        draw.rectangle([x1, y1, x2, y2], outline=(40, 220, 90), width=2)
    for b in pred_boxes:
        x1, y1, x2, y2 = [ox + b["x1"] * scale, oy + b["y1"] * scale, ox + b["x2"] * scale, oy + b["y2"] * scale]
        draw.rectangle([x1, y1, x2, y2], outline=pred_color, width=2)
        draw.text((max(0, x1 + 2), max(24, y1 - 12)), f"{b['score']:.2f}", fill=pred_color)
    return canvas


def render_comparison(
    old_eval_json: Path,
    new_eval_json: Path,
    dataset_spec: str,
    out_dir: Path,
    max_cases: int = 16,
    conf_thres: float = 0.25,
    old_label: str = "OLD last640",
    new_label: str = "NEW v21",
) -> list[str]:
    root = Path(__file__).resolve().parents[2]
    items = load_dataset_items(dataset_spec, root)
    old_data = json.loads(old_eval_json.read_text(encoding="utf8"))["per_image"]
    new_data = json.loads(new_eval_json.read_text(encoding="utf8"))["per_image"]

    # Pick informative cases: all blue5 or diverse positives + false positives
    selected = []
    if len(items) <= max_cases:
        selected = items
    else:
        pos = [it for it in items if it["gt_xyxy"]]
        neg = [it for it in items if not it["gt_xyxy"]]
        # Prioritize cases where old and new disagree or have errors
        pos_sorted = sorted(
            pos,
            key=lambda it: abs(
                len([b for b in old_data.get(it["id"], {}).get("boxes_025", []) if b["score"] >= conf_thres])
                - len([b for b in new_data.get(it["id"], {}).get("boxes_025", []) if b["score"] >= conf_thres])
            ),
            reverse=True,
        )
        neg_sorted = sorted(
            neg,
            key=lambda it: (
                len([b for b in old_data.get(it["id"], {}).get("boxes_025", []) if b["score"] >= conf_thres])
                + len([b for b in new_data.get(it["id"], {}).get("boxes_025", []) if b["score"] >= conf_thres])
            ),
            reverse=True,
        )
        half = max_cases // 2
        selected = pos_sorted[:half] + neg_sorted[: max_cases - half]

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    # Pack 4 pairs per contact sheet (2 cols x 4 rows)
    for page_idx in range(0, len(selected), 4):
        chunk = selected[page_idx : page_idx + 4]
        sheet = Image.new("RGB", (480 * 2 + 12, 320 * len(chunk) + 12), (14, 14, 18))
        for r, item in enumerate(chunk):
            oid = item["id"]
            ob = [b for b in old_data.get(oid, {}).get("boxes_025", []) if b["score"] >= conf_thres]
            nb = [b for b in new_data.get(oid, {}).get("boxes_025", []) if b["score"] >= conf_thres]
            p_old = draw_panel(
                Path(item["image"]),
                item["gt_xyxy"],
                ob,
                f"{old_label} | {oid[:32]} | GT={len(item['gt_xyxy'])} P={len(ob)}",
                (255, 165, 30),
            )
            p_new = draw_panel(
                Path(item["image"]),
                item["gt_xyxy"],
                nb,
                f"{new_label} | {oid[:32]} | GT={len(item['gt_xyxy'])} P={len(nb)}",
                (255, 50, 50),
            )
            sheet.paste(p_old, (4, 4 + r * 320))
            sheet.paste(p_new, (488, 4 + r * 320))
        out_path = out_dir / f"compare_{dataset_spec.replace(':', '_').replace('/', '_')[-24:]}_p{page_idx // 4 + 1}.jpg"
        sheet.save(out_path, format="JPEG", quality=92)
        saved.append(str(out_path))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Render side-by-side comparison contact sheets")
    parser.add_argument("--old-json", required=True, type=Path)
    parser.add_argument("--new-json", required=True, type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--max-cases", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--old-label", default="OLD last640")
    parser.add_argument("--new-label", default="NEW v21")
    args = parser.parse_args()
    paths = render_comparison(
        args.old_json,
        args.new_json,
        args.dataset,
        args.out_dir,
        max_cases=args.max_cases,
        conf_thres=args.conf,
        old_label=args.old_label,
        new_label=args.new_label,
    )
    print(f"RENDER_DONE pages={len(paths)} files={paths}", flush=True)


if __name__ == "__main__":
    main()

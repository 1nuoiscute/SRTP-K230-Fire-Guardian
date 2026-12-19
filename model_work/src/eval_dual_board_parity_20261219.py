#!/usr/bin/env python3
"""Board-exact dual-class (ch7=fire, ch8=smoke) ONNX / WSL KModel Simulator evaluator."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from eval_board_parity_20261219 import (
    PREPROCESS_MODES,
    compute_ap50,
    decode_fire_boxes,
    evaluate_at_threshold,
    make_runner,
    preprocess_image,
    sha256_file,
)
from export_vendor80_dual_20261219 import FIRE_OUT_CH, SMOKE_OUT_CH, dual_zero_channels_max_abs


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_file():
        return p
    if sys.platform != "win32" and len(raw) >= 3 and raw[1] == ":" and raw[2] in ("/", "\\"):
        drive = raw[0].lower()
        rest = raw[3:].replace("\\", "/")
        alt = Path(f"/mnt/{drive}/{rest}")
        if alt.is_file():
            return alt
    return p


def load_dual_manifest(manifest_path: Path, max_images: int = 0) -> list[dict[str, Any]]:
    data = json.loads(manifest_path.read_text(encoding="utf8"))
    rows = data["items"] if isinstance(data, dict) else data
    items: list[dict[str, Any]] = []
    for row in rows:
        ip = _resolve_path(row["image"])
        lp = _resolve_path(row["label"]) if row.get("label") else None
        with Image.open(ip) as im:
            ow, oh = im.size
        fire_gt: list[list[float]] = []
        smoke_gt: list[list[float]] = []
        if lp and lp.is_file():
            for line in lp.read_text(encoding="utf8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:])
                x1, y1 = (cx - bw / 2.0) * ow, (cy - bh / 2.0) * oh
                x2, y2 = (cx + bw / 2.0) * ow, (cy + bh / 2.0) * oh
                if cls_id == 0:
                    fire_gt.append([x1, y1, x2, y2])
                elif cls_id == 1:
                    smoke_gt.append([x1, y1, x2, y2])
        items.append(
            {
                "id": row["id"],
                "source": row.get("source", "unknown"),
                "image": ip,
                "fire_gt": fire_gt,
                "smoke_gt": smoke_gt,
            }
        )
    if max_images > 0 and len(items) > max_images:
        # Stratified deterministic subset by source
        by_src: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            by_src.setdefault(it["source"], []).append(it)
        picked: list[dict[str, Any]] = []
        keys = sorted(by_src.keys())
        idx = 0
        while len(picked) < max_images:
            progressed = False
            for k in keys:
                if idx < len(by_src[k]) and len(picked) < max_images:
                    picked.append(by_src[k][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        items = picked
    return items


def run_dual_evaluation(
    model_path: Path,
    backend: str,
    manifest_path: Path,
    size: int = 640,
    preprocess_mode: str = "board_top",
    max_images: int = 0,
    fire_ch: int = FIRE_OUT_CH,
    smoke_ch: int = SMOKE_OUT_CH,
) -> dict[str, Any]:
    items = load_dual_manifest(manifest_path, max_images=max_images)
    runner = make_runner(backend, model_path)

    fire_items = [{"id": it["id"], "source": it["source"], "gt_xyxy": it["fire_gt"]} for it in items]
    smoke_items = [{"id": it["id"], "source": it["source"], "gt_xyxy": it["smoke_gt"]} for it in items]
    fire_preds: dict[str, list[dict[str, float]]] = {}
    smoke_preds: dict[str, list[dict[str, float]]] = {}
    per_image: dict[str, dict[str, Any]] = {}
    max_zero78 = 0.0
    t0 = time.monotonic()

    for idx, it in enumerate(items, 1):
        with Image.open(it["image"]) as im:
            nchw, meta = preprocess_image(im, size=size, mode=preprocess_mode)
        raw = runner(nchw)
        z78 = dual_zero_channels_max_abs(raw, fire_ch=fire_ch, smoke_ch=smoke_ch)
        max_zero78 = max(max_zero78, z78)
        f_boxes = decode_fire_boxes(raw, meta, conf_thres=0.01, iou_thres=0.6, max_pre_nms=300, max_det=100, fire_channel=fire_ch)
        s_boxes = decode_fire_boxes(raw, meta, conf_thres=0.01, iou_thres=0.6, max_pre_nms=300, max_det=100, fire_channel=smoke_ch)
        fire_preds[it["id"]] = f_boxes
        smoke_preds[it["id"]] = s_boxes
        per_image[it["id"]] = {
            "source": it["source"],
            "fire_gt": len(it["fire_gt"]),
            "smoke_gt": len(it["smoke_gt"]),
            "max_fire_score": float(np.max(raw[0, fire_ch, :])),
            "max_smoke_score": float(np.max(raw[0, smoke_ch, :])),
            "fire_boxes_025": len([b for b in f_boxes if b["score"] >= 0.25]),
            "smoke_boxes_025": len([b for b in s_boxes if b["score"] >= 0.25]),
        }
        if idx % 25 == 0 or idx == len(items):
            print(f"[dual:{backend}:{preprocess_mode}] {idx}/{len(items)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    thresholds = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

    def summarize(cls_items, cls_preds):
        ap50 = compute_ap50(cls_items, cls_preds, iou_thres=0.5)
        sweep = [evaluate_at_threshold(cls_items, cls_preds, th) for th in thresholds]
        best = max(sweep, key=lambda r: (r["f1"], -r["empty_fp_images"], r["conf"]))
        r025 = next(r for r in sweep if abs(r["conf"] - 0.25) < 1e-9)
        return {"ap50": round(ap50, 6), "at_025": r025, "best_f1": best}

    fire_res = summarize(fire_items, fire_preds)
    smoke_res = summarize(smoke_items, smoke_preds)
    return {
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "backend": backend,
        "manifest": str(manifest_path),
        "evaluated_images": len(items),
        "preprocess": preprocess_mode,
        "zero_78_max_abs": max_zero78,
        "fire": fire_res,
        "smoke": smoke_res,
        "mAP50_dual": round((fire_res["ap50"] + smoke_res["ap50"]) / 2.0, 6),
        "total_seconds": round(time.monotonic() - t0, 2),
        "per_image": per_image,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Board-exact dual-class (fire+smoke) evaluator")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", required=True, choices=("onnx", "kmodel"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--preprocess", choices=PREPROCESS_MODES, default="board_top")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    res = run_dual_evaluation(args.model, args.backend, args.manifest, preprocess_mode=args.preprocess, max_images=args.max_images)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    f, s = res["fire"], res["smoke"]
    print(
        f"DUAL_DONE {args.backend} ({args.preprocess}): "
        f"FIRE AP50={f['ap50']:.4f} F1@0.25={f['at_025']['f1']:.4f} eFP={f['at_025']['empty_fp_images']}/{f['at_025']['empty_images']} | "
        f"SMOKE AP50={s['ap50']:.4f} F1@0.25={s['at_025']['f1']:.4f} eFP={s['at_025']['empty_fp_images']}/{s['at_025']['empty_images']} | "
        f"zero78={res['zero_78_max_abs']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

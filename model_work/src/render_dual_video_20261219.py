#!/usr/bin/env python3
"""Render side-by-side comparison MP4: v22_last (left, fire) vs v23_dual (right, fire + smoke)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from eval_board_parity_20261219 import decode_fire_boxes, preprocess_image
from export_vendor80_dual_20261219 import FIRE_OUT_CH, SMOKE_OUT_CH
from render_side_by_side_video_20261219 import make_onnx_fn


def draw_dual_side(
    bgr: np.ndarray,
    fire_boxes: list[dict[str, float]],
    smoke_boxes: list[dict[str, float]],
    title: str,
    stats: str,
    fire_color: tuple[int, int, int],
    pw: int,
    ph: int,
    header_h: int = 56,
) -> np.ndarray:
    oh, ow = bgr.shape[:2]
    sx, sy = pw / ow, ph / oh
    img = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)

    for boxes, lbl_pref, col in [
        (smoke_boxes, "smoke", (255, 220, 60)),  # BGR cyan-blue
        (fire_boxes, "fire", fire_color),
    ]:
        for b in boxes:
            x1, y1 = int(round(b["x1"] * sx)), int(round(b["y1"] * sy))
            x2, y2 = int(round(b["x2"] * sx)), int(round(b["y2"] * sy))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            lbl = f"{lbl_pref} {b['score']:.2f}"
            ty = max(18, y1 - 6)
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), col, -1)
            cv2.putText(img, lbl, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 15, 15), 2, cv2.LINE_AA)

    canvas = np.full((ph + header_h, pw, 3), 24, dtype=np.uint8)
    canvas[header_h:, :, :] = img
    cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.60, fire_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, stats, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 235), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Render v22 vs v23 dual-class side-by-side MP4")
    parser.add_argument("--left-onnx", required=True, type=Path)
    parser.add_argument("--right-onnx", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--out-mp4", required=True, type=Path)
    parser.add_argument("--left-title", default="v22_last (fire only)")
    parser.add_argument("--right-title", default="v23_dual (fire + smoke)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    left_fn = make_onnx_fn(args.left_onnx, threads=args.threads)
    right_fn = make_onnx_fn(args.right_onnx, threads=args.threads)

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ow, oh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(640 / ow, 640 / oh)
    pw, ph = int(round(ow * scale)), int(round(oh * scale))
    header_h, sep_w = 56, 6
    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (pw * 2 + sep_w, ph + header_h))

    l_f_hit = r_f_hit = r_s_hit = 0
    idx = 0
    t0 = time.monotonic()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        idx += 1
        nchw, meta = preprocess_image(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), size=640, mode="board_top")
        l_raw = left_fn(nchw)
        r_raw = right_fn(nchw)
        lf = decode_fire_boxes(l_raw, meta, conf_thres=args.conf, iou_thres=0.6, fire_channel=FIRE_OUT_CH)
        rf = decode_fire_boxes(r_raw, meta, conf_thres=args.conf, iou_thres=0.6, fire_channel=FIRE_OUT_CH)
        rs = decode_fire_boxes(r_raw, meta, conf_thres=args.conf, iou_thres=0.6, fire_channel=SMOKE_OUT_CH)
        if lf:
            l_f_hit += 1
        if rf:
            r_f_hit += 1
        if rs:
            r_s_hit += 1

        left = draw_dual_side(
            bgr, lf, [], args.left_title,
            f"F{idx}/{total} | fire={len(lf)} hit={l_f_hit}",
            (30, 165, 255), pw, ph, header_h,
        )
        right = draw_dual_side(
            bgr, rf, rs, args.right_title,
            f"F{idx}/{total} | fire={len(rf)}({r_f_hit}) smoke={len(rs)}({r_s_hit})",
            (60, 230, 80), pw, ph, header_h,
        )
        out_f = np.full((ph + header_h, pw * 2 + sep_w, 3), 50, dtype=np.uint8)
        out_f[:, :pw, :] = left
        out_f[:, pw + sep_w :, :] = right
        writer.write(out_f)

    cap.release()
    writer.release()
    summary = {
        "video": str(args.video),
        "out_mp4": str(args.out_mp4),
        "frames": idx,
        "left_fire_frames": l_f_hit,
        "right_fire_frames": r_f_hit,
        "right_smoke_frames": r_s_hit,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    print("DUAL_VIDEO_DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

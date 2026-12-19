#!/usr/bin/env python3
"""Render side-by-side (OLD last640 vs NEW v21_polish) comparison MP4 videos.

Both models run with exact K230 `board_top` preprocessing (114 gray padding),
vendor80 channel-7 decoding, conf=0.25, NMS IoU=0.6.
Also saves keyframe comparison JPEGs where the two models differ most.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from eval_board_parity_20261219 import decode_fire_boxes, preprocess_image


def make_onnx_fn(model_path: Path, threads: int = 4):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def run(nchw_u8: np.ndarray) -> np.ndarray:
        return np.asarray(sess.run(None, {in_name: nchw_u8.astype(np.float32) / 255.0})[0], dtype=np.float32)

    return run


def draw_side(
    bgr: np.ndarray,
    boxes: list[dict[str, float]],
    header_title: str,
    stats_line: str,
    box_color: tuple[int, int, int],
    panel_w: int,
    panel_h: int,
    header_h: int = 56,
) -> np.ndarray:
    oh, ow = bgr.shape[:2]
    sx = panel_w / ow
    sy = panel_h / oh
    resized = cv2.resize(bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    for b in boxes:
        x1 = int(round(b["x1"] * sx))
        y1 = int(round(b["y1"] * sy))
        x2 = int(round(b["x2"] * sx))
        y2 = int(round(b["y2"] * sy))
        cv2.rectangle(resized, (x1, y1), (x2, y2), box_color, 2)
        lbl = f"fire {b['score']:.2f}"
        ty = max(18, y1 - 6)
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(resized, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), box_color, -1)
        cv2.putText(resized, lbl, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2, cv2.LINE_AA)

    canvas = np.full((panel_h + header_h, panel_w, 3), 24, dtype=np.uint8)
    canvas[header_h:, :, :] = resized
    cv2.putText(canvas, header_title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, box_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, stats_line, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 235), 1, cv2.LINE_AA)
    return canvas


def render_video_pair(
    video_path: Path,
    old_fn,
    new_fn,
    out_mp4: Path,
    out_keyframe_jpg: Path,
    conf: float = 0.25,
    panel_w: int = 450,
    panel_h: int = 800,
    max_frames: int = 0,
    old_title: str = "OLD last640 (2026-11)",
    new_title: str = "NEW v21_polish (2026-12)",
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Preserve aspect ratio cleanly inside panel_w x panel_h
    scale = min(panel_w / ow, panel_h / oh)
    pw = int(round(ow * scale))
    ph = int(round(oh * scale))
    header_h = 56
    sep_w = 6
    out_w = pw * 2 + sep_w
    out_h = ph + header_h

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (out_w, out_h))

    old_det_frames = 0
    new_det_frames = 0
    old_total_boxes = 0
    new_total_boxes = 0
    old_multi_box_frames = 0
    new_multi_box_frames = 0
    best_keyframes: list[tuple[float, int, np.ndarray]] = []
    t0 = time.monotonic()
    idx = 0

    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        idx += 1
        if max_frames > 0 and idx > max_frames:
            break

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        nchw, meta = preprocess_image(Image.fromarray(rgb), size=640, mode="board_top")

        old_boxes = decode_fire_boxes(old_fn(nchw), meta, conf_thres=conf, iou_thres=0.6, fire_channel=7)
        new_boxes = decode_fire_boxes(new_fn(nchw), meta, conf_thres=conf, iou_thres=0.6, fire_channel=7)

        if old_boxes:
            old_det_frames += 1
        if new_boxes:
            new_det_frames += 1
        old_total_boxes += len(old_boxes)
        new_total_boxes += len(new_boxes)
        if len(old_boxes) > 1:
            old_multi_box_frames += 1
        if len(new_boxes) > 1:
            new_multi_box_frames += 1

        old_max = old_boxes[0]["score"] if old_boxes else 0.0
        new_max = new_boxes[0]["score"] if new_boxes else 0.0

        left = draw_side(
            bgr,
            old_boxes,
            old_title,
            f"F{idx}/{total} | boxes={len(old_boxes)} max={old_max:.2f} | hit={old_det_frames} multi={old_multi_box_frames}",
            (30, 165, 255),  # BGR orange
            pw,
            ph,
            header_h,
        )
        right = draw_side(
            bgr,
            new_boxes,
            new_title,
            f"F{idx}/{total} | boxes={len(new_boxes)} max={new_max:.2f} | hit={new_det_frames} multi={new_multi_box_frames}",
            (60, 230, 80),  # BGR bright green
            pw,
            ph,
            header_h,
        )
        frame_out = np.full((out_h, out_w, 3), 50, dtype=np.uint8)
        frame_out[:, :pw, :] = left
        frame_out[:, pw + sep_w :, :] = right
        writer.write(frame_out)

        # Save up to 3 well-spaced interesting keyframes (where models differ most)
        diff_score = abs(len(old_boxes) - len(new_boxes)) * 2.0 + abs(new_max - old_max)
        if idx % 15 == 0:
            best_keyframes.append((diff_score, idx, frame_out.copy()))

        if idx % 200 == 0:
            print(f"[{video_path.name}] {idx}/{total} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    cap.release()
    writer.release()

    # Pick 3 well-spaced keyframes with highest visual difference
    best_keyframes.sort(key=lambda x: -x[0])
    picked: list[tuple[int, np.ndarray]] = []
    for _sc, fidx, img in best_keyframes:
        if all(abs(fidx - p[0]) >= max(30, idx // 6) for p in picked):
            picked.append((fidx, img))
            if len(picked) == 3:
                break
    picked.sort(key=lambda x: x[0])
    if picked and out_keyframe_jpg is not None:
        # Stack 3 keyframes horizontally (scaled down neatly)
        thumbs = [cv2.resize(im, (out_w // 2, out_h // 2), interpolation=cv2.INTER_AREA) for _, im in picked]
        strip = np.hstack(thumbs)
        cv2.imwrite(str(out_keyframe_jpg), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    summary = {
        "video": str(video_path),
        "out_mp4": str(out_mp4),
        "keyframe_jpg": str(out_keyframe_jpg) if out_keyframe_jpg is not None else None,
        "frames": idx,
        "fps": round(fps, 2),
        "conf": conf,
        "old_det_frames": old_det_frames,
        "old_empty_frames": idx - old_det_frames,
        "old_multi_box_frames": old_multi_box_frames,
        "old_avg_boxes": round(old_total_boxes / max(1, idx), 3),
        "new_det_frames": new_det_frames,
        "new_empty_frames": idx - new_det_frames,
        "new_multi_box_frames": new_multi_box_frames,
        "new_avg_boxes": round(new_total_boxes / max(1, idx), 3),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    print(f"VIDEO_DONE {video_path.name}: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Render side-by-side cooking comparison videos")
    parser.add_argument("--old-onnx", required=True, type=Path)
    parser.add_argument("--new-onnx", required=True, type=Path)
    parser.add_argument("--video", nargs="+", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--panel-w", type=int, default=640)
    parser.add_argument("--panel-h", type=int, default=640)
    parser.add_argument("--out-name", type=str, default="")
    parser.add_argument("--old-title", type=str, default="OLD last640 (2026-11)")
    parser.add_argument("--new-title", type=str, default="NEW v21_polish (2026-12)")
    parser.add_argument("--no-keyframes", action="store_true")
    args = parser.parse_args()

    old_fn = make_onnx_fn(args.old_onnx, threads=args.threads)
    new_fn = make_onnx_fn(args.new_onnx, threads=args.threads)
    results = []
    for vp in args.video:
        stem = vp.stem[:16]
        mp4_name = args.out_name if (args.out_name and len(args.video) == 1) else f"compare_{stem}_OLD_vs_NEW.mp4"
        out_mp4 = args.out_dir / mp4_name
        out_jpg = None if args.no_keyframes else (args.out_dir / f"keyframes_{stem}_OLD_vs_NEW.jpg")
        results.append(
            render_video_pair(
                vp, old_fn, new_fn, out_mp4, out_jpg,
                conf=args.conf, panel_w=args.panel_w, panel_h=args.panel_h,
                old_title=args.old_title, new_title=args.new_title,
            )
        )
    (args.out_dir / "video_compare_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()

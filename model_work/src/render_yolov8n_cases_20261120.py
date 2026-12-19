#!/usr/bin/env python3
"""Render representative YOLOv8n vs retained YOLO11s detection panels.

The case list is selected from the actual comparison output: blue-flame
diagnostics, video-7 blue-flame window, missed orange/visible flames in legacy
images, and no-fire false positives.  All boxes use the fixed comparison
threshold conf=0.25 / NMS IoU=0.6.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PLAN_DIR = ROOT / "model_work/out/fire_resolution_20261029"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def pick_key(keys, prefix, size):
    return next(key for key in keys if key.startswith(prefix) and key.endswith("@" + str(size)))


def load_image(row, videos):
    if row["kind"] == "video":
        source = videos[row["video_index"] - 1]
        capture = cv2.VideoCapture(source["path"])
        index = 0
        try:
            while True:
                ok, image = capture.read()
                if not ok:
                    raise ValueError("video ended")
                if index == row["frame_index"]:
                    return image
                index += 1
        finally:
            capture.release()
    return cv2.imread(row["image"])


def draw(image, boxes, color, title):
    canvas = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box["xyxy"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"{box['confidence']:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Existing output directory; never overwrite")
    args.out.mkdir(parents=True)
    rows = [json.loads(line) for line in (args.comparison / "predictions.jsonl").read_text(encoding="utf8").splitlines()]
    plan = read_json(PLAN_DIR / "plan.json")
    videos = plan["videos"]
    by_id = {row["id"]: row for row in rows}
    all_keys = sorted({key for row in rows for key in row["predictions"]})
    key_v18 = pick_key(all_keys, "yolo11s_v18_last", 640)
    key_v8_640 = pick_key(all_keys, "yolov8n_best", 640)
    key_v8_320 = pick_key(all_keys, "yolov8n_best", 320)
    panel_keys = [key_v18, key_v8_640, key_v8_320]
    palette = {key_v18: (255, 160, 0), key_v8_640: (0, 0, 255), key_v8_320: (255, 0, 255)}

    cases = [row["id"] for row in rows if row["kind"] == "blue"]
    cases.extend([f"video/7/{frame}" for frame in (560, 714)])
    legacy = [row for row in rows if row["kind"] == "legacy" and row.get("gt")]
    misses = [(len(row["gt"]), row["id"]) for row in legacy
              if not row["predictions"][key_v8_640]["boxes"]]
    cases.extend([case for _, case in sorted(misses, reverse=True)[:3]])
    negatives = [row for row in rows if row["kind"] == "legacy"
                 and row["provenance"] in {"nofire_real_indoor", "object_pan", "ks_nofire_confirmed"}]
    false_positives = sorted(((len(row["predictions"][key_v8_640]["boxes"]), row["id"]) for row in negatives),
                             reverse=True)
    cases.extend([case for count, case in false_positives if count > 0][:4])

    manifest = []
    for order, case_id in enumerate(dict.fromkeys(cases), 1):
        row = by_id[case_id]
        image = load_image(row, videos)
        if image is None:
            raise ValueError(f"decode failed: {case_id}")
        gt_boxes = [dict(confidence=1.0, xyxy=box) for box in row.get("gt", [])]
        panels = [draw(image, gt_boxes, (0, 255, 0), "ground truth")]
        panels += [draw(image, row["predictions"][key]["boxes"], palette[key], key) for key in panel_keys]
        height = max(panel.shape[0] for panel in panels)
        width = max(panel.shape[1] for panel in panels)
        normalized = []
        for panel in panels:
            canvas = np.full((height, width, 3), 32, dtype=np.uint8)
            canvas[:panel.shape[0], :panel.shape[1]] = panel
            normalized.append(canvas)
        combined = np.concatenate(normalized, axis=1)
        filename = f"{order:02d}_{case_id.replace('/', '_')}.jpg"
        cv2.imwrite(str(args.out / filename), combined, [cv2.IMWRITE_JPEG_QUALITY, 92])
        manifest.append(dict(order=order, case=case_id, kind=row["kind"], provenance=row.get("provenance"),
                             file=filename, gt=len(gt_boxes),
                             boxes={key: len(row["predictions"][key]["boxes"]) for key in panel_keys}))
    (args.out / "index.json").write_text(json.dumps(
        dict(cases=manifest, comparison=str(args.comparison.resolve()),
             note="Development media only; not an independent test set."),
        ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"rendered {len(manifest)} cases to {args.out}")


if __name__ == "__main__":
    main()

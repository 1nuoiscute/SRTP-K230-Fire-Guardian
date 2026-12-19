#!/usr/bin/env python3
"""Evaluate YOLOv8n baseline vs retained YOLO11s candidates on identical inputs.

Uses the hash-bound 1305-row development inventory from
model_work/out/fire_resolution_20261029/predictions.jsonl:
  286 legacy test images + 5 blue-flame diagnostics + 1014 video frames
  (video 7 all 734 frames; other 8 videos 307 sampled frames, with video7
  duplicates removed).

All models use conf=0.25, NMS IoU=0.6, max_det=300, FP32, rect=True, GPU 0.
YOLOv8n best/last are run at 320/480/640; retained YOLO11s candidates at 640.
AP is additionally computed with Ultralytics val on the original 243-image
development val split and the 286-image legacy test benchmark.

This is exposed development media; it is not an independent test set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from data_integrity import iou, matches, validate_yolo

ROOT = Path(__file__).resolve().parents[2]
PLAN_DIR = ROOT / "model_work/out/fire_resolution_20261029"
VAL_DATA = Path("D:/SRTP_Datasets/fire_kitchen_source_v20_20261003/data.yaml")
LEGACY_ROOT = Path("D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927")
CONFIG = dict(conf=0.25, iou=0.6, max_det=300, device=0, half=False, rect=True)
AP_CONFIG = dict(conf=0.001, iou=0.6, max_det=300, device=0, half=False, rect=True)
SIZES = {320, 480, 640}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def records(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def aggregate(scores):
    counts = {k: sum(r[k] for r in scores) for k in ("tp", "fp", "fn")}
    denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
    return dict(**counts, micro_f1=2 * counts["tp"] / denominator if denominator else None)


def empty_runs(rows, key):
    runs = []
    for row in rows:
        if row["predictions"][key]["boxes"]:
            continue
        frame = row["frame_index"]
        if not runs or frame != runs[-1]["end"] + 1:
            runs.append(dict(start=frame, end=frame, frames=1))
        else:
            runs[-1]["end"] = frame
            runs[-1]["frames"] += 1
    return runs


def model_specs(training: Path):
    specs = []
    for name in ("best", "last"):
        path = training / "native" / "weights" / f"{name}.pt"
        if not path.is_file():
            raise ValueError(f"Missing trained weight: {path}")
        specs.append(dict(label=f"yolov8n_{name}", weights=str(path), family="yolov8n",
                          sizes=[320, 480, 640]))
    for label, path, family in (
        ("yolo11s_v16_best", ROOT / "model_work/runs/fire-scratch-semantic-v16-r2-20261003/weights/best.pt", "yolo11s"),
        ("yolo11s_v18_last", ROOT / "model_work/runs/fire-frozen-flame-head-v18-20261003/weights/last.pt", "yolo11s"),
    ):
        if not path.is_file():
            raise ValueError(f"Missing retained YOLO11s weight: {path}")
        specs.append(dict(label=label, weights=str(path), family=family, sizes=[640]))
    for spec in specs:
        spec["sha256"] = sha256(Path(spec["weights"]))
    return specs


def validate_inputs():
    plan = read_json(PLAN_DIR / "plan.json")
    done = read_json(PLAN_DIR / "comparison_complete.json")
    if sha256(PLAN_DIR / "plan.json") != done["plan_sha256"]:
        raise ValueError("Historical input plan changed")
    if sha256(PLAN_DIR / "predictions.jsonl") != done["predictions_sha256"]:
        raise ValueError("Historical input predictions changed")
    rows = records(PLAN_DIR / "predictions.jsonl")
    if len(rows) != 1305 or len({r["id"] for r in rows}) != 1305:
        raise ValueError("Unexpected evaluation inventory")
    if Counter(r["kind"] for r in rows) != {"video": 1014, "legacy": 286, "blue": 5}:
        raise ValueError("Unexpected evaluation kind counts")
    for row in rows:
        if row["kind"] == "legacy" and not row.get("gt"):
            continue
        if row["kind"] in {"legacy", "blue"}:
            path = Path(row["image"])
            if sha256(path) != row["image_sha256"]:
                raise ValueError(f"Evaluation image changed: {path}")
    videos = plan["videos"]
    if len(videos) != 9:
        raise ValueError("Expected nine videos")
    for video in videos:
        if sha256(Path(video["path"])) != video["sha256"]:
            raise ValueError(f"Evaluation video changed: {video['path']}")
    return plan, rows


def run_inference(specs, rows, out: Path):
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    plan = read_json(PLAN_DIR / "plan.json")
    models = {spec["label"]: YOLO(spec["weights"]) for spec in specs}
    for spec in specs:
        if models[spec["label"]].names != {0: "fire"}:
            raise ValueError(f"Unexpected class names in {spec['label']}")
    keys = [f"{spec['label']}@{size}" for spec in specs for size in spec["sizes"]]
    warmed = set()

    def infer(model_name, size, image):
        network = models[model_name]
        signature = (model_name, size)
        if signature not in warmed:
            network.predict(image, imgsz=size, verbose=False, **CONFIG)
            warmed.add(signature)
        torch.cuda.synchronize()
        start = time.perf_counter()
        pred = network.predict(image, imgsz=size, verbose=False, **CONFIG)[0]
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - start) * 1000
        boxes = [
            dict(confidence=float(box.conf.item()), xyxy=[float(v) for v in box.xyxy[0].tolist()])
            for box in pred.boxes
        ]
        for box in boxes:
            x1, y1, x2, y2 = box["xyxy"]
            if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]
                    and 0.25 <= box["confidence"] <= 1 and all(math.isfinite(v) for v in box["xyxy"])):
                raise ValueError("Invalid predicted box")
        return dict(boxes=boxes, wall_ms=wall_ms, speed={k: float(v) for k, v in pred.speed.items()})

    results = []
    with (out / "predictions.jsonl").open("x", encoding="utf8") as stream:
        def process(row):
            predictions = dict(row.get("predictions", {}))
            if row["kind"] in {"legacy", "blue"}:
                image = cv2.imread(row["image"])
                if image is None:
                    raise ValueError(f"Decode failed: {row['image']}")
                if (image.shape[1], image.shape[0]) != (row["width"], row["height"]):
                    raise ValueError("Image geometry changed")
                for spec in specs:
                    for size in spec["sizes"]:
                        key = f"{spec['label']}@{size}"
                        predictions[key] = infer(spec["label"], size, image)
                results.append(dict(row, predictions=predictions))
                stream.write(json.dumps(results[-1], ensure_ascii=False) + "\n")
            else:
                return row

        image_rows = [row for row in rows if row["kind"] != "video"]
        for number, row in enumerate(image_rows, 1):
            process(row)
            if number % 100 == 0:
                stream.flush()
                print(f"images {number}/{len(image_rows)}", flush=True)

        video_rows = [row for row in rows if row["kind"] == "video"]
        by_video = {}
        for row in video_rows:
            by_video.setdefault(row["video_index"], {})[row["frame_index"]] = row
        for video_index in range(1, 10):
            wanted = by_video[video_index]
            source = plan["videos"][video_index - 1]
            capture = cv2.VideoCapture(source["path"])
            index = 0
            seen = set()
            try:
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    if index in wanted:
                        row = wanted[index]
                        pixel_sha = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
                        if pixel_sha != row["source_pixel_sha256"]:
                            raise ValueError("Video pixel identity changed")
                        predictions = dict(row.get("predictions", {}))
                        for spec in specs:
                            for size in spec["sizes"]:
                                key = f"{spec['label']}@{size}"
                                predictions[key] = infer(spec["label"], size, image)
                        results.append(dict(row, predictions=predictions))
                        stream.write(json.dumps(results[-1], ensure_ascii=False) + "\n")
                        seen.add(index)
                    index += 1
            finally:
                capture.release()
            if seen != set(wanted):
                raise ValueError(f"Missing video frames for video {video_index}")
            print(f"video {video_index}/9 done ({len(wanted)} frames)", flush=True)
        stream.flush()
    if len(results) != 1305:
        raise ValueError("Incomplete evaluation")
    return results, keys


def summarize(results, keys):
    summary = {}
    plan = read_json(PLAN_DIR / "plan.json")
    fps = {video["path"]: float(video.get("fps", 30)) for video in plan["videos"]}
    for key in keys:
        get = lambda row: row["predictions"][key]["boxes"]
        legacy = [row for row in results if row["kind"] == "legacy"]
        blue = [row for row in results if row["kind"] == "blue"]
        videos = [row for row in results if row["kind"] == "video"]
        video7 = [row for row in videos if row["video_index"] == 7]
        by_group = {}
        for provenance in sorted({row["provenance"] for row in legacy}):
            group = [row for row in legacy if row["provenance"] == provenance]
            by_group[provenance] = dict(
                images=len(group),
                images_with_boxes=sum(bool(get(row)) for row in group),
                boxes=sum(len(get(row)) for row in group),
                original_labels=aggregate([matches(row["gt"], [b["xyxy"] for b in get(row)]) for row in group]),
            )
        tight = [row for row in legacy if "visible_flame_boxes" in row]
        timings = {
            field: sorted(row["predictions"][key]["speed"].get(field, 0) for row in results)
            for field in ("preprocess", "inference", "postprocess")
        }
        wall = sorted(row["predictions"][key]["wall_ms"] for row in results)
        summary[key] = dict(
            legacy_by_provenance=by_group,
            legacy_original=aggregate([matches(row["gt"], [b["xyxy"] for b in get(row)]) for row in legacy]),
            visible_flame={
                str(threshold): aggregate([
                    matches(row["visible_flame_boxes"], [b["xyxy"] for b in get(row)], threshold=threshold)
                    for row in tight
                ]) for threshold in (0.3, 0.5)
            },
            blue_primary_localized_iou50=sum(
                max((iou(row["primary_box"], box["xyxy"]) for box in get(row)), default=0) >= 0.5
                for row in blue
            ),
            by_video={
                str(index): dict(
                    frames=len([row for row in videos if row["video_index"] == index]),
                    frames_with_boxes=sum(bool(get(row)) for row in videos if row["video_index"] == index),
                    boxes=sum(len(get(row)) for row in videos if row["video_index"] == index),
                ) for index in range(1, 10)
            },
            video7=dict(
                empty_frames=sum(not get(row) for row in video7),
                empty_runs=empty_runs(video7, key),
                fps=fps[plan["videos"][6]["path"]],
            ),
            timing_ms=dict(
                preprocess_median=statistics.median(timings["preprocess"]),
                inference_median=statistics.median(timings["inference"]),
                postprocess_median=statistics.median(timings["postprocess"]),
                wall_median=statistics.median(wall),
                wall_p95=wall[math.ceil(len(wall) * 0.95) - 1],
                count=len(wall),
            ),
        )
        summary[key]["legacy_original"]["precision"] = (
            summary[key]["legacy_original"]["tp"] /
            (summary[key]["legacy_original"]["tp"] + summary[key]["legacy_original"]["fp"])
            if summary[key]["legacy_original"]["tp"] + summary[key]["legacy_original"]["fp"] else None
        )
        summary[key]["legacy_original"]["recall"] = (
            summary[key]["legacy_original"]["tp"] /
            (summary[key]["legacy_original"]["tp"] + summary[key]["legacy_original"]["fn"])
            if summary[key]["legacy_original"]["tp"] + summary[key]["legacy_original"]["fn"] else None
        )
    return summary


def run_ap(specs, out: Path, training: Path):
    from ultralytics import YOLO

    legacy_yaml = out / "legacy_test.yaml"
    legacy_yaml.write_text(
        "path: D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927\n"
        "train: images/train\n"
        "val: images/test\n"
        "nc: 1\n"
        "names:\n  0: fire\n",
        encoding="utf8",
    )
    metrics = {}
    for spec in specs:
        model = YOLO(spec["weights"])
        sizes = spec["sizes"]
        for size in sizes:
            for split_name, data_path in (("val243", VAL_DATA), ("legacy286", legacy_yaml)):
                key = f"{spec['label']}@{size}:{split_name}"
                result = model.val(
                    data=str(data_path), imgsz=size, batch=8, **AP_CONFIG,
                    project=str(out / "val_runs"), name=key.replace(":", "_").replace("@", "_"),
                    exist_ok=False, plots=False, verbose=False,
                )
                metrics[key] = dict(
                    precision=float(result.box.mp), recall=float(result.box.mr),
                    map50=float(result.box.map50), map50_95=float(result.box.map),
                    fitness=float(result.fitness),
                )
                print(f"AP {key}: {metrics[key]}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-ap", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Existing output directory; never overwrite")
    plan, rows = validate_inputs()
    specs = model_specs(args.training.resolve())
    args.out.mkdir(parents=True)
    (args.out / "source_snapshot").mkdir()
    for name in (Path(__file__).name, "data_integrity.py"):
        (args.out / "source_snapshot" / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    protocol = dict(
        role="YOLOv8n vs retained YOLO11s on identical exposed development inputs",
        started_utc=datetime.now(timezone.utc).isoformat(),
        training=str(args.training.resolve()),
        models=specs,
        evaluation_inventory=dict(path=str(PLAN_DIR / "predictions.jsonl"),
                                  sha256=sha256(PLAN_DIR / "predictions.jsonl"),
                                  rows=len(rows), kinds=dict(Counter(row["kind"] for row in rows))),
        configuration=CONFIG, ap_configuration=AP_CONFIG,
        validation="243-image original within-source development val; not independent",
        legacy_test="286-image repeatedly-exposed regression benchmark; not independent",
        reserved_sources_used=False, quarantined_sources_used=False,
        on_board=False,
    )
    write_json(args.out / "plan.json", protocol)
    results, keys = run_inference(specs, rows, args.out)
    summary = summarize(results, keys)
    ap = None if args.skip_ap else run_ap(specs, args.out, args.training.resolve())
    write_json(args.out / "comparison_complete.json", dict(
        role=protocol["role"],
        completed_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=sha256(args.out / "plan.json"),
        predictions_sha256=sha256(args.out / "predictions.jsonl"),
        rows=len(results), keys=keys, results=summary, ap=ap,
        independent_test=False, on_board=False,
    ))
    print("evaluation complete", flush=True)


if __name__ == "__main__":
    main()

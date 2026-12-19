"""Paired resolution ablation on exposed fire development data only.

No training, label edits, reserved-source inference, default replacement, or
board deployment. Source/weight identities are frozen before inference.
"""
import argparse
import hashlib
import json
import math
import shutil
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from data_integrity import iou, matches

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("v18_last", "v24_last")
SIZES = (640, 960, 1280)
BACKGROUND = ("ks_nofire_confirmed", "object_pan", "nofire_real_indoor")
OUT_ROOT = ROOT / "model_work/out"
SAMPLES = OUT_ROOT / "project_v24_videos_20261028"
FULL = OUT_ROOT / "fire_video7_full_v24_20261028"
IMAGES = OUT_ROOT / "kitchen_proximal_v24_comparison_20261028"
CONFIG = dict(conf=0.25, iou=0.6, max_det=300, device=0, half=False, rect=True)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]


def checked_video_cache(directory):
    plan = read(directory / "plan.json")
    done = read(directory / "comparison_complete.json")
    if sha(directory / "plan.json") != done["plan_sha256"]:
        raise ValueError("Video plan changed")
    if sha(directory / "per_frame.jsonl") != done["per_frame_sha256"]:
        raise ValueError("Video cache changed")
    return plan, records(directory / "per_frame.jsonl")


def combine_video_rows(samples, full):
    """Reject duplicate or incomplete video inventories before source decoding."""
    sample_keys = [(r["video_index"], r["frame_index"]) for r in samples]
    full_keys = [r["frame_index"] for r in full]
    if len(samples) != 307 or len(set(sample_keys)) != 307:
        raise ValueError("Expected 307 unique historical video samples")
    if len(full) != 734 or set(full_keys) != set(range(734)):
        raise ValueError("Expected every frame of the 734-frame video")
    by_frame = {r["frame_index"]: r for r in full}
    for row in samples:
        if row["video_index"] == 7:
            other = by_frame[row["frame_index"]]
            if row["source_pixel_sha256"] != other["source_pixel_sha256"]:
                raise ValueError("Overlapping frame identity differs")
            if any(row["predictions"][n] != other["predictions"][n] for n in NAMES):
                raise ValueError("Overlapping baseline predictions differ")
    selected = {(r["video_index"], r["frame_index"]): r for r in samples if r["video_index"] != 7}
    selected.update({(7, r["frame_index"]): r for r in full})
    if len(selected) != 1014:
        raise ValueError("Unexpected merged frame inventory")
    return selected


def validate_boxes(boxes, width, height):
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        score = box["confidence"]
        if not all(math.isfinite(x) for x in (x1, y1, x2, y2, score)):
            raise ValueError("Nonfinite prediction")
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and 0.25 <= score <= 1):
            raise ValueError("Invalid prediction geometry or score")


def baseline_difference(current, previous):
    if len(current) != len(previous):
        return dict(count_equal=False, within_tolerance=False, max_coordinate_delta=None, max_score_delta=None)
    coordinate = max((abs(a - b) for x, y in zip(current, previous)
                      for a, b in zip(x["xyxy"], y["xyxy"])), default=0)
    confidence = max((abs(x["confidence"] - y["confidence"]) for x, y in zip(current, previous)), default=0)
    return dict(count_equal=True, within_tolerance=coordinate <= 0.05 and confidence <= 0.0002,
                max_coordinate_delta=coordinate, max_score_delta=confidence)


def empty_runs(rows, key):
    runs = []
    for row in rows:
        if not row["predictions"][key]["boxes"]:
            frame = row["frame_index"]
            if not runs or frame != runs[-1]["end"] + 1:
                runs.append(dict(start=frame, end=frame, frames=1))
            else:
                runs[-1]["end"] = frame
                runs[-1]["frames"] += 1
    return runs


def aggregate(scores):
    counts = {k: sum(r[k] for r in scores) for k in ("tp", "fp", "fn")}
    denom = 2 * counts["tp"] + counts["fp"] + counts["fn"]
    return dict(**counts, micro_f1=2 * counts["tp"] / denom if denom else None)


def summarize(rows, keys, fps):
    result = {}
    for key in keys:
        video = [r for r in rows if r["kind"] == "video"]
        legacy = [r for r in rows if r["kind"] == "legacy"]
        blue = [r for r in rows if r["kind"] == "blue"]
        tight = [r for r in legacy if "visible_flame_boxes" in r]
        video7 = [r for r in video if r["video_index"] == 7]
        get = lambda r: r["predictions"][key]["boxes"]
        runs = empty_runs(video7, key)
        times = sorted(r["predictions"][key]["wall_ms"] for r in rows)
        by_group = {}
        for group in sorted({r["provenance"] for r in legacy}):
            rr = [r for r in legacy if r["provenance"] == group]
            by_group[group] = dict(images=len(rr), images_with_boxes=sum(bool(get(r)) for r in rr),
                                   boxes=sum(len(get(r)) for r in rr),
                                   original_labels=aggregate([matches(r["gt"], [b["xyxy"] for b in get(r)]) for r in rr]))
        by_video = {}
        for index in range(1, 10):
            rr = [r for r in video if r["video_index"] == index]
            by_video[str(index)] = dict(frames=len(rr), frames_with_boxes=sum(bool(get(r)) for r in rr),
                                        boxes=sum(len(get(r)) for r in rr))
        result[key] = dict(
            by_video=by_video, legacy_by_provenance=by_group,
            legacy_original=aggregate([matches(r["gt"], [b["xyxy"] for b in get(r)]) for r in legacy]),
            visible_flame={str(t): aggregate([matches(r["visible_flame_boxes"], [b["xyxy"] for b in get(r)], threshold=t)
                                              for r in tight]) for t in (0.3, 0.5)},
            blue_primary_localized_iou50=sum(max((iou(r["primary_box"], b["xyxy"]) for b in get(r)), default=0) >= 0.5 for r in blue),
            video7=dict(empty_frames=sum(not get(r) for r in video7), empty_runs=runs,
                        max_empty_seconds=max((x["frames"] for x in runs), default=0) / fps),
            selected_visible_blue_window=dict(
                frame560_boxes=len(get(next(r for r in video7 if r["frame_index"] == 560))),
                frames708_719_with_boxes=sum(bool(get(r)) for r in video7 if 708 <= r["frame_index"] <= 719)),
            pc_wall_ms=dict(median=statistics.median(times), p95=times[math.ceil(len(times) * 0.95) - 1],
                            includes_preprocess_inference_nms=True, excludes_file_decode=True))
        model = key.split("@")[0]
        base = model + "@640"
        result[key]["video_changes_vs_640"] = dict(
            gained_any_box=sum(not r["predictions"][base]["boxes"] and bool(get(r)) for r in video),
            lost_all_boxes=sum(bool(r["predictions"][base]["boxes"]) and not get(r) for r in video))
    return result


def main():
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Output already exists; never overwrite prior results")
    sample_plan, sample_rows = checked_video_cache(SAMPLES)
    full_plan, full_rows = checked_video_cache(FULL)
    selected = combine_video_rows(sample_rows, full_rows)
    if sample_plan["configuration"] != dict(imgsz=640, **CONFIG) or full_plan["configuration"] != sample_plan["configuration"]:
        raise ValueError("Reference configuration differs")
    if sample_plan["videos"][6] != full_plan["source"]:
        raise ValueError("Video 7 identity differs")
    if sha(IMAGES / "comparison_complete.json") != "2ec24b855e668b8c5e66a2e0ce8283d3b51d74a0959e3558ca5e78aa40c17e88":
        raise ValueError("Image reference comparison changed")
    image_summary = read(IMAGES / "comparison_complete.json")
    local_inputs = IMAGES / "legacy_sources/local_inputs.json"
    legacy = read(local_inputs)
    if sha(local_inputs) != "1e1eee94197ac9ebd51f482b3b09b0b256eebf37e69f14e8d7510ad2638d3ba6":
        raise ValueError("Legacy image inventory changed")
    if len(legacy) != 286 or len({r["file"] for r in legacy}) != 286:
        raise ValueError("Legacy inventory invalid")
    counts = Counter(r["provenance"] for r in legacy if r["provenance"] in BACKGROUND)
    if counts != dict(zip(BACKGROUND, (75, 40, 100))):
        raise ValueError("Background inventory differs")
    models = {m["label"]: m for m in sample_plan["models"] if m["label"] in NAMES}
    if set(models) != set(NAMES):
        raise ValueError("Missing models")
    frozen = {}
    def freeze(path, expected=None):
        path = Path(path)
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Input identity differs: {path}")
        frozen[str(path)] = digest
    for folder in (SAMPLES, FULL):
        for filename in ("plan.json", "comparison_complete.json", "per_frame.jsonl"):
            freeze(folder / filename)
    freeze(IMAGES / "comparison_complete.json")
    freeze(local_inputs)
    cached_images = {}
    for name, model in models.items():
        freeze(model["weights"], model["expected_sha256"])
        if model["expected_sha256"] != image_summary["models"][name]["weights_sha256"]:
            raise ValueError("Image/video model identity differs")
        path = IMAGES / "legacy_sources" / (name + "_local_predictions.json")
        expected = image_summary["visible_flame"]["models"][name]["cached_predictions_sha256"]
        freeze(path, expected)
        cached_images[name] = {r["image"]: r for r in read(path)}
        if set(cached_images[name]) != {r["file"] for r in legacy}:
            raise ValueError("Cached image inventory differs")
    path = IMAGES / "visible_flame/v18_last_details.json"
    freeze(path, image_summary["visible_flame"]["models"]["v18_last"]["details_sha256"])
    tight = {r["image"]: r["visible_flame_boxes"] for r in read(path)}
    if len(tight) != 10 or sum(map(len, tight.values())) != 15 or not set(tight).issubset({r["file"] for r in legacy}):
        raise ValueError("Visible-flame geometry differs")
    blue_file = ROOT / "docs/blue_diagnostic_primary_boxes_20260930.json"
    freeze(blue_file)
    blue = read(blue_file)
    if len(blue) != 5:
        raise ValueError("Blue source inventory differs")
    for source in sample_plan["videos"]:
        freeze(source["path"], source["sha256"])
    for row in legacy:
        freeze(row["image"], row["sha256"])
        label = Path(row["image"]).parents[2] / "labels/test" / (Path(row["image"]).stem + ".txt")
        freeze(label, row["label_sha256"])
    for row in blue:
        freeze(ROOT / "model_work/data/commons_blue_review_20260927" / (row["slug"] + ".jpg"), row["sha256"])
    for path in (Path(__file__), Path(__file__).with_name("data_integrity.py")):
        freeze(path)
    args.out.mkdir(parents=True)
    snapshot = args.out / "source_snapshot"
    snapshot.mkdir()
    for path in (Path(__file__), Path(__file__).with_name("data_integrity.py")):
        shutil.copyfile(path, snapshot / path.name)
    plan = dict(
        role="Full-frame inference resolution ablation on exposed development media",
        started_utc=datetime.now(timezone.utc).isoformat(), models=list(models.values()), sizes=SIZES,
        configuration=CONFIG, videos=sample_plan["videos"], counts=dict(video=1014, legacy=286, blue=5),
        input_sha256=frozen, script_sha256=sha(__file__),
        environment=dict(python=__import__("sys").version, torch=torch.__version__, opencv=cv2.__version__,
                         ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0)),
        warmup="One untimed call for each model/resolution/source shape; synchronized batch-1 wall timing",
        baseline_tolerance=dict(coordinate_pixels=0.05, confidence=0.0002),
        match_iou=[0.3, 0.5], reserved_sources_used=False, quarantined_sources_used=False,
        independent_test=False, training=False, on_board=False,
        decision="Inspect recovered/lost video frames and background changes; no automatic default replacement")
    write(args.out / "plan.json", plan)
    torch.set_num_threads(2)
    nets = {n: YOLO(models[n]["weights"]) for n in NAMES}
    if any(net.names != {0: "fire"} for net in nets.values()):
        raise ValueError("Wrong model classes")
    keys = [f"{n}@{size}" for n in NAMES for size in SIZES]
    warmed = set()
    rows = []
    baseline_checks = []
    output = args.out / "predictions.jsonl"
    with output.open("x", encoding="utf8") as stream:
        def infer(im, record, old):
            h, w = im.shape[:2]
            predictions = {}
            for name in NAMES:
                for size in SIZES:
                    key = f"{name}@{size}"
                    signature = (key, h, w)
                    if signature not in warmed:
                        nets[name].predict(im, imgsz=size, **CONFIG, verbose=False)
                        warmed.add(signature)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    result = nets[name].predict(im, imgsz=size, **CONFIG, verbose=False)[0]
                    torch.cuda.synchronize()
                    wall_ms = (time.perf_counter() - start) * 1000
                    boxes = [dict(confidence=float(b.conf.item()), xyxy=b.xyxy[0].tolist()) for b in result.boxes]
                    validate_boxes(boxes, w, h)
                    predictions[key] = dict(boxes=boxes, wall_ms=wall_ms, engine_ms=result.speed)
                    if size == 640:
                        baseline_checks.append(dict(id=record["id"], model=name, **baseline_difference(boxes, old[name])))
            record.update(width=w, height=h, predictions=predictions)
            rows.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()

        for row in legacy:
            im = cv2.imread(row["image"])
            if im is None or list(im.shape[:2][::-1]) != row["size"]:
                raise ValueError("Image decode/size mismatch")
            record = dict(id="legacy/" + row["file"], kind="legacy", file=row["file"], image=row["image"],
                          image_sha256=row["sha256"], gt=row["gt"], provenance=row["provenance"])
            if row["file"] in tight:
                record["visible_flame_boxes"] = tight[row["file"]]
            infer(im, record, {n: cached_images[n][row["file"]]["predictions"] for n in NAMES})
            if len(rows) % 50 == 0:
                print(f"Images {len(rows)}/291", flush=True)
        for row in blue:
            path = ROOT / "model_work/data/commons_blue_review_20260927" / (row["slug"] + ".jpg")
            im = cv2.imread(str(path))
            if im is None:
                raise ValueError("Blue image unreadable")
            old = {n: next(r["predictions"] for r in image_summary["models"][n]["blue"]["per_image"] if r["slug"] == row["slug"]) for n in NAMES}
            infer(im, dict(id="blue/" + row["slug"], kind="blue", image=str(path), image_sha256=row["sha256"],
                           primary_box=row["primary_flame_xyxy"]), old)
        for number, source in enumerate(sample_plan["videos"], 1):
            wanted = {i: r for (v, i), r in selected.items() if v == number}
            cap = cv2.VideoCapture(source["path"])
            found = set()
            index = 0
            try:
                if not cap.isOpened():
                    raise ValueError("Video open failed")
                fps = cap.get(cv2.CAP_PROP_FPS)
                while True:
                    ok, im = cap.read()
                    if not ok:
                        break
                    if index in wanted:
                        ref = wanted[index]
                        pixel = hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()
                        if pixel != ref["source_pixel_sha256"]:
                            raise ValueError("Decoded source pixels differ")
                        infer(im, dict(id=f"video/{number}/{index}", kind="video", video_index=number,
                                       frame_index=index, time_seconds=ref["time_seconds"], fps=fps,
                                       source_pixel_sha256=pixel), {n: ref["predictions"][n] for n in NAMES})
                        found.add(index)
                        if number == 7 and len(found) % 150 == 0:
                            print(f"Video7 {len(found)}/734", flush=True)
                    index += 1
            finally:
                cap.release()
            if found != set(wanted) or (number == 7 and index != 734):
                raise ValueError("Video incomplete")
            print(f"Video {number}/9 done ({len(found)} paired frames)", flush=True)
    if len(rows) != 1305 or len({r["id"] for r in rows}) != 1305:
        raise ValueError("Incomplete or duplicate results")
    for path, digest in frozen.items():
        if sha(path) != digest:
            raise ValueError(f"Input changed during run: {path}")
    write(args.out / "baseline_reproduction.json", baseline_checks)
    done = dict(
        role=plan["role"], completed_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=sha(args.out / "plan.json"), predictions_sha256=sha(output),
        baseline_reproduction_sha256=sha(args.out / "baseline_reproduction.json"),
        rows=len(rows), predictions=len(rows) * len(keys),
        baseline_checks=len(baseline_checks),
        baseline_within_tolerance=sum(r["within_tolerance"] for r in baseline_checks),
        results=summarize(rows, keys, full_plan["fps"]), independent_test=False, on_board=False,
        limits="Any box is not a true-positive. Empty labels do not prove physical no-fire. "
               "Approximate exposed labels and correlated frames do not establish generalization. "
               "Timing is PC batch-1 timing, not K230 latency. No AP evaluation in this ablation.")
    write(args.out / "comparison_complete.json", done)
    print(json.dumps({k: v for k, v in done.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()


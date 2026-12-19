"""Evaluate all four V25 checkpoints on the frozen exposed comparison."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import eval_fire_resolution_20261029 as R

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "model_work/out/fire_resolution_20261029"
EXPECTED_PREDICTIONS = "682036b6a92355bc1ed4ece8e70d4cd9cb1ff7c31cf1ec147af94519815563c5"


def main():
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Comparison already exists")
    training = R.read(args.training / "training_complete.json")
    protocol = R.read(args.training / "protocol.json")
    if not training["paired_augmented_inputs_equal"] or training["actual_batches_per_arm"] != 1812:
        raise ValueError("Paired training incomplete")
    if R.sha(args.training / "protocol.json") != training["protocol_sha256"]:
        raise ValueError("Training protocol changed")
    done = R.read(REFERENCE / "comparison_complete.json")
    old_plan = R.read(REFERENCE / "plan.json")
    if (R.sha(REFERENCE / "predictions.jsonl") != EXPECTED_PREDICTIONS
            or done["predictions_sha256"] != EXPECTED_PREDICTIONS
            or R.sha(REFERENCE / "plan.json") != done["plan_sha256"]):
        raise ValueError("Exposed comparison changed")
    inputs = R.records(REFERENCE / "predictions.jsonl")
    if len(inputs) != 1305 or len({r["id"] for r in inputs}) != 1305:
        raise ValueError("Reference sample inventory differs")
    # The preceding experiment's implementation is preserved in its snapshot.
    # Bind historical evidence to those bytes, not to an editable working copy.
    frozen = {}
    for original, digest in old_plan["input_sha256"].items():
        path = Path(original)
        if (path.name in ("eval_fire_resolution_20261029.py", "data_integrity.py")
                and path.resolve().parent == Path(__file__).resolve().parent):
            path = REFERENCE / "source_snapshot" / path.name
        frozen[str(path)] = digest
    frozen[str(REFERENCE / "predictions.jsonl")] = EXPECTED_PREDICTIONS
    frozen[str(args.training / "training_complete.json")] = R.sha(args.training / "training_complete.json")
    models = {}
    for arm in ("fixed", "cycle"):
        for checkpoint in ("best", "last"):
            name = f"v25_{arm}_{checkpoint}"
            path = args.training / arm / "weights" / (checkpoint + ".pt")
            digest = training["arms"][arm]["checkpoints"][checkpoint + ".pt"]["sha256"]
            models[name] = dict(label=name, weights=str(path.resolve()), expected_sha256=digest)
            frozen[str(path)] = digest
    for path, digest in frozen.items():
        if R.sha(path) != digest:
            raise ValueError(f"Input changed: {path}")
    args.out.mkdir(parents=True)
    snapshot = args.out / "source_snapshot"
    snapshot.mkdir()
    for filename in (Path(__file__).name, "eval_fire_resolution_20261029.py", "data_integrity.py", "eval_fire_fulltest.py"):
        source = Path(__file__).with_name(filename)
        shutil.copyfile(source, snapshot / filename)
        frozen[str(source)] = R.sha(source)
    plan = dict(
        role="V25 paired fixed/scale training comparison on already-exposed development media",
        started_utc=datetime.now(timezone.utc).isoformat(), configuration=dict(imgsz=640, **R.CONFIG),
        models=list(models.values()), baseline_models=old_plan["models"],
        training_complete_sha256=R.sha(args.training / "training_complete.json"),
        baseline_predictions_sha256=EXPECTED_PREDICTIONS, videos=old_plan["videos"],
        input_sha256=frozen, counts=old_plan["counts"], reserved_sources_used=False,
        quarantined_sources_used=False, independent_test=False, on_board=False,
        timing="Baseline timings reused from preceding isolated run; candidate PC batch-1 timing, not K230")
    R.write(args.out / "plan.json", plan)
    torch.set_num_threads(2)
    nets = {n: YOLO(m["weights"]) for n, m in models.items()}
    if any(net.names != {0: "fire"} for net in nets.values()):
        raise ValueError("Model classes changed")
    keys = [n + "@640" for n in R.NAMES] + [n + "@640" for n in models]
    warmed = set()
    results = []
    with (args.out / "predictions.jsonl").open("x", encoding="utf8") as stream:
        def infer(im, old):
            h, w = im.shape[:2]
            if (w, h) != (old["width"], old["height"]):
                raise ValueError("Image size changed")
            row = {k: v for k, v in old.items() if k != "predictions"}
            row["predictions"] = {n + "@640": old["predictions"][n + "@640"] for n in R.NAMES}
            for name, net in nets.items():
                signature = (name, h, w)
                if signature not in warmed:
                    net.predict(im, imgsz=640, **R.CONFIG, verbose=False)
                    warmed.add(signature)
                torch.cuda.synchronize()
                start = time.perf_counter()
                pred = net.predict(im, imgsz=640, **R.CONFIG, verbose=False)[0]
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                boxes = [dict(confidence=float(b.conf.item()), xyxy=b.xyxy[0].tolist()) for b in pred.boxes]
                R.validate_boxes(boxes, w, h)
                row["predictions"][name + "@640"] = dict(boxes=boxes, wall_ms=elapsed, engine_ms=pred.speed)
            results.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()

        for row in inputs:
            if row["kind"] == "video":
                continue
            if R.sha(row["image"]) != row["image_sha256"]:
                raise ValueError("Image changed")
            im = cv2.imread(row["image"])
            if im is None:
                raise ValueError("Image decode failed")
            infer(im, row)
            if len(results) % 100 == 0:
                print(f"V25 images {len(results)}/291", flush=True)
        for number, source in enumerate(plan["videos"], 1):
            wanted = {r["frame_index"]: r for r in inputs if r["kind"] == "video" and r["video_index"] == number}
            cap = cv2.VideoCapture(source["path"])
            index = 0
            found = set()
            try:
                while True:
                    ok, im = cap.read()
                    if not ok:
                        break
                    if index in wanted:
                        row = wanted[index]
                        pixel = hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()
                        if pixel != row["source_pixel_sha256"]:
                            raise ValueError("Video pixels changed")
                        infer(im, row)
                        found.add(index)
                    index += 1
            finally:
                cap.release()
            if found != set(wanted) or (number == 7 and index != 734):
                raise ValueError("Missing video frames")
            print(f"V25 video {number}/9 complete", flush=True)
    if len(results) != 1305:
        raise ValueError("Incomplete predictions")
    summary = R.summarize(results, keys, R.read(R.FULL / "plan.json")["fps"])
    for key in keys:
        del summary[key]["video_changes_vs_640"]
        video = [r for r in results if r["kind"] == "video"]
        base = "v18_last@640"
        summary[key]["video_changes_vs_v18_640"] = dict(
            gained_any_box=sum(not r["predictions"][base]["boxes"] and bool(r["predictions"][key]["boxes"]) for r in video),
            lost_all_boxes=sum(bool(r["predictions"][base]["boxes"]) and not r["predictions"][key]["boxes"] for r in video))
    ap = {}
    for name, model in models.items():
        target = args.out / (name + "_legacy_ap")
        command = [sys.executable, "-B", str(Path(__file__).with_name("eval_fire_fulltest.py")),
                   "--weights", model["weights"], "--out", str(target)]
        with (args.out / (name + "_legacy_ap.log")).open("w", encoding="utf8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        ap[name] = R.read(target / "metrics_summary.json")
        if ap[name]["weights_sha256"] != model["expected_sha256"]:
            raise ValueError("AP weight identity differs")
        print(f"V25 {name} legacy AP complete", flush=True)
    for path, digest in frozen.items():
        if R.sha(path) != digest:
            raise ValueError(f"Input changed during evaluation: {path}")
    R.write(args.out / "comparison_complete.json", dict(
        role=plan["role"], rows=len(results), newly_inferred_predictions=len(results) * len(models),
        reused_baseline_predictions=len(results) * len(R.NAMES),
        plan_sha256=R.sha(args.out / "plan.json"),
        predictions_sha256=R.sha(args.out / "predictions.jsonl"), results=summary, legacy_ap=ap,
        completed_utc=datetime.now(timezone.utc).isoformat(), independent_test=False, on_board=False,
        limits="Exposed diagnostics and approximate labels; video any-box counts are not accuracy. "
               "No fresh-event, continuous physical no-fire, or board acceptance."))
    print("V25 image/video/AP comparison complete", flush=True)


if __name__ == "__main__":
    main()


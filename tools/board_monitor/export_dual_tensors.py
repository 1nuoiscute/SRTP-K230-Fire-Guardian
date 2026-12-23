"""Export real raw tensors. No decoded boxes are passed to the C++ process."""
import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from offline_video_fusion_bench import Detector, board_top, decode, digest


def export(root, baseline, out):
    report = json.loads((baseline/"summary.json").read_text(encoding="utf8"))
    out.mkdir(parents=True, exist_ok=True)
    for abi, pattern in (("native1_640x384", "*yolo11n_v25_native1_640x384/*best*.onnx"),
                         ("vendor80_640", "*v24_dropin640/*vendor80.onnx")):
        model, = (root/"model_work/deploy").glob(pattern)
        sha = digest(model)
        if abi.startswith("native"):
            assert sha == report["model_sha256"]
        detector = Detector(model, 4, "release", abi)
        print(abi, sha, flush=True)
        for i in (7, 0, 1, 6, 5, 4):
            case = report["videos"][i]
            name = case["video"]
            video, = ((root/"viedos").glob(name) if i < 2 else (root/"model_work/data").rglob(name))
            assert digest(video) == case["sha256"]
            pts = [json.loads(s)["ms"] for s in (baseline/f"audit_{i:03}.jsonl").read_text().splitlines()]
            cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
            records = []
            stem = out/f"{abi}_{i}"
            with gzip.open(str(stem)+".f32.gz", "wb", compresslevel=1) as rawfile:
                while len(records) < len(pts):
                    ok, bgr = cap.read()
                    if not ok:
                        raise ValueError(name)
                    stamp = cap.get(cv2.CAP_PROP_POS_MSEC)
                    if not records:
                        start = stamp
                    ms = round(stamp-start)
                    if ms < pts[len(records)]:
                        continue
                    assert ms == pts[len(records)]
                    inp, resized = board_top(bgr, "release", detector.input_size)
                    if detector.input.type == "tensor(float)":
                        inp = inp.astype(np.float32)/255
                    raw, = detector.session.run(None, {detector.input.name: inp})
                    assert raw.shape == (1, *detector.output_shape) and raw.dtype == np.float32
                    rawfile.write(raw.tobytes())
                    boxes = decode(raw, bgr.shape[1::-1], resized, .25, detector.output_shape)
                    records.append(dict(ms=ms, boxes=boxes))
            cap.release()
            assert len(records) == case["frames"]
            meta = dict(video=name, sha=sha, size=bgr.shape[1::-1], resized=resized,
                        input=[1, 3, *detector.input_size[::-1]], output=raw.shape,
                        roi=case["profile"]["roi"], records=records)
            stem.with_suffix(".json").write_text(json.dumps(meta))
            print(name, len(records), sum(len(r["boxes"]) for r in records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "baseline", "out"):
        parser.add_argument(arg, type=Path)
    export(**vars(parser.parse_args()))

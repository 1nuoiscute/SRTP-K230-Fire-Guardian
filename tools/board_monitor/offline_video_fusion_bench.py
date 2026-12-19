"""CPU-only board_top video replay. Times are media milliseconds, never hardware latency."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, deque
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from fusion import Environment, Frame, Fusion, Profile, SensorReading, VISION_TTL, outside_fraction

SIDE = 640
DEFAULT_THRESHOLDS = tuple(i / 100 for i in range(15, 51, 5))
DEFAULT_PROFILE = Path(__file__).with_name("fusion.profile.example.json")
KINDS = ("no_fire", "normal", "abnormal", "unlabelled")
TARGETS = ("confirmed_outside", "warning_or_high", "high")


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def board_top(bgr):
    """BGR HWC -> RGB uint8 NCHW. Exact VI1 2x2 integer mean, generalized for files."""
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or not bgr.size:
        raise ValueError("expected nonempty uint8 BGR frame")
    h, w = bgr.shape[:2]
    scale = SIDE / max(w, h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    if (rw * 2, rh * 2) == (w, h):
        total = bgr[::2, ::2].astype(np.uint16)
        total += bgr[::2, 1::2]
        total += bgr[1::2, ::2]
        total += bgr[1::2, 1::2]
        small = (total + 2) // 4
    else:
        import cv2
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        small = cv2.resize(bgr, (rw, rh), interpolation=method)
    result = np.full((1, 3, SIDE, SIDE), 114, np.uint8)
    result[0, :, :rh, :rw] = small[:, :, ::-1].transpose(2, 0, 1)
    return result, (rw, rh)


def decode(raw, size, resized, threshold=.25):
    """Clip before IoU, 300 candidates, strictly >0.6 suppression, at most 100 boxes."""
    if raw.shape not in ((1, 84, 8400), (1, 5, 8400)) or raw.dtype != np.float32:
        raise ValueError(f"expected float32 [1,84|5,8400], got {raw.dtype} {raw.shape}")
    width, height = size
    rw, rh = resized
    score = raw[0, 7 if raw.shape[1] == 84 else 4]
    xywh = raw[0, :4]
    ok = (np.isfinite(score) & (score >= np.float32(threshold)) &
          np.all(np.isfinite(xywh), axis=0) & (xywh[2] > 0) & (xywh[3] > 0))
    x, y, w, h = xywh[:, ok]
    with np.errstate(over="ignore"):
        boxes = np.stack((
            np.clip((x - w / 2) * (width / rw), 0, width),
            np.clip((y - h / 2) * (height / rh), 0, height),
            np.clip((x + w / 2) * (width / rw), 0, width),
            np.clip((y + h / 2) * (height / rh), 0, height),
            score[ok]), axis=1)
    boxes = boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]
    order = np.argsort(-boxes[:, 4], kind="stable")[:300]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    kept = []
    while order.size and len(kept) < 100:
        i, rest = order[0], order[1:]
        kept.append(tuple(map(float, boxes[i])))
        left = np.maximum(boxes[i, :2], boxes[rest, :2])
        right = np.minimum(boxes[i, 2:4], boxes[rest, 2:4])
        overlap = np.maximum(0, right - left).prod(axis=1)
        union = area[i] + area[rest] - overlap
        iou = np.divide(overlap, union, out=np.zeros_like(union), where=union > 0)
        order = rest[iou <= np.float32(.6)]
    return tuple(kept)


class Detector:
    def __init__(self, model, threads):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("CPUExecutionProvider required")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("one input and one output required")
        self.input, self.output = inputs[0], outputs[0]
        if self.input.type not in ("tensor(float)", "tensor(uint8)") or self.output.type != "tensor(float)":
            raise ValueError("expected uint8 or float32 input with float32 output")
        shape = self.input.shape
        if len(shape) != 4 or any(isinstance(a, int) and a != b
                                  for a, b in zip(shape, (1, 3, SIDE, SIDE))):
            raise ValueError(f"unsupported input shape {shape}")
        self.layout = None

    def infer(self, frame, floor):
        tensor, resized = board_top(frame)
        if self.input.type == "tensor(float)":
            tensor = tensor.astype(np.float32) / 255
        raw, = self.session.run(None, {self.input.name: tensor})
        boxes = decode(raw, frame.shape[1::-1], resized, floor)
        layout = "vendor80" if raw.shape[1] == 84 else "native1"
        if self.layout and layout != self.layout:
            raise ValueError("output layout changed")
        self.layout = layout
        return boxes


def read_video(video, detector, floor):
    import cv2
    before = digest(video)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    frames = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not math.isfinite(fps) or not 0 < fps <= 1000:
            raise ValueError(f"unreadable video or invalid FPS: {video.name}")
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frames and size != bgr.shape[1::-1]:
                raise ValueError("frame dimensions changed")
            size = bgr.shape[1::-1]
            boxes = detector.infer(bgr, floor)
            i = len(frames)
            frames.append(Frame(i + 1, round(i * 1000 / fps), *size, len(boxes), boxes))
    finally:
        cap.release()
    if not frames or (expected > 0 and len(frames) != round(expected)):
        raise ValueError(f"{video.name}: decoded {len(frames)} of {expected} frames")
    if before != digest(video):
        raise ValueError("video changed during inference")
    return frames, dict(video=video.name, sha256=before, fps=fps, frames=len(frames),
                        width=size[0], height=size[1], end_ms=round(len(frames) * 1000 / fps))


def load_csv(path, names):
    """Blank = no new sample on this channel. 'invalid' = explicit invalid sample."""
    events = {name: [] for name in names}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != ["video", "ms", "temp_c", "mq2_mv"]:
            raise ValueError("expected video,ms,temp_c,mq2_mv")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError("incomplete or extra CSV fields")
            name, ms = row["video"], int(row["ms"])
            if name not in events or ms < 0 or (
                    events[name] and ms <= events[name][-1][0]):
                raise ValueError("unmatched or unordered sensor row")
            readings = {}
            for key, cast, low, high in (("temp_c", float, -40, 125), ("mq2_mv", int, 0, 5000)):
                field = row[key]
                if field == "":
                    continue
                value = None if field == "invalid" else cast(field)
                if value is not None and not low <= value <= high:
                    raise ValueError(f"bad {key}")
                readings[key] = value
            if not readings:
                raise ValueError("empty sensor row")
            events[name].append((ms, readings))
    if not all(events.values()):
        raise ValueError("missing sensor stream for video")
    return events


def synthetic(end_ms, mode="normal", onset=5000):
    if mode == "none":
        return []
    rows = []
    for ms in range(-30000, end_ms, 1000):
        delta = max(0, (ms - onset) / 1000)
        temp = 26 + (min(16, delta * 2) if mode == "rise" else 0)
        gas = 700 if mode == "gas" and ms >= onset else 420
        rows.append((ms, {"temp_c": temp, "mq2_mv": gas}))
    return rows


def environment_stream(rows):
    # A common offset preserves the relative sample clocks, including synthetic warm-up.
    temp = gas = SensorReading(0, 0, None)
    for ms, changes in rows:
        clock = ms + 60000
        if "temp_c" in changes:
            temp = SensorReading(temp.sequence + 1, clock, changes["temp_c"])
        if "mq2_mv" in changes:
            gas = SensorReading(gas.sequence + 1, clock, changes["mq2_mv"])
        yield ms, Environment(1, clock, temp, gas)


def labels_for(spec, end_ms):
    if spec is None:
        spec = [{"kind": "unlabelled"}]
    if not isinstance(spec, list) or not spec:
        raise ValueError("expected a nonempty event list")
    result = []
    for item in spec:
        if not isinstance(item, dict) or item.keys() - {"kind", "start_ms", "end_ms"}:
            raise ValueError("unexpected label fields")
        kind = item.get("kind")
        start, end = item.get("start_ms", 0), item.get("end_ms", end_ms)
        if (kind not in KINDS or type(start) is not int or type(end) is not int
                or not 0 <= start < end <= end_ms or result and result[-1]["end_ms"] > start):
            raise ValueError("invalid or overlapping half-open event")
        result.append(dict(start_ms=start, end_ms=end, kind=kind))
    return result


def offline_profile(size, roi, outside):
    # The live parser's .25 lower bound remains intact. Sweeps below it are offline only.
    p = Profile.read(DEFAULT_PROFILE)
    return Profile.parse({**asdict(p), "name": "离线假设机位", "calibrated": True,
                          "frame": size, "roi": roi or p.roi, "min_outside": outside})


def evaluate(frames, sensors, profile, threshold, n, m):
    """Merge new source samples and frames in event time. Never reuse a dropped frame."""
    if not 1 <= n <= m or not 0 < threshold <= 1:
        raise ValueError("invalid threshold or N-of-M")
    cutoff = min(threshold, float(np.float32(threshold)))  # include decimal CSV and float32 ties
    fusion = Fusion(replace(profile, min_score=cutoff))
    roi = tuple(x * profile.frame[i % 2] for i, x in enumerate(profile.roi))
    window = deque(maxlen=m)
    timeline = []
    streams = dict(environment_stream(sensors))
    visuals = {frame.ms: frame for frame in frames}
    if len(visuals) != len(frames) or len(streams) != len(sensors):
        raise ValueError("duplicate source timestamp")
    previous = None
    for ms in sorted(streams.keys() | visuals.keys()):
        now = ms / 1000
        if ms in streams:
            fusion.observe_environment(now, streams[ms])
        frame = visuals.get(ms)
        row = {"ms": ms}
        if frame:
            if previous is not None and ms - previous > VISION_TTL * 1000:
                window.clear()
            previous = ms
            eligible = [box for box in frame.boxes if box[4] >= cutoff]
            inside, outside = [], []
            for box in eligible:
                (outside if outside_fraction(box, roi) >= profile.min_outside else inside).append(box)
            window.append(bool(outside))
            confirmed = bool(outside) and sum(window) >= n
            accepted = tuple(eligible if confirmed else inside)
            fusion.observe_visual(now, replace(frame, boxes=accepted, total=len(accepted)))
            row.update(seq=frame.seq, inside=len(inside), outside=len(outside),
                       confirmed_outside=confirmed)
        if ms >= 0:
            judgement = fusion.judgement(now)
            row.update(state=judgement.state, overlap_s=judgement.overlap)
            timeline.append(row)
    return timeline


def summarize_event(timeline, label):
    start, end = label["start_ms"], label["end_ms"]
    ticks = [r for r in timeline if start <= r["ms"] < end]
    frames = [r for r in ticks if "seq" in r]
    if not frames:
        raise ValueError("event contains no frames")
    delays = {}
    preactive = []
    for target, condition in (
            ("confirmed_outside", lambda r: r.get("confirmed_outside")),
            ("warning_or_high", lambda r: r["state"] in ("WARNING", "HIGH")),
            ("high", lambda r: r["state"] == "HIGH")):
        # Only a new alarm after onset earns abnormal-event latency credit.
        # A pre-existing alarm still counts against subsequent negative events.
        visual_only = target == "confirmed_outside"
        previous = next((r for r in reversed(timeline)
                         if r["ms"] < start and (not visual_only or "seq" in r)), None)
        active = bool(previous and condition(previous))
        if active:
            preactive.append(target)
        delays[target] = None
        for r in ticks:
            if visual_only and "seq" not in r:
                continue
            if condition(r) and (label["kind"] != "abnormal" or not active):
                delays[target] = r["ms"] - start
                break
            active = bool(condition(r))
    flashes = []
    if label["kind"] in ("normal", "no_fire"):
        flashes = [cur for a, cur, b in zip(frames, frames[1:], frames[2:])
                   if not a["outside"] and cur["outside"] and not b["outside"]
                   and max(cur["ms"] - a["ms"], b["ms"] - cur["ms"]) <= VISION_TTL * 1000]
    return {**label, "delays_ms": delays, "active_before_start": preactive, "flashes": len(flashes),
            "suppressed": sum(not r["confirmed_outside"] for r in flashes),
            "frames": len(frames), "any_frames": sum(bool(r["outside"] or r["inside"]) for r in frames),
            "inside_frames": sum(bool(r["inside"]) for r in frames),
            "outside_frames": sum(bool(r["outside"]) for r in frames),
            "confirmed_frames": sum(r["confirmed_outside"] for r in frames),
            "states": dict(Counter(r["state"] for r in frames))}


def aggregate(events):
    flashes = sum(e["flashes"] for e in events)
    suppressed = sum(e["suppressed"] for e in events)
    result = {"flashes": flashes, "suppressed": suppressed,
              "suppression_rate": suppressed / flashes if flashes else None}
    for target in TARGETS:
        by_kind = {}
        for kind in KINDS:
            delays = [e["delays_ms"][target] for e in events if e["kind"] == kind]
            hits = [d for d in delays if d is not None]
            by_kind[kind] = dict(events=len(delays), triggered=len(hits),
                                 rate=len(hits) / len(delays) if delays else None)
            if kind == "abnormal":
                by_kind[kind].update(p50_ms=float(np.percentile(hits, 50)) if hits else None,
                                     p95_ms=float(np.percentile(hits, 95)) if hits else None)
        true_rate, false_rate = by_kind["abnormal"]["rate"], by_kind["normal"]["rate"]
        by_kind["tpr_minus_normal_fpr"] = (true_rate - false_rate
                                          if None not in (true_rate, false_rate) else None)
        result[target] = by_kind
    return result


def replay(frames, sensors, profile, labels, thresholds, n, m, stream=None):
    traces = {f"{t:.2f}": evaluate(frames, sensors, profile, t, n, m) for t in thresholds}
    if stream is not None:
        # One JSONL record per frame OR sensor-only tick; boxes are saved once at sweep floor.
        index = {frame.ms: frame for frame in frames}
        changes = dict(sensors)
        roi = tuple(x * profile.frame[i % 2] for i, x in enumerate(profile.roi))
        for ticks in zip(*traces.values(), strict=True):
            ms = ticks[0]["ms"]
            row = dict(ms=ms, sensor_update=changes.get(ms),
                       scan={key: tick for key, tick in zip(traces, ticks)})
            if ms in index:
                frame = index[ms]
                row.update(seq=frame.seq, boxes=frame.boxes, box_count=frame.total,
                           max_conf=frame.boxes[0][4] if frame.boxes else None,
                           outside_fraction=[outside_fraction(b, roi) for b in frame.boxes])
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    return {key: [summarize_event(trace, label) for label in labels]
            for key, trace in traces.items()}


def control_events(thresholds, n, m):
    """Deliberately manufactured boxes and samples, wholly separate from model/video results."""
    p = offline_profile((1280, 720), (.3, .35, .7, .85), .35)
    inner, outer = (480., 350., 600., 450., .8), (40., 100., 200., 300., .8)
    result = {f"{t:.2f}": [] for t in thresholds}
    for name, kind, mode in (("blue_flame_flash", "normal", "normal"),
                             ("spread_rise", "abnormal", "rise"),
                             ("spread_gas", "abnormal", "gas")):
        frames = []
        for i in range(81):
            spread = i == 8 if kind == "normal" else i >= 8
            box = outer if spread else inner
            frames.append(Frame(i + 1, i * 250, 1280, 720, 1, (box,)))
        labels = [dict(kind=kind, start_ms=0 if kind == "normal" else 2000, end_ms=20250)]
        for key, events in replay(frames, synthetic(20250, mode, 2000), p, labels,
                                  thresholds, n, m).items():
            result[key].append({"case": name, **events[0]})
    return {"cases": result, "metrics": {k: aggregate(v) for k, v in result.items()}}


def markdown(report):
    def fmt(value):
        return "—" if value is None else f"{value:.4f}".rstrip("0").rstrip(".")

    lines = ["# Drop-in 离线事件回放", "",
             f"模型 {report['model']}（{report['layout']}），SHA-256 为 {report['model_sha256']}。",
             f"CPU，board_top，NMS IoU > 0.6，越界确认 {report['n']}/{report['m']}，"
             f"传感器流 {report['sensor_mode']}。时间按帧号和标称帧率计算。",
             f"归一化 ROI 为 {report['videos'][0]['profile']['roi']}，"
             f"越界面积门限为 {report['videos'][0]['profile']['min_outside']}。",
             "ROI 为离线假设。开发视频不构成独立验收，软件 HIGH 不代表阀位。"
             "延迟只统计异常发生后新触发的事件，事前已激活的状态不计命中。缺少分母时显示 —。", "",
             "|视频|阈值|标签|帧数|有框|ROI 内|越界|确认越界|WARNING|HIGH|",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for video in report["videos"]:
        for t, events in video["events"].items():
            for e in events:
                lines.append(f"|{video['video']}|{t}|{e['kind']}|{e['frames']}|{e['any_frames']}|"
                             f"{e['inside_frames']}|{e['outside_frames']}|{e['confirmed_frames']}|"
                             f"{e['states'].get('WARNING', 0)}|{e['states'].get('HIGH', 0)}|")
    for title, metrics in (("开发视频", report["metrics"]),
                           ("合成控制组（人工框与传感器，不计入模型成绩）", report["controls"]["metrics"])):
        lines += ["", "## " + title, "",
                  "|阈值|触发条件|无火|正常灶火|异常|异常触发率 − 正常触发率|P50 ms|P95 ms|闪现抑制数/总数|抑制率|",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for t, values in metrics.items():
            for target in TARGETS:
                data = values[target]
                rates = "|".join(f"{data[k]['triggered']}/{data[k]['events']}" if data[k]["events"]
                                 else "—" for k in KINDS[:3])
                abnormal = data["abnormal"]
                lines.append(f"|{t}|{target}|{rates}|{fmt(data['tpr_minus_normal_fpr'])}|"
                             f"{fmt(abnormal['p50_ms'])}|{fmt(abnormal['p95_ms'])}|"
                             f"{values['suppressed']}/{values['flashes']}|{fmt(values['suppression_rate'])}|")
    lines.extend(["", "闪现只统计无火和正常事件中前后均无越界的单帧越界，由 N-of-M 判定抑制。"
                  "同帧可以同时有内外框。低于 0.25 仅作离线扫描。", ""])
    return "\n".join(lines)


def cached_frames(directory, entry, index, threshold):
    """Replay post-NMS predictions only. Never import a prior run's labels or decisions."""
    name = f"trace_{index:03}.jsonl"
    path = directory / name
    if entry["trace"] != name or path.is_symlink() or digest(path) != entry["trace_sha256"]:
        raise ValueError("trace identity mismatch")
    w, h = entry["width"], entry["height"]
    frames = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if "seq" not in row:
                continue
            i = len(frames)
            if row["seq"] != i+1 or row["ms"] != round(i * 1000 / entry["fps"]):
                raise ValueError("cached frame discontinuity")
            boxes = []
            for x1, y1, x2, y2, score in row["boxes"]:
                if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and math.isfinite(score)):
                    raise ValueError("invalid cached detection")
                if score >= min(threshold, float(np.float32(threshold))):
                    boxes.append((x1, y1, x2, y2, score))
            frames.append(Frame(i+1, row["ms"], w, h, len(boxes), tuple(boxes)))
    if not frames or len(frames) != entry["frames"] or digest(path) != entry["trace_sha256"]:
        raise ValueError("incomplete or modified trace")
    return frames, {k: entry[k] for k in ("video", "sha256", "fps", "frames", "width", "height", "end_ms")}


def run(args):
    thresholds = sorted(set(args.thresholds))
    if (not 1 <= args.n <= args.m <= 10000 or not 1 <= args.threads <= 32
            or any(not .01 <= t <= 1 or round(t, 2) != t for t in thresholds)):
        raise ValueError("check N/M, CPU threads and thresholds (two decimals)")
    source = None
    if args.from_report:
        source = json.loads(args.from_report.read_text(encoding="utf-8"))
        if (args.video or source.get("schema") != "srtp.offline.v1" or not source["videos"]
                or thresholds[0] < min(source["thresholds"])):
            raise ValueError("check cached report, sweep floor or conflicting --video")
        names = [v["video"] for v in source["videos"]]
        model_hash = source["model_sha256"]
    else:
        if not args.video or not args.model.is_file() or not all(v.is_file() for v in args.video):
            raise ValueError("expected local model and video files")
        model_hash = digest(args.model)
        names = [v.name for v in args.video]
    if len(set(names)) != len(names):
        raise ValueError("video basenames must be unique")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig")) if args.labels else {}
    if not isinstance(labels, dict) or (args.labels and set(labels) != set(names)):
        raise ValueError("label keys must match videos")
    sensors = load_csv(args.sensor_csv, names) if args.sensor_csv else None
    if args.expected_sha256 and model_hash != args.expected_sha256.lower():
        raise ValueError("unexpected model SHA-256")
    if source:
        identity = {k: source[k] for k in ("model", "provider", "input_type", "versions", "layout")}
        identity["source_report_sha256"] = digest(args.from_report)
    else:
        import cv2
        import onnxruntime as ort
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        detector = Detector(args.model, args.threads)
        identity = dict(model=args.model.name, provider="CPUExecutionProvider",
                        input_type=detector.input.type, versions=dict(
                            ort=ort.__version__, numpy=np.__version__, opencv=cv2.__version__))
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(schema="srtp.offline.v1", **identity, model_sha256=model_hash,
                  development_only=True, hardware_validated=False, roi_source="offline assumption",
                  board_preprocess="board_top RGB uint8 NCHW; float32 ONNX receives x/255",
                  label_sha256=digest(args.labels) if args.labels else None,
                  n=args.n, m=args.m, thresholds=thresholds, nms_iou=.6,
                  sensor_mode="csv" if sensors else args.synthetic,
                  sensor_sha256=digest(args.sensor_csv) if sensors else None,
                  clock="round(frame_index * 1000 / nominal_fps), ms",
                  warmup_ms=0 if sensors or args.synthetic == "none" else 30000,
                  script_sha256=digest(Path(__file__)),
                  fusion_sha256=digest(Path(__file__).with_name("fusion.py")), videos=[])
    for index, name in enumerate(names):
        if source:
            frames, info = cached_frames(args.from_report.parent, source["videos"][index],
                                         index, thresholds[0])
        else:
            frames, info = read_video(args.video[index], detector, thresholds[0])
        profile = offline_profile((info["width"], info["height"]), args.roi, args.min_outside)
        events = labels_for(labels.get(name), info["end_ms"])
        rows = sensors[name] if sensors else synthetic(info["end_ms"], args.synthetic)
        if rows and rows[-1][0] >= info["end_ms"]:
            raise ValueError("sensor stream extends past video")
        path = args.out / f"trace_{index:03}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as f:
            results = replay(frames, rows, profile, events, thresholds, args.n, args.m, f)
        report["videos"].append({**info, "profile": asdict(profile), "trace": path.name,
                                 "exact_vi1_dimensions": profile.frame == (1280, 720),
                                 "trace_sha256": digest(path), "events": results})
        print(f"{name}: {len(frames)} frames, {sum(bool(f.boxes) for f in frames)} with boxes "
              f"at {thresholds[0]:.2f}", flush=True)
    if ((args.labels and digest(args.labels) != report["label_sha256"]) or
            (args.sensor_csv and digest(args.sensor_csv) != report["sensor_sha256"]) or
            (source and digest(args.from_report) != report["source_report_sha256"])):
        raise ValueError("input metadata changed during replay")
    if not source:
        if digest(args.model) != model_hash:
            raise ValueError("model changed during inference")
        report["layout"] = detector.layout
    report["metrics"] = {key: aggregate([e for v in report["videos"] for e in v["events"][key]])
                         for key in report["videos"][0]["events"]}
    report["controls"] = control_events(thresholds, args.n, args.m)
    (args.out / "summary.md").write_text(markdown(report), encoding="utf-8")
    (args.out / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", type=Path)
    model.add_argument("--from-report", type=Path, help="reuse checked post-NMS traces in summary.json")
    p.add_argument("--expected-sha256")
    p.add_argument("--video", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--m", type=int, default=5)
    p.add_argument("--roi", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--min-outside", type=float, default=.35)
    p.add_argument("--labels", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--sensor-csv", type=Path)
    source.add_argument("--synthetic", choices=("normal", "rise", "gas", "none"), default="normal")
    run(p.parse_args())


if __name__ == "__main__":
    main()

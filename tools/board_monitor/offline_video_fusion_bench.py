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

import video_audit

from fusion import Environment, Frame, Fusion, Profile, SensorReading, VisualPolicy, VISION_TTL, outside_fraction

SIDE = 640
ABI_SPECS = {
    'vendor80_640': ((640, 640), (84, 8400)),
    'native1_640x384': ((640, 384), (5, 5040)),
}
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


def board_top(bgr, resize="opencv", input_size=(640, 640)):
    """BGR HWC -> RGB uint8 NCHW. Exact VI1 2x2 integer mean, generalized for files."""
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or not bgr.size:
        raise ValueError("expected nonempty uint8 BGR frame")
    if resize not in ("opencv", "release"):
        raise ValueError("unknown board_top resize")
    target_w, target_h = input_size
    h, w = bgr.shape[:2]
    scale = min(target_w / w, target_h / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    if (rw * 2, rh * 2) == (w, h):
        total = bgr[::2, ::2].astype(np.uint16)
        total += bgr[::2, 1::2]
        total += bgr[1::2, ::2]
        total += bgr[1::2, 1::2]
        small = (total + 2) // 4
    elif resize == "release":
        # Match eval_board_parity_20261219 on non-VI1 video sizes. Filtering is per channel.
        from PIL import Image
        method = Image.Resampling.BOX if rw < w or rh < h else Image.Resampling.BILINEAR
        small = np.asarray(Image.fromarray(bgr).resize((rw, rh), method))
    else:
        import cv2
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        small = cv2.resize(bgr, (rw, rh), interpolation=method)
    result = np.full((1, 3, target_h, target_w), 114, np.uint8)
    result[0, :, :rh, :rw] = small[:, :, ::-1].transpose(2, 0, 1)
    return result, (rw, rh)


def decode(raw, size, resized, threshold=.25, output_shape=None):
    """Clip before IoU, 300 candidates, strictly >0.6 suppression, at most 100 boxes."""
    expected = {(84,8400), (5,8400), (5,5040)} if output_shape is None else {tuple(output_shape)}
    if raw.dtype != np.float32 or raw.ndim != 3 or tuple(raw.shape[1:]) not in expected:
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
    def __init__(self, model, threads, resize="opencv", abi="vendor80_640"):
        if abi not in ABI_SPECS: raise ValueError(f'unknown ABI {abi}')
        self.resize, self.abi = resize, abi
        self.input_size, expected_output = ABI_SPECS[abi]
        self.output_shape = expected_output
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
        declared = tuple(a for a in getattr(self.output, "shape", ())[1:] if isinstance(a, int))
        if abi == "native1_640x384":
            if declared and declared != (5, 5040):
                raise ValueError(f"native1_640x384 output required, got {declared}")
        elif declared in ((84, 8400), (5, 8400)):
            self.output_shape = declared
        if self.input.type not in ("tensor(float)", "tensor(uint8)") or self.output.type != "tensor(float)":
            raise ValueError("expected uint8 or float32 input with float32 output")
        shape = self.input.shape
        expected_input_shape = (1, 3, self.input_size[1], self.input_size[0])
        if len(shape) != 4 or any(isinstance(a, int) and a != b
                                  for a, b in zip(shape, expected_input_shape)):
            raise ValueError(f"unsupported input shape {shape}")
        self.layout = None

    def infer(self, frame, floor):
        tensor, resized = board_top(frame, self.resize, self.input_size)
        if self.input.type == "tensor(float)":
            tensor = tensor.astype(np.float32) / 255
        raw, = self.session.run(None, {self.input.name: tensor})
        shape = tuple(raw.shape[1:])
        output_shape = self.output_shape
        if self.abi == "vendor80_640" and shape == (5, 8400):
            output_shape = (5, 8400)
        boxes = decode(raw, frame.shape[1::-1], resized, floor, output_shape)
        layout = "vendor80" if raw.shape[1] == 84 else "native1"
        if self.layout and layout != self.layout:
            raise ValueError("output layout changed")
        self.layout = layout
        return boxes


def crop_pixels(size, crop=None):
    """Normalized full-frame xyxy -> integer pixel edges, upper limits exclusive."""
    w, h = size
    if crop is None:
        return 0, 0, w, h
    if (len(crop) != 4 or not 0 <= crop[0] < crop[2] <= 1
            or not 0 <= crop[1] < crop[3] <= 1):
        raise ValueError("stove crop requires normalized x1 y1 x2 y2 in [0,1]")
    x1, y1, x2, y2 = (round(v * s) for v, s in zip(crop, (w, h, w, h)))
    if x1 == x2 or y1 == y2:
        raise ValueError("empty crop after pixel rounding")
    return x1, y1, x2, y2


def detect_view(detector, bgr, floor, crop=None):
    """NMS is local to the crop. All downstream boxes, areas and ROIs use original pixels."""
    a, b, c, d = crop_pixels(bgr.shape[1::-1], crop)
    boxes = detector.infer(bgr[b:d, a:c], floor)
    if not a and not b:
        return boxes
    return tuple((x1+a, y1+b, x2+a, y2+b, score) for x1, y1, x2, y2, score in boxes)


def read_video(video, detector, floor, crop=None, case=None):
    import cv2
    before = digest(video)
    if case is not None and (case.get("sha256") != before or type(case.get("frames")) is not int
                             or case["frames"] < 1):
        raise ValueError(f"{video.name}: unexpected video SHA-256 or pinned length")
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    frames = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        nominal = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not math.isfinite(fps) or not 0 < fps <= 1000:
            raise ValueError(f"unreadable video or invalid FPS: {video.name}")
        expected = case["frames"] if case else round(nominal)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frames and size != bgr.shape[1::-1]:
                raise ValueError("frame dimensions changed")
            size = bgr.shape[1::-1]
            i = len(frames)
            if case:
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC)
                if i == 0:
                    start = stamp
                if not math.isfinite(stamp) or (frames and round(stamp-start) <= frames[-1].ms):
                    raise ValueError("missing or non-monotone PTS")
                ms = round(stamp-start)
            else:
                ms = round(i * 1000 / fps)
            boxes = detect_view(detector, bgr, floor, crop)
            frames.append(Frame(i + 1, ms, *size, len(boxes), boxes))
    finally:
        cap.release()
    if not frames or (expected > 0 and len(frames) != expected):
        raise ValueError(f"{video.name}: decoded {len(frames)} of {expected} frames")
    if before != digest(video):
        raise ValueError("video changed during inference")
    end = frames[-1].ms + round(1000 / fps) if case else round(len(frames) * 1000 / fps)
    return frames, dict(video=video.name, sha256=before, fps=fps, frames=len(frames),
                        width=size[0], height=size[1], end_ms=end, nominal_frames=round(nominal),
                        clock="relative_pts" if case else "nominal_fps",
                        crop_pixels=crop_pixels(size, crop), stove_crop=crop)


def sample_frames(frames, fps):
    """Keep the first decoded frame at each target cadence while preserving media PTS."""
    if fps is None:
        return frames
    if not math.isfinite(fps) or not .1 <= fps <= 120:
        raise ValueError("sample fps must be between 0.1 and 120")
    step = 1000.0 / fps
    selected, next_ms = [], 0.0
    for frame in frames:
        if frame.ms + 1e-6 >= next_ms:
            selected.append(frame)
            next_ms += step
    return selected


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


def evaluate(frames, sensors, profile, threshold, n, m, visual_policy=None):
    """Merge new source samples and frames in event time. Never reuse a dropped frame."""
    if not 1 <= n <= m or not 0 < threshold <= 1:
        raise ValueError("invalid threshold or N-of-M")
    cutoff = min(threshold, float(np.float32(threshold)))  # include decimal CSV and float32 ties
    fusion = Fusion(replace(profile, min_score=cutoff), policy=visual_policy)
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


def replay(frames, sensors, profile, labels, thresholds, n, m, stream=None, visual_policy=None):
    traces = {f"{t:.2f}": evaluate(frames, sensors, profile, t, n, m, visual_policy) for t in thresholds}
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
             f"CPU，board_top（{report.get('resize', 'opencv')}），NMS IoU > 0.6，越界确认 {report['n']}/{report['m']}，"
             f"传感器流 {report['sensor_mode']}。时钟、原图 ROI 和裁剪范围逐片列出。",
             "ROI 与裁剪相互独立。坐标均以原图为基准，"
             f"越界面积门限为 {report['videos'][0]['profile']['min_outside']}。",
             "ROI 为离线假设。开发视频不构成独立验收，软件 HIGH 不代表阀位。"
             "延迟只统计异常发生后新触发的事件，事前已激活的状态不计命中。缺少分母时显示 —。", "",
             "|视频|时钟|标称/实解|归一化 ROI|推理裁剪像素 xyxy|",
             "|---|---|---:|---|---|"]
    for video in report["videos"]:
        lines.append(f"|{video['video']}|{video.get('clock', 'nominal_fps')}|"
                     f"{video.get('nominal_frames', '—')}/{video['frames']}|{video['profile']['roi']}|"
                     f"{video.get('crop_pixels') if video.get('stove_crop') else '全幅'}|")
    lines += ["", "|视频|阈值|标签|帧数|有框|ROI 内|越界|确认越界|WARNING|HIGH|",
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
    if "audit" in report["videos"][0]:
        lines.extend(video_audit.markdown_audit(report["videos"]))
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
            valid_ms = (type(row["ms"]) is int and
                        ((row["ms"] > frames[-1].ms if frames else row["ms"] == 0)
                         if entry.get("clock") == "relative_pts"
                         else row["ms"] == round(i * 1000 / entry["fps"])))
            if row["seq"] != i+1 or not valid_ms:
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
    if entry.get("clock") == "relative_pts" and entry["end_ms"] != frames[-1].ms + round(1000 / entry["fps"]):
        raise ValueError("cached PTS duration mismatch")
    keys = ("video", "sha256", "fps", "frames", "width", "height", "end_ms",
            "nominal_frames", "clock", "stove_crop", "crop_pixels")
    return frames, {k: entry[k] for k in keys if k in entry}


def run(args):
    thresholds = sorted(set(args.thresholds))
    if (not 1 <= args.n <= args.m <= 10000 or not 1 <= args.threads <= 32
            or any(not .01 <= t <= 1 or round(t, 2) != t for t in thresholds)):
        raise ValueError("check N/M, CPU threads and thresholds (two decimals)")
    cases_path = getattr(args, "cases", None)
    cases = json.loads(cases_path.read_text(encoding="utf-8-sig")) if cases_path else {}
    crop = getattr(args, "stove_crop", None)
    resize = getattr(args, "resize", None)
    abi = getattr(args, "abi", "vendor80_640")
    source = None
    if args.from_report:
        if crop is not None:
            raise ValueError("cached detections cannot change --stove-crop")
        source = json.loads(args.from_report.read_text(encoding="utf-8"))
        if resize and resize != source.get("resize", "opencv"):
            raise ValueError("cached detections cannot change resize")
        resize = source.get("resize", "opencv")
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
    sample_fps = getattr(args, "sample_fps", None)
    if sample_fps is not None and not .1 <= sample_fps <= 120:
        raise ValueError("sample fps must be between 0.1 and 120")
    warning_window_ms = getattr(args, "warning_window_ms", 0)
    warning_ratio = getattr(args, "warning_ratio", .75)
    warning_max_gap_ms = getattr(args, "warning_max_gap_ms", 500)
    warning_min_samples = getattr(args, "warning_min_samples", 8)
    visual_policy = VisualPolicy(warning_window_ms=warning_window_ms, warning_ratio=warning_ratio,
                                 warning_max_gap_ms=warning_max_gap_ms, warning_min_samples=warning_min_samples)
    sheets = getattr(args, "audit_sheets", False)
    pixels = getattr(args, "audit_pixels", False)
    audit_videos = getattr(args, "audit_videos", None)
    if audit_videos and (not source or [v.name for v in audit_videos] != names):
        raise ValueError("--audit-videos requires the cached source videos in report order")
    if source and (sheets or pixels) and not audit_videos:
        raise ValueError("supply --audit-videos for cached pixel/sheet review")
    ref = getattr(args, "audit_threshold", None)
    if ref is None:
        ref = .25 if .25 in thresholds else thresholds[0]
    max_area = getattr(args, "max_box_area_ratio", .12)
    if ref not in thresholds or not 0 < max_area <= 1:
        raise ValueError("invalid audit threshold or area ratio")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig")) if args.labels else {}
    if not isinstance(labels, dict) or (args.labels and set(labels) != set(names)):
        raise ValueError("label keys must match videos")
    if cases_path and (not isinstance(cases, dict) or any(not isinstance(cases.get(n), dict)
                                                          for n in names)):
        raise ValueError("missing video case")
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
        resize = resize or "opencv"
        detector = Detector(args.model, args.threads, resize, abi)
        declared_output = detector.output_shape if isinstance(detector.output_shape, tuple) else ABI_SPECS[abi][1]
        identity = dict(model=args.model.name, provider="CPUExecutionProvider", abi=abi, input_size=ABI_SPECS[abi][0], output_shape=declared_output,
                        input_type=detector.input.type, versions=dict(
                            ort=ort.__version__, numpy=np.__version__, opencv=cv2.__version__))
        if resize == "release":
            import PIL
            identity["versions"]["pillow"] = PIL.__version__
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(schema="srtp.offline.v1", **identity, model_sha256=model_hash,
                  development_only=True, hardware_validated=False, roi_source="offline assumption", resize=resize,
                  board_preprocess="board_top RGB uint8 NCHW; float32 ONNX receives x/255",
                  label_sha256=digest(args.labels) if args.labels else None,
                  n=args.n, m=args.m, thresholds=thresholds, nms_iou=.6,
                  sensor_mode="csv" if sensors else args.synthetic,
                  sensor_sha256=digest(args.sensor_csv) if sensors else None,
                  clock="see each video, milliseconds from first frame",
                  cases_sha256=digest(cases_path) if cases_path else None,
                  warmup_ms=0 if sensors or args.synthetic == "none" else 30000,
                  script_sha256=digest(Path(__file__)),
                  audit_sha256=digest(Path(video_audit.__file__)),
                  fusion_sha256=digest(Path(__file__).with_name("fusion.py")),
                  sample_fps=sample_fps, warning_policy=asdict(visual_policy), videos=[])
    for index, name in enumerate(names):
        case = cases.get(name)
        if source:
            frames, info = cached_frames(args.from_report.parent, source["videos"][index],
                                         index, thresholds[0])
        else:
            frames, info = read_video(args.video[index], detector, thresholds[0], crop, case)
        source_frames = len(frames)
        if sample_fps is not None:
            frames = sample_frames(frames, sample_fps)
            if not frames:
                raise ValueError("sample cadence produced no frames")
            info = dict(info, source_frames=source_frames, frames=len(frames), sample_fps=sample_fps,
                        end_ms=frames[-1].ms + round(1000 / sample_fps))
        else:
            info = dict(info, source_frames=source_frames)
        if case is not None and (info["sha256"] != case["sha256"] or info.get("source_frames", info["frames"]) != case["frames"]):
            raise ValueError("cached video does not match pinned identity")
        preset = case or {}
        if source:
            preset = dict(preset, roi=source["videos"][index].get("profile", {}).get("roi"))
        profile = offline_profile((info["width"], info["height"]), args.roi or preset.get("roi"), args.min_outside)
        events = labels_for(labels.get(name, [{"kind": preset.get("kind", "unlabelled")}]), info["end_ms"])
        rows = sensors[name] if sensors else synthetic(info["end_ms"], args.synthetic)
        if rows and rows[-1][0] >= info["end_ms"]:
            raise ValueError("sensor stream extends past video")
        path = args.out / f"trace_{index:03}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as f:
            results = replay(frames, rows, profile, events, thresholds, args.n, args.m, f, visual_policy)
        original = (audit_videos or args.video)[index] if (sheets or pixels) else None
        if original and digest(original) != info["sha256"]:
            raise ValueError("audit video SHA-256 mismatch")
        audit = video_audit.audit(frames, profile, thresholds, ref, max_area,
                                  args.out / f"audit_{index:03}", info, model_hash,
                                  video=original, sheets=sheets, pixels=pixels)
        if original and digest(original) != info["sha256"]:
            raise ValueError("audit video changed")
        report["videos"].append({**info, "audit": audit, "profile": asdict(profile), "trace": path.name,
                                 "exact_vi1_dimensions": profile.frame == (1280, 720) and not info.get("stove_crop"),
                                 "trace_sha256": digest(path), "events": results})
        print(f"{name}: {len(frames)} frames, {sum(bool(f.boxes) for f in frames)} with boxes "
              f"at {thresholds[0]:.2f}", flush=True)
    if ((cases_path and digest(cases_path) != report["cases_sha256"]) or
            (args.labels and digest(args.labels) != report["label_sha256"]) or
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
    p.add_argument("--audit-sheets", action="store_true", help="export ranked JPEG and JSON per video")
    p.add_argument("--audit-pixels", action="store_true", help="check 12x12 luma stability offline")
    p.add_argument("--audit-videos", nargs="+", type=Path, help="original files with --from-report")
    p.add_argument("--audit-threshold", type=float, help="one sweep value, default .25 or sweep floor")
    p.add_argument("--max-box-area-ratio", type=float, default=.12, help="flag only, does not remove")
    p.add_argument("--video", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--m", type=int, default=5)
    p.add_argument("--roi", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--abi", choices=tuple(ABI_SPECS), default="vendor80_640")
    p.add_argument("--sample-fps", type=float, help="offline cadence sampling, for example 6 for KPU timing")
    p.add_argument("--warning-window-ms", type=int, default=0, help="opt-in sliding WARNING window")
    p.add_argument("--warning-ratio", type=float, default=.75)
    p.add_argument("--warning-max-gap-ms", type=int, default=500)
    p.add_argument("--warning-min-samples", type=int, default=8)
    p.add_argument("--resize", choices=("opencv", "release"),
                   help="non-VI1 resize: legacy OpenCV (default) or release PIL BOX/BILINEAR")
    p.add_argument("--stove-crop", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                   help="normalized crop before board_top, detections mapped to original coordinates")
    p.add_argument("--cases", type=Path, help="pin video SHA, decoded length, PTS clock, ROI and kind")
    p.add_argument("--min-outside", type=float, default=.35)
    p.add_argument("--labels", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--sensor-csv", type=Path)
    source.add_argument("--synthetic", choices=("normal", "rise", "gas", "none"), default="normal")
    run(p.parse_args())


if __name__ == "__main__":
    main()

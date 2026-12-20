"""Explainable, advisory fusion for time-aligned K230 monitor observations."""

from collections import deque
from dataclasses import dataclass
import json
import math
import re


VISION_TTL = 1.6
SENSOR_TTL = 5.0
WARNING_SECONDS = 2.0
CORROBORATION_SECONDS = 3.0
MAX_BOXES = 12


@dataclass(frozen=True)
class Profile:
    name: str
    calibrated: bool
    frame: tuple[int, int]
    roi: tuple[float, float, float, float]
    min_score: float
    min_outside: float
    hot_c: float
    rise_c: float
    rise_window_s: float
    mq2_on_mv: int
    mq2_off_mv: int
    revision: str = ""
    model_sha256: str = ""

    @classmethod
    def read(cls, path, *, live=False):
        profile = cls.parse(json.loads(path.read_text(encoding="utf-8-sig")))
        if live and profile.calibrated and not (profile.revision.strip() and profile.model_sha256):
            raise ValueError("已标定机位必须记录配置版本和模型 SHA-256")
        return profile

    @classmethod
    def parse(cls, data):
        metadata = {"revision", "model_sha256"}
        if not isinstance(data, dict) or data.keys() - metadata != cls.__dataclass_fields__.keys() - metadata:
            raise ValueError("融合配置字段不匹配")
        revision, model = data.get("revision", ""), data.get("model_sha256", "")
        if not isinstance(revision, str) or len(revision) > 80 or not isinstance(model, str) or (
                model and not re.fullmatch(r"[0-9a-f]{64}", model)):
            raise ValueError("机位配置版本或模型 SHA-256 无效")
        if not isinstance(data["name"], str) or not 1 <= len(data["name"].strip()) <= 80:
            raise ValueError("需要机位配置名称")
        if type(data["calibrated"]) is not bool:
            raise ValueError("calibrated 必须为 JSON 布尔值")
        frame, roi = data["frame"], data["roi"]
        if (not isinstance(frame, (list, tuple)) or len(frame) != 2
                or any(type(v) is not int or not 1 <= v <= 4096 for v in frame)):
            raise ValueError("原图尺寸必须为两个正整数")
        if (not isinstance(roi, (list, tuple)) or len(roi) != 4
                or any(not finite(v) for v in roi)
                or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
            raise ValueError("灶头 ROI 必须为原图归一化的有效矩形")
        limits = {"min_score": (.25, 1), "min_outside": (.01, 1), "hot_c": (-39, 125),
                  "rise_c": (.1, 100), "rise_window_s": (8, 120)}
        if any(not finite(data[key]) or not low <= data[key] <= high
               for key, (low, high) in limits.items()):
            raise ValueError("置信度、面积或温度参数超出有效范围")
        gas_on, gas_off = data["mq2_on_mv"], data["mq2_off_mv"]
        if type(gas_on) is not int or type(gas_off) is not int or not 0 <= gas_off < gas_on <= 5000:
            raise ValueError("MQ-2 恢复阈值必须低于触发阈值，单位 mV")
        return cls(**{**data, "frame": tuple(frame), "roi": tuple(roi)})


def finite(value):
    return type(value) in (int, float) and -math.inf < value < math.inf


DEMO_PROFILE = Profile("模拟演示", True, (1280, 720), (.30, .35, .70, .85), .50, .35,
                       60, 6, 12, 460, 410)


@dataclass(frozen=True)
class SensorReading:
    sequence: int
    sampled_ms: int
    value: float | int | None


@dataclass(frozen=True)
class Environment:
    producer: int
    uptime_ms: int
    temp: SensorReading
    mq2: SensorReading


@dataclass(frozen=True)
class Frame:
    seq: int
    ms: int
    width: int
    height: int
    total: int
    boxes: tuple[tuple[float, float, float, float, float], ...]
    smoke_boxes: tuple[tuple[float, float, float, float, float], ...] = ()


def parse_frame(line):
    """One bounded line per sampled inference. An empty box tuple is a valid frame."""
    if not line.startswith("SRTP_VIS1 "):
        return None
    fields = line.split()
    if not 6 <= len(fields) <= 6 + MAX_BOXES * 5:
        raise ValueError("视觉帧字段数异常")
    if any(not re.fullmatch(r"[0-9]{1,16}", field) for field in fields[1:6]):
        raise ValueError("视觉帧头无效")
    seq, ms, width, height, total = map(int, fields[1:6])
    count = min(total, MAX_BOXES)
    if not (seq and 0 < width <= 4096 and 0 < height <= 4096 and 0 <= total <= 100
            and len(fields) == 6 + count * 5):
        raise ValueError("视觉帧形状与检测框数量不一致")
    boxes = []
    for start in range(6, len(fields), 5):
        box = tuple(float(value) for value in fields[start:start+5])
        x1, y1, x2, y2, score = box
        if not (all(map(math.isfinite, box)) and 0 <= x1 < x2 <= width
                and 0 <= y1 < y2 <= height and .25 <= score <= 1):
            raise ValueError("视觉框超界或置信度无效")
        boxes.append(box)
    return Frame(seq, ms, width, height, total, tuple(boxes))


def outside_fraction(box, roi):
    x1, y1, x2, y2, _ = box
    rx1, ry1, rx2, ry2 = roi
    intersection = max(0, min(x2, rx2)-max(x1, rx1)) * max(0, min(y2, ry2)-max(y1, ry1))
    return 1 - intersection / ((x2-x1)*(y2-y1))


@dataclass(frozen=True)
class VisualPolicy:
    """Optional shadow policy. Only explicit experiments remove detections."""
    n: int = 1
    m: int = 1
    # The existing RT emitter samples frames+1 at 2 Hz, so healthy source IDs may skip.
    require_adjacent_seq: bool = False
    stove_long_ms: int = 0
    max_box_area_ratio: float = .12
    reflection: str = "off"  # off, flag, area, static or combined
    static_ms: int = 800
    static_samples: int = 5
    center_jitter: float = .003
    size_jitter: float = .008
    require_pixels: bool = False
    pixel_jitter: float = 3.0  # mean absolute change on a luma grid, 0..255
    smoke_rise: bool = False
    smoke_score: float = .50
    warning_window_ms: int = 0
    warning_ratio: float = .75
    warning_max_gap_ms: int = 500
    warning_min_samples: int = 8

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.n, self.m, self.stove_long_ms,
                                             self.static_ms, self.static_samples, self.warning_window_ms,
                                             self.warning_max_gap_ms, self.warning_min_samples))
                or not 1 <= self.n <= self.m <= 10000 or self.stove_long_ms < 0
                or self.static_ms < 1 or self.static_samples < 2
                or self.reflection not in ("off", "flag", "area", "static", "combined")
                or type(self.require_pixels) is not bool or type(self.smoke_rise) is not bool
                or type(self.require_adjacent_seq) is not bool
                or not all(finite(v) and 0 <= v <= 1 for v in
                           (self.center_jitter, self.size_jitter, self.max_box_area_ratio, self.smoke_score))
                or self.warning_window_ms not in (0,) and self.warning_window_ms < 1000
                or not 0 < self.warning_ratio <= 1
                or self.warning_max_gap_ms < 1 or self.warning_min_samples < 2
                or self.max_box_area_ratio == 0 or self.smoke_score < .25
                or not finite(self.pixel_jitter) or not 0 <= self.pixel_jitter <= 255):
            raise ValueError("invalid visual policy")


def normalized(box, size):
    x1, y1, x2, y2, _ = box
    w, h = size
    return x1/w, y1/h, x2/w, y2/h


def area_ratio(rect):
    return (rect[2]-rect[0]) * (rect[3]-rect[1])


def box_iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return inter / (area_ratio(a) + area_ratio(b) - inter)


def jitter(a, b):
    """L2 changes of (cx,cy) and (width,height) in normalized full-frame axes."""
    l, t, r, d = (x-y for x, y in zip(a, b))
    return math.hypot(l+r, t+d)/2, math.hypot(r-l, d-t)


def pixel_delta(a, b):
    if not a or not b or len(a) != len(b):
        return None
    return sum(abs(x-y) for x, y in zip(a, b)) / len(a)


@dataclass(frozen=True)
class Track:
    identity: int
    rect: tuple
    patch: bytes | None
    anchor: tuple
    initial: bytes | None
    since: int
    samples: int
    center: float | None = None
    size: float | None = None
    pixels: float | None = None
    still: bool = False


class BoxMotion:
    """Greedy maximum-IoU one-to-one association of adjacent frames, bounded by box count."""
    def __init__(self, policy):
        self.policy = policy
        self.previous = None
        self.tracks = []
        self.counter = 0

    def update(self, frame, patches=None):
        p, prev = self.policy, self.previous
        if (prev is None or frame.seq != prev.seq + 1 or not 0 < frame.ms-prev.ms <= VISION_TTL*1000
                or (prev.width, prev.height) != (frame.width, frame.height)):
            self.tracks = []
        if patches is not None and (len(patches) != len(frame.boxes)
                                    or any(not isinstance(a, bytes) or not a for a in patches)):
            raise ValueError("one nonempty luma grid per box required")
        rects = [normalized(b, (frame.width, frame.height)) for b in frame.boxes]
        pairs = [(-score, i, j) for i, rect in enumerate(rects)
                 for j, track in enumerate(self.tracks) if (score := box_iou(rect, track.rect)) >= .5]
        matched, used = {}, set()
        for _, i, j in sorted(pairs):
            if i not in matched and j not in used:
                matched[i] = self.tracks[j]
                used.add(j)
        current = []
        for i, rect in enumerate(rects):
            patch = patches[i] if patches is not None else None
            old = matched.get(i)
            center = size = delta = None
            steady = False
            if old:
                center, size = jitter(rect, old.rect)
                ac, az = jitter(rect, old.anchor)
                delta = pixel_delta(patch, old.patch)
                initial = pixel_delta(patch, old.initial)
                steady = (center <= p.center_jitter and size <= p.size_jitter
                          and ac <= 2*p.center_jitter and az <= 2*p.size_jitter
                          and (not p.require_pixels or (delta is not None and initial is not None
                               and delta <= p.pixel_jitter and initial <= 2*p.pixel_jitter)))
            else:
                self.counter += 1
            start = old.since if steady else frame.ms
            count = old.samples + 1 if steady else 1
            current.append(Track(old.identity if old else self.counter, rect, patch,
                                 old.anchor if steady else rect, old.initial if steady else patch,
                                 start, count, center, size, delta,
                                 count >= p.static_samples and frame.ms-start >= p.static_ms))
        self.previous, self.tracks = frame, current
        return current


def suppressed(track, policy):
    return ((policy.reflection in ("area", "combined") and area_ratio(track.rect) > policy.max_box_area_ratio)
            or (policy.reflection in ("static", "combined") and track.still))


@dataclass(frozen=True)
class VisualEvidence:
    inside: int
    outside: int
    confirmed: bool
    stove_ms: int
    smoke: bool
    large: int
    still: int
    filtered: int


class VisualGate:
    def __init__(self, policy):
        self.policy = policy
        self.motion = BoxMotion(policy)
        self.window = deque(maxlen=policy.m)
        self.smoke = deque(maxlen=policy.m)
        self.warning_history = deque()
        self.start = None
        self.latest = None

    def observe(self, now, frame, profile, patches):
        p = self.policy
        roi = tuple(x * profile.frame[i % 2] for i, x in enumerate(profile.roi))
        tracks = self.motion.update(frame, patches)
        inside = outside = large = still = filtered = 0
        for box, track in zip(frame.boxes, tracks):
            if box[4] < profile.min_score:
                continue
            large += area_ratio(track.rect) > p.max_box_area_ratio
            still += track.still
            if suppressed(track, p):
                filtered += 1
            elif outside_fraction(box, roi) >= profile.min_outside:
                outside += 1
            else:
                inside += 1
        self.window.append(bool(outside))
        confirmed = bool(outside) and sum(self.window) >= p.n
        smoke = p.smoke_rise and any(b[4] >= p.smoke_score for b in frame.smoke_boxes)
        self.smoke.append(smoke)
        # No empty, truncated, suppressed or mixed frame may certify continuous normal use.
        stove_ms = 0
        if inside and not (outside or filtered) and frame.total == len(frame.boxes):
            if self.start is None:
                self.start = now, frame.ms
            stove_ms = min(round((now-self.start[0])*1000), frame.ms-self.start[1])
        else:
            self.start = None
        self.latest = VisualEvidence(inside, outside, confirmed, stove_ms,
                                     smoke and sum(self.smoke) >= p.n, large, still, filtered)
        if p.warning_window_ms:
            if self.warning_history and frame.ms - self.warning_history[-1][0] > p.warning_max_gap_ms:
                self.warning_history.clear()
            self.warning_history.append((frame.ms, confirmed))
            while self.warning_history and frame.ms - self.warning_history[0][0] > p.warning_window_ms:
                self.warning_history.popleft()
        return self.latest

    def warning_active(self, now_ms):
        p = self.policy
        if not p.warning_window_ms or not self.warning_history:
            return False
        if now_ms - self.warning_history[-1][0] > min(VISION_TTL*1000, p.warning_max_gap_ms):
            return False
        if len(self.warning_history) < p.warning_min_samples:
            return False
        return sum(hit for _, hit in self.warning_history) / len(self.warning_history) >= p.warning_ratio


@dataclass
class Signal:
    at: float = -math.inf
    value: bool | None = None
    since: float | None = None
    reason: str = "尚未收到数据"

    def update(self, now, value, ttl, reason):
        if not value:
            self.since = None
        elif self.since is None or now - self.at > ttl:
            self.since = now
        self.at, self.value, self.reason = now, value, reason

    def current(self, now, ttl):
        return self.value if now - self.at <= ttl else None

    def detail(self, now, ttl):
        return "采样已过期" if self.at != -math.inf and now - self.at > ttl else self.reason

    def duration(self, now, ttl):
        return self.at - self.since if self.current(now, ttl) is True else 0.0


@dataclass(frozen=True)
class Judgement:
    state: str
    coverage: tuple[str, str, str]
    evidence: tuple[str, ...]
    details: tuple[str, str, str]
    durations: tuple[float, float, float]
    overlap: float = 0.0


class Fusion:
    def __init__(self, profile=None, *, policy=None):
        self.profile = profile
        self.policy = policy
        self.reset()

    def reset(self):
        self.reset_visual()
        self.reset_environment()

    def reset_visual(self, reason="尚未收到视觉帧"):
        self.gate = VisualGate(self.policy) if self.policy else None
        self.visual = Signal(reason=reason)
        self.frame = None

    def reset_environment(self, reason="尚未收到独立样本"):
        self.heat, self.gas = Signal(reason=reason), Signal(reason=reason)
        self.producer = None
        self.seen = {}
        self.temperatures = deque(maxlen=512)

    def observe_visual(self, now, frame, *, patches=None):
        if frame is None:
            self.reset_visual("视觉遥测格式无效")
            return
        old = self.frame
        if old is not None:
            if frame.seq == old.seq and frame.ms == old.ms:
                return
            if (frame.seq <= old.seq or frame.ms <= old.ms
                    or frame.ms - old.ms > VISION_TTL * 1000
                    or self.gate and (now-self.visual.at > VISION_TTL
                                      or self.policy.require_adjacent_seq and frame.seq != old.seq+1)):
                self.reset_visual()
        self.frame = frame
        p = self.profile
        truncated = frame.total > len(frame.boxes)
        if p is None or not p.calibrated:
            if truncated:
                quality = f"检测框传输截断（收到 {len(frame.boxes)} / {frame.total}）"
            elif frame.total:
                quality = f"收到 {frame.total} 个检测框"
            else:
                quality = "有效空帧"
            self.visual.update(now, None, VISION_TTL, f"{quality} · 机位未标定")
            return
        if (frame.width, frame.height) != p.frame:
            self.reset_visual("原图尺寸与机位配置不匹配")
            self.visual.update(now, None, VISION_TTL, "原图尺寸与机位配置不匹配")
            return
        roi = tuple(x * (frame.width if i % 2 == 0 else frame.height)
                    for i, x in enumerate(p.roi))
        eligible = [box for box in frame.boxes if box[4] >= p.min_score]
        outside = any(outside_fraction(box, roi) >= p.min_outside for box in eligible)
        evidence = self.gate.observe(now, frame, p, patches) if self.gate else None
        if evidence:
            outside = evidence.confirmed
        if outside:
            value, reason = True, "检测框越界（传输截断）" if truncated else "检测框越界"
        elif truncated:
            value, reason = None, "检测框传输截断"
        elif evidence and (evidence.filtered or evidence.outside):
            value, reason = None, "候选框被实验规则过滤" if evidence.filtered else "越界待多帧确认"
        elif not frame.total:
            value, reason = False, "有效空帧"
        elif not eligible:
            value, reason = None, "检测框置信度不足"
        else:
            value, reason = False, "有效框未达到越界门限"
        self.visual.update(now, value, VISION_TTL, reason)

    def observe_environment(self, now, environment):
        if environment is None:
            self.reset_environment("缺少独立样本身份")
            return
        if self.producer is not None and environment.producer < self.producer:
            return
        if environment.producer != self.producer:
            self.reset_environment("采样进程已更换")
            self.producer = environment.producer
        p = self.profile
        for key, reading, signal in (("heat", environment.temp, self.heat),
                                     ("gas", environment.mq2, self.gas)):
            previous = self.seen.get(key)
            if previous and reading.sequence <= previous.sequence:
                continue
            self.seen[key] = reading
            age = (environment.uptime_ms - reading.sampled_ms) / 1000
            sampled_at = now - age
            gap = previous and (reading.sampled_ms - previous.sampled_ms) / 1000
            # Persistence requires source-time continuity as well as host freshness.
            if previous and not 0 < gap <= SENSOR_TTL:
                signal.since = None
                if key == "heat":
                    self.temperatures.clear()
            if age > SENSOR_TTL or (previous and (gap <= 0 or sampled_at <= signal.at)):
                signal.update(now, None, SENSOR_TTL, "样本过期或时间倒退")
                if key == "heat":
                    self.temperatures.clear()
                continue
            value = reading.value
            low, high = (-40, 125) if key == "heat" else (0, 5000)
            if value is None or not low <= value <= high:
                if key == "heat":
                    self.temperatures.clear()
                signal.update(sampled_at, None, SENSOR_TTL, "样本无效")
                continue
            if p is None or not p.calibrated:
                measurement = f"{value:.2f} ℃" if key == "heat" else f"{value} mV"
                signal.update(sampled_at, None, SENSOR_TTL, f"{measurement} · 未标定")
                continue
            if key == "gas":
                voltage = value
                already_high = signal.current(sampled_at, SENSOR_TTL) is True
                high = voltage > p.mq2_off_mv if already_high else voltage >= p.mq2_on_mv
                signal.update(sampled_at, high, SENSOR_TTL, "超过电压门限或处于回差区" if high else "低于门限")
                continue
            temp = value
            if sampled_at - signal.at > SENSOR_TTL:
                self.temperatures.clear()
            self.temperatures.append((sampled_at, temp))
            cutoff = sampled_at - p.rise_window_s
            while len(self.temperatures) >= 2 and self.temperatures[1][0] <= cutoff:
                self.temperatures.popleft()
            base_at, base = self.temperatures[0]
            rise_ready = cutoff - SENSOR_TTL <= base_at <= cutoff
            if temp >= p.hot_c:
                value, reason = True, "达到绝对温度门限"
            elif rise_ready:
                value = temp - base >= p.rise_c
                reason = "达到温升门限" if value else "温度及温升均低于门限"
            else:
                value, reason = None, "温升历史尚不足"
            signal.update(sampled_at, value, SENSOR_TTL, reason)

    def judgement(self, now):
        names = ("视觉越界", "温度异常", "MQ-2 偏高")
        signals = (self.visual, self.heat, self.gas)
        ttls = (VISION_TTL, SENSOR_TTL, SENSOR_TTL)
        values = tuple(signal.current(now, ttl) for signal, ttl in zip(signals, ttls))
        coverage = tuple("缺失或未就绪" if val is None else ("异常" if val else "未见异常")
                         for val in values)
        details = tuple(signal.detail(now, ttl) for signal, ttl in zip(signals, ttls))
        durations = tuple(round(signal.duration(now, ttl), 3) for signal, ttl in zip(signals, ttls))
        evidence = tuple(name for name, val in zip(names, values) if val is True)
        if self.profile is None or not self.profile.calibrated:
            return Judgement("UNKNOWN", coverage, ("未加载对应机位的融合配置",), details, durations)
        overlap, partner = 0.0, None
        if values[0] is True:
            for index in (1, 2):
                if values[index] is True:
                    a, b = signals[0], signals[index]
                    shared = min(a.at, b.at) - max(a.since, b.since)
                    if shared > overlap:
                        overlap, partner = shared, index
        if partner is not None and overlap >= CORROBORATION_SECONDS:
            return Judgement("HIGH", coverage, (names[0], names[partner]), details, durations, round(overlap, 3))
        window_warning = bool(self.gate and values[0] is True and self.gate.warning_active(round(now * 1000)))
        state = ("WARNING" if window_warning or any(signal.duration(now, ttl) >= WARNING_SECONDS
                                  for signal, ttl in zip(signals, ttls)) else
                 "WATCH" if evidence else "UNKNOWN" if None in values else "NORMAL")
        return Judgement(state, coverage, evidence, details, durations, round(overlap, 3))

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

    @classmethod
    def read(cls, path):
        return cls.parse(json.loads(path.read_text(encoding="utf-8-sig")))

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or data.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("融合配置字段不匹配")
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
class Frame:
    seq: int
    ms: int
    width: int
    height: int
    total: int
    boxes: tuple[tuple[float, float, float, float, float], ...]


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


@dataclass
class Signal:
    at: float = -math.inf
    value: bool | None = None
    since: float | None = None

    def update(self, now, value, ttl):
        if not value:
            self.since = None
        elif self.since is None or now - self.at > ttl:
            self.since = now
        self.at, self.value = now, value

    def current(self, now, ttl):
        return self.value if now - self.at <= ttl else None


@dataclass(frozen=True)
class Judgement:
    state: str
    coverage: tuple[str, str, str]
    evidence: tuple[str, ...]


class Fusion:
    def __init__(self, profile=None):
        self.profile = profile
        self.reset()

    def reset(self):
        self.reset_visual()
        self.reset_environment()

    def reset_visual(self):
        self.visual = Signal()
        self.frame = None

    def reset_environment(self):
        self.heat, self.gas = Signal(), Signal()
        self.environment_at = -math.inf
        self.environment_seq = None
        self.temperatures = deque(maxlen=512)

    def observe_visual(self, now, frame):
        if frame is None:
            self.reset_visual()
            return
        old = self.frame
        if old is not None:
            if frame.seq == old.seq and frame.ms == old.ms:
                return
            if (frame.seq <= old.seq or frame.ms <= old.ms
                    or frame.ms - old.ms > VISION_TTL * 1000):
                self.reset_visual()
        self.frame = frame
        p = self.profile
        if p is None or not p.calibrated or (frame.width, frame.height) != p.frame:
            self.visual.update(now, None, VISION_TTL)
            return
        roi = tuple(x * (frame.width if i % 2 == 0 else frame.height)
                    for i, x in enumerate(p.roi))
        outside = any(box[4] >= p.min_score and outside_fraction(box, roi) >= p.min_outside
                      for box in frame.boxes)
        # A truncated frame can identify positive evidence, but cannot establish clear.
        self.visual.update(now, outside if outside or frame.total == len(frame.boxes) else None,
                           VISION_TTL)

    def observe_environment(self, now, status):
        if status is None:
            self.reset_environment()
            return
        if self.environment_seq is not None and status.sequence < self.environment_seq:
            self.reset_environment()
        if status.sequence == self.environment_seq:
            return
        if now - self.environment_at > SENSOR_TTL:
            self.temperatures.clear()
        self.environment_seq, self.environment_at = status.sequence, now
        p = self.profile
        if p is None or not p.calibrated:
            return
        voltage = status.mq2 if status.mq2 is not None and 0 <= status.mq2 <= 5000 else None
        gas = None
        if voltage is not None:
            already_high = self.gas.current(now, SENSOR_TTL) is True
            gas = voltage > p.mq2_off_mv if already_high else voltage >= p.mq2_on_mv
        self.gas.update(now, gas, SENSOR_TTL)
        temp = status.temperature
        if temp is None or not -40 <= temp <= 125:
            self.temperatures.clear()
            self.heat.update(now, None, SENSOR_TTL)
            return
        self.temperatures.append((now, temp))
        cutoff = now - p.rise_window_s
        while len(self.temperatures) >= 2 and self.temperatures[1][0] <= cutoff:
            self.temperatures.popleft()
        base_at, base = self.temperatures[0]
        rise_ready = cutoff - SENSOR_TTL <= base_at <= cutoff
        heat = temp >= p.hot_c or (rise_ready and temp - base >= p.rise_c)
        self.heat.update(now, heat if heat or rise_ready else None, SENSOR_TTL)

    def judgement(self, now):
        names = ("视觉越界", "温度异常", "MQ-2 偏高")
        signals = (self.visual, self.heat, self.gas)
        values = tuple(signal.current(now, ttl) for signal, ttl in
                       zip(signals, (VISION_TTL, SENSOR_TTL, SENSOR_TTL)))
        coverage = tuple("缺失或未就绪" if val is None else ("异常" if val else "未见异常")
                         for val in values)
        evidence = tuple(name for name, val in zip(names, values) if val is True)
        if self.profile is None or not self.profile.calibrated:
            return Judgement("UNKNOWN", coverage, ("未加载对应机位的融合配置",))
        if values[0] is True:
            for index in (1, 2):
                if values[index] is True:
                    a, b = signals[0], signals[index]
                    if min(a.at, b.at) - max(a.since, b.since) >= CORROBORATION_SECONDS:
                        return Judgement("HIGH", coverage, (names[0], names[index]))
        if any(value is True and signal.at - signal.since >= WARNING_SECONDS
               for signal, value in zip(signals, values)):
            return Judgement("WARNING", coverage, evidence)
        if evidence:
            return Judgement("WATCH", coverage, evidence)
        return Judgement("UNKNOWN" if None in values else "NORMAL", coverage, ())

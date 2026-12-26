"""Read-only VIS2 sessions and the default fire_guard.awk visual window."""
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from fusion import Frame, MAX_BOXES, outside_fraction


def vis2(frame, prefix):
    """Use the same millionth-pixel wire rounding as the C producer."""
    boxes = []
    for b in sorted(frame.boxes, key=lambda b: -b[4]):
        x1, y1, x2, y2, score = (math.floor(v*1e6/d+.5) for v, d in zip(
            b, (frame.width, frame.height, frame.width, frame.height, 1)))
        if x2 > x1 and y2 > y1 and score >= 250000:
            boxes.append((x1, y1, x2, y2, score))
    header = ("SRTP_VIS2", 1, frame.seq, frame.ms, frame.width, frame.height, len(boxes),
              boxes[0][4] if boxes else 0, prefix)
    return " ".join(map(str, (*header, *(x for box in boxes[:MAX_BOXES] for x in box))))


@dataclass(frozen=True)
class Packet:
    session: int
    seq: int
    ms: int
    width: int
    height: int
    total: int
    model: str
    boxes: tuple


def packet(line):
    fields = line.split()
    if (len(line) > 2048 or len(fields) < 9 or fields[0] != "SRTP_VIS2"
            or not re.fullmatch("[0-9a-f]{16}", fields[8])):
        raise ValueError("VIS2 头无效")
    numbers = fields[1:8]+fields[9:]
    if any(not re.fullmatch("[0-9]{1,20}", s) or int(s) >= 2**64 for s in numbers):
        raise ValueError("VIS2 数值无效")
    session, seq, ms, w, h, total, peak, *values = map(int, numbers)
    if (not session or not seq or not 1 <= w <= 4096 or not 1 <= h <= 4096 or total > 100
            or len(values) != 5*min(12, total) or peak != (values[4] if values else 0)):
        raise ValueError("VIS2 长度或元数据异常")
    boxes = []
    last = 1000000
    for j in range(0, len(values), 5):
        x, y, r, b, score = values[j:j+5]
        if not (x < r <= 1e6 and y < b <= 1e6 and 250000 <= score <= last):
            raise ValueError("VIS2 框或排序异常")
        boxes.append(tuple(v/1e6 for v in values[j:j+5]))
        last = score
    return Packet(session, seq, ms, w, h, total, fields[8], tuple(boxes))


def event(line):
    e = json.loads(line)
    if (not isinstance(e, dict) or type(e.get("ms")) is not int or e["ms"] < 0
            or e.get("valve") not in ("open", "closed")
            or e.get("level") not in ("NORMAL", "WATCH", "WARNING", "HIGH")
            or any(not isinstance(e.get(k), str) for k in ("fault", "vision", "reason"))
            or any(type(e.get(k)) not in (int, float) or not math.isfinite(e[k])
                   for k in ("gas_mv", "flame_mv", "temp_c", "rise_c"))):
        raise ValueError("守护事件无效")
    return e


def config(roi):
    if len(roi) != 4 or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in roi):
        raise ValueError("ROI 必须在原图内")
    values = [f"{v or 0:.6f}" for v in roi]
    if values[0] >= values[2] or values[1] >= values[3]:
        raise ValueError("ROI 面积过小或方向错误")
    return "VIS_ENABLE=1\nVIS_ROI="+",".join(values)+"\n"


def preview(frames, roi):
    """Default thresholds. Retain visual hold until 2 s clear. No sensor overrides."""
    config(roi)
    last = None
    hold = False
    result = []
    for frame in frames:
        identity = (frame.session, frame.model, frame.width, frame.height)
        if last is None or identity != previous or frame.ms-last.ms > 500:
            recent, window = deque(maxlen=5), deque()
            clear = None
        elif frame.seq <= last.seq or frame.ms <= last.ms:
            result.append(result[-1])
            continue
        previous, last = identity, frame
        outside = any(outside_fraction(box, roi) >= .35 for box in frame.boxes)
        if outside or frame.total > 12:
            clear = None
        elif clear is None:
            clear = frame.ms
        elif frame.ms-clear >= 2000:
            hold = False
        recent.append(outside)
        confirmed = outside and sum(recent) >= 3
        window.append((frame.ms, confirmed))
        while window[0][0] < frame.ms-2000:
            window.popleft()
        hits = sum(v for _, v in window)
        warning = confirmed and len(window) >= 8 and hits >= .75*len(window)
        hold |= warning
        result.append((hits, len(window), "WARNING" if warning else "WATCH" if confirmed
                       else "visual-hold" if hold else "NORMAL"))
    return result


def read_session(path):
    """Field capture uses paired Linux uptime samples. Replay files use PTS."""
    path = Path(path)
    if path.is_dir():
        path = path/"vision.v2"
    base = path.parent
    roi = None
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf8"))
        roi = data.get("roi")
        if "vis2" in data:
            lines = data["vis2"]
        else:
            lines = [vis2(Frame(i, r["ms"], *data["size"], len(r["boxes"]), r["boxes"]),
                          data["sha"][:16]) for i, r in enumerate(data["records"], 1)]
        base = path.with_suffix("")
    else:
        lines = path.read_text(encoding="ascii").splitlines()
        meta = base.with_suffix(".json")
        if meta.is_file():
            roi = json.loads(meta.read_text(encoding="utf8")).get("roi")
    if (base/"roi.txt").is_file():
        raw = (base/"roi.txt").read_text().strip()
        roi = tuple(map(float, raw.removeprefix("VIS_ROI=").split(",")))
    if roi is not None:
        config(roi)
    frames = [packet(line) for line in lines]
    if not frames:
        raise ValueError("没有 VIS2 帧")
    log = base/"fire_guard.log"
    events = [event(s) for s in log.read_text().splitlines()] if log.exists() else []
    stamps = [e["ms"] for e in events]
    clock = base/"clock"
    times = ([round(float(s)*1000) for s in clock.read_text().splitlines()] if clock.exists()
             else [f.ms for f in frames])
    if len(times) != len(frames) or times != sorted(times) or stamps != sorted(stamps):
        raise ValueError("时间轴不匹配，请按会话拆分")
    states = [events[i] if (i := bisect_right(stamps, t)-1) >= 0 else None for t in times]
    changes = []
    for i, e in enumerate(events):
        if not i or events[i-1]["valve"] != e["valve"]:
            changes.append(f"{e['ms']} {e['valve']}")
    label = " → ".join(changes)
    if clock.exists():
        label = "桩采样 · "+label
    return frames, states, times, roi, label


def live_state(raw):
    latest = None
    for line in reversed(raw.get("guard_log", "").splitlines()):
        try:
            latest = event(line)
            break
        except ValueError:
            continue
    parts = raw.get("guard", "").split()
    progress = ""
    if len(parts) == 11:
        valve, gas, flame, temp, reason, level, fault, vision, hits, count, rise = parts
        latest = event(json.dumps(dict(ms=0, level=level, valve=valve, reason=reason,
                       fault="" if fault == "-" else fault, vision="" if vision == "-" else vision,
                       gas_mv=float(gas), flame_mv=float(flame), temp_c=float(temp), rise_c=float(rise))))
        progress = f"板端窗口 {int(hits)}/{int(count)}"
    if raw.get("guard_log", "").startswith("M9_STUB"):
        progress = "桩模拟 · "+progress
    return latest, progress

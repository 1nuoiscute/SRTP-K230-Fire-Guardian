"""Bounded file contracts for the opt-in Linux shadow guard. No device I/O."""
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

# Ship the same fusion.py beside these scripts, or run in the source tree.
if not Path(__file__).with_name("fusion.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "board_monitor"))
from fusion import Environment, Frame, MAX_BOXES, Profile, SensorReading


def read_record(path, limit=2048):
    """One complete regular-file record. Reject pipes, oversized or torn writes."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return None
            data = f.read(limit + 1)
        if len(data) > limit or data.count(b"\n") != 1 or not data.endswith(b"\n") or b"\0" in data:
            return None
        return data.decode("ascii").rstrip("\r\n")
    except (OSError, UnicodeError):
        return None


def publish(path, value):
    """Single writer. Atomic visibility on a local filesystem, no power-loss guarantee."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="ascii",
                                     newline="\n", delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            f.write("\n")
            f.close()
            os.replace(temp, path)
        finally:
            f.close()
            temp.unlink(missing_ok=True)


def uint(token, maximum=(1 << 64) - 1):
    if not re.fullmatch(r"[0-9]{1,20}", token) or int(token) > maximum:
        raise ValueError("invalid unsigned integer")
    return int(token)


@dataclass(frozen=True)
class Vision:
    session: int
    model: str
    frame: Frame


def _boxes(tokens, w, h, count, peak):
    if count > 100 or len(tokens) != min(count, MAX_BOXES) * 5:
        raise ValueError("invalid detection count")
    boxes = []
    previous = 1000000
    for i in range(0, len(tokens), 5):
        x1, y1, x2, y2, score = map(uint, tokens[i:i+5])
        if not (x1 < x2 <= 1000000 and y1 < y2 <= 1000000 and 250000 <= score <= previous):
            raise ValueError("invalid normalized box or score order")
        previous = score
        boxes.append((x1*w/1e6, y1*h/1e6, x2*w/1e6, y2*h/1e6, score/1e6))
    if peak != (uint(tokens[4]) if boxes else 0):
        raise ValueError("inconsistent max_conf")
    return tuple(boxes)


def parse_vision(line):
    """VIS2 stays strict. VIS3 appends smoke_count smoke_peak and up to 12 smoke boxes."""
    fields = line.split()
    if len(fields) < 9 or fields[0] not in ("SRTP_VIS2", "SRTP_VIS3"):
        raise ValueError("invalid visual header")
    session, seq, ms, w, h, total, peak = map(uint, fields[1:8])
    prefix = fields[8]
    if (not session or not seq or not 1 <= w <= 4096 or not 1 <= h <= 4096
            or not re.fullmatch(r"[a-f0-9]{16}", prefix)):
        raise ValueError("invalid visual metadata")
    end = 9 + min(total, MAX_BOXES) * 5
    smoke = ()
    if fields[0] == "SRTP_VIS3":
        if len(fields) < end + 2:
            raise ValueError("missing smoke header")
        count, high = map(uint, fields[end:end+2])
        smoke = _boxes(fields[end+2:], w, h, count, high)
    elif len(fields) != end:
        raise ValueError("invalid VIS2 length")
    boxes = _boxes(fields[9:end], w, h, total, peak)
    return Vision(session, prefix, Frame(seq, ms, w, h, total, boxes, smoke))


def parse_sensors(line, now_ms):
    """sensor_mvp v1. An invalid channel must not suppress a valid independent trip."""
    fields = line.split()
    if len(fields) != 10 or fields[0] != "v1" or not (producer := uint(fields[1])):
        raise ValueError("invalid sensor header")

    def channel(i, cast, low, high):
        try:
            seq, ms = map(uint, fields[i:i+2])
            if not seq or not 0 < ms <= now_ms:
                raise ValueError("invalid sample stamp")
        except ValueError:
            return SensorReading(0, 0, None)
        try:
            value = cast(fields[i+3])
            if fields[i+2] != "1" or not low <= value <= high:
                value = None
        except ValueError:
            value = None
        return SensorReading(seq, ms, value)

    return Environment(producer, now_ms, channel(2, float, -40, 125), channel(6, int, 0, 5000))


@dataclass(frozen=True)
class Bridge:
    seq: int
    flame_mv: int | None
    bad_temp: bool
    bad_gas: bool


def parse_bridge(line):
    fields = line.split()
    if (len(fields) != 10 or fields[0] != "v2" or not (seq := uint(fields[1]))
            or any(fields[i] not in ("0", "1") for i in (2, 5, 7))
            or not all(math.isfinite(float(fields[i])) for i in (3, 4, 6))):
        raise ValueError("invalid status v2")
    gas, flame = map(int, fields[8:10])
    return Bridge(seq, flame if 0 <= flame <= 5000 else None,
                  fields[2] == "0" or not -40 <= float(fields[3]) <= 125,
                  not 0 <= gas <= 5000)


@dataclass(frozen=True)
class Limits:
    alarm: int
    clear: int
    flame_on: int
    flame_off: int
    hot: int
    cool: int
    rise: int
    window: int
    rise_clear: int

    @classmethod
    def read(cls, path):
        # Strict assignment grammar; never execute a shell config.
        values = {}
        for raw in path.read_text(encoding="utf-8").splitlines():
            row = raw.partition("#")[0].strip()
            if not row:
                continue
            key, sep, token = row.partition("=")
            if key in values or not sep or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
                raise ValueError("invalid or duplicate guard assignment")
            if key.startswith(("VIS_", "MQTT_")) or key in ("BRIDGE_FREEZE_MS", "EVENT_QUEUE"):
                if not re.fullmatch(r"\$\{" + key + r":-[-a-zA-Z0-9_.,/]*\}", token):
                    raise ValueError("invalid daemon option")
                values[key] = token
                continue
            values[key] = token if key == "POLICY_NO_DATA" else uint(token, 5000)
        if values.get("POLICY_NO_DATA") != "close":
            raise ValueError("shadow guard requires fail-closed policy")
        try:
            limits = cls(*(values[k] for k in (
                "MQ2_ALARM_MV", "MQ2_CLEAR_MV", "FLAME_ALARM_MV", "FLAME_CLEAR_MV",
                "TEMP_ALARM_C", "TEMP_CLEAR_C", "TEMP_RISE_C", "TEMP_RISE_WINDOW_S",
                "TEMP_RISE_CLEAR_C")))
            valid = (values["MQ2_BASE_MV"] <= limits.clear < limits.alarm
                     and limits.flame_off < limits.flame_on and limits.cool < limits.hot <= 125
                     and 8 <= limits.window <= 120 and limits.rise_clear < limits.rise <= 100)
        except KeyError as e:
            raise ValueError(f"missing guard limit {e}") from e
        if not valid:
            raise ValueError("inconsistent guard limits")
        return limits

    def apply(self, profile: Profile):
        return replace(profile, mq2_on_mv=self.alarm, mq2_off_mv=self.clear,
                       hot_c=self.hot, rise_c=self.rise, rise_window_s=self.window)

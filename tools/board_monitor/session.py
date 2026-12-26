"""In-memory timeline and portable JSON Lines recordings."""

from bisect import bisect_left, bisect_right
from dataclasses import asdict
from datetime import datetime
import json
import math
import re
from pathlib import Path
import tempfile
import time

from board_data import SECTIONS, board_info, parse_environment
from fusion import Fusion, Profile, parse_frame


KINDS = {"sample", "adb_error", "adb_state", "rt_line", "rt_state", "mark", "control", "hardware", "voltage", "board_log", "fusion_tick"}
ADB_KINDS = {"sample", "adb_error"}
HEADER = "srtp-board-monitor/v1"


class Timeline:
    def __init__(self, source, profile=None):
        self.source = source
        self.start = time.monotonic()
        self.events = []
        self.indices = {kind: [] for kind in KINDS}
        self.times = []
        self.boot_id = ""
        self.boot_changes = []
        self.fusion = Fusion(profile)
        self.judgements = []
        self.model_sha256 = None
        self.device_states = {key: [] for key in ("vision", "panel", "page")}

    def append(self, kind, data):
        self._add({
            "t": round(time.monotonic() - self.start, 3),
            "at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "kind": kind,
            "data": data,
        })

    def _add(self, event):
        position = len(self.events)
        self.indices[event["kind"]].append(position)
        kind, data = event["kind"], event["data"]
        reset = kind == "rt_state"
        if kind == "sample":
            reported_boot = board_info(data["raw"])[0]
            if reported_boot:
                if self.boot_id and reported_boot != self.boot_id:
                    self.boot_changes.append(position)
                    reset = True
                self.boot_id = reported_boot
        if reset:
            for updates in self.device_states.values():
                updates.append((position, None))
        elif kind == "rt_line":
            for key, value in display_updates(event["data"]["text"]).items():
                updates = self.device_states[key]
                if not updates or updates[-1][1] != value:
                    updates.append((position, value))
        self.times.append(event["t"])
        self.events.append(event)
        self._fuse(position, event)

    def _fuse(self, position, event):
        kind, data, at = event["kind"], event["data"], event["t"]
        if self.boot_boundary(position) == position:
            self.fusion.reset()
        if kind == "sample":
            raw = data["raw"]
            model = raw.get("fusion_model")
            if model != self.model_sha256:
                self.fusion.reset_visual("推理模型身份变更")
                self.model_sha256 = model
            try:
                environment = parse_environment(raw.get("fusion_env", ""))
            except ValueError:
                self.fusion.reset_environment("融合采样记录格式无效")
            else:
                self.fusion.observe_environment(at, environment)
        elif kind == "adb_error":
            self.fusion.reset_environment("ADB 采集失败")
            if self.model_sha256:
                self.fusion.reset_visual("推理模型身份待重新核对")
            self.model_sha256 = None
        elif kind == "rt_state":
            self.fusion.reset_visual("串口会话发生变化")
        elif kind == "rt_line":
            text = data["text"]
            if text.startswith(("SINGLE_OWNER_BEGIN ", "SINGLE_READY ", "SINGLE_END ", "SINGLE_CAPTURE_ERROR ")):
                self.fusion.reset_visual("视觉启动、退出或采集失败")
                if text.startswith("SINGLE_OWNER_BEGIN "):
                    self.model_sha256 = None
            elif text.startswith("SRTP_VIS1 "):
                profile = self.fusion.profile
                if profile and profile.model_sha256 and profile.model_sha256 != self.model_sha256:
                    self.fusion.reset_visual("推理模型身份未核对或与机位配置不匹配")
                else:
                    try:
                        frame = parse_frame(text)
                    except ValueError:
                        frame = None
                    self.fusion.observe_visual(at, frame)
        result = self.fusion.judgement(at)
        if not self.judgements or self.judgements[-1][1] != result:
            self.judgements.append((position, result))

    def use_profile(self, profile):
        self.fusion = Fusion(profile)
        self.judgements.clear()
        self.model_sha256 = None
        for position, event in enumerate(self.events):
            self._fuse(position, event)

    def fusion_at(self, index):
        right = bisect_right(self.judgements, index, key=lambda change: change[0])
        return self.judgements[right - 1][1] if right else Fusion(self.fusion.profile).judgement(0)

    def boot_boundary(self, index):
        right = bisect_right(self.boot_changes, index)
        return self.boot_changes[right - 1] if right else -1

    def device_state(self, key, index):
        updates = self.device_states[key]
        right = bisect_right(updates, index, key=lambda update: update[0])
        return updates[right - 1][1] if right else None

    def recent(self, kind, index, limit):
        indices = self.indices[kind]
        end = bisect_right(indices, index)
        return indices[max(0, end - limit):end]

    def last(self, kinds, index):
        return max((i for kind in kinds for i in self.recent(kind, index, 1)), default=-1)

    def window(self, kinds, index, seconds):
        if index < 0:
            return []
        first = bisect_left(self.times, self.times[index] - seconds)
        return sorted(i for kind in kinds
                      for i in self.indices[kind][bisect_left(self.indices[kind], first):
                                                   bisect_right(self.indices[kind], index)])

    def save(self, path):
        path = Path(path)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                             dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                header = {"format": HEADER, "source": self.source}
                if self.fusion.profile is not None:
                    header["fusion_profile"] = asdict(self.fusion.profile)
                stream.write(json.dumps(header, ensure_ascii=False) + "\n")
                for record in self.events:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def open(cls, path):
        with Path(path).open(encoding="utf-8-sig") as stream:
            header = json.loads(stream.readline(16384))
            if (not isinstance(header, dict) or header.get("format") != HEADER
                    or not isinstance(header.get("source"), str)):
                raise ValueError("未知的上位机会话格式")
            profile_data = header.get("fusion_profile")
            profile = Profile.parse(profile_data) if profile_data is not None else None
            session = cls(header["source"], profile)
            previous = 0
            for number, line in enumerate(iter(lambda: stream.readline(65537), ""), 2):
                try:
                    if len(line) > 65536:
                        raise ValueError("事件行超过长度限制")
                    event = json.loads(line)
                    previous = validate_event(event, previous)
                    session._add(event)
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"第 {number} 行会话事件无效") from exc
            return session


def validate_event(event, previous):
    t, kind, data = event["t"], event["kind"], event["data"]
    if type(t) not in (float, int) or not math.isfinite(t) or t < previous:
        raise ValueError("事件时间无效")
    datetime.fromisoformat(event["at"])
    if kind not in KINDS or not isinstance(data, dict):
        raise ValueError("事件类型无效")
    if kind == "sample":
        raw = data["raw"]
        if (not isinstance(raw, dict) or (raw.keys() | {"vision_v2", "resources", "fusion_env", "fusion_model"}) != (SECTIONS.keys() | {"fusion_model"})
                or not all(isinstance(value, str) for value in raw.values())
                or data["state"] not in ("waiting", "stale", "fresh", "invalid")
                or not isinstance(data["message"], str)):
            raise ValueError("采样记录无效")
    elif not isinstance(data["text"], str):
        raise ValueError("日志文本无效")
    if kind == "voltage":
        volts = data["volts"]
        if (not isinstance(data["rail"], str) or type(volts) not in (float, int)
                or not math.isfinite(volts) or abs(volts) > 25):
            raise ValueError("电压记录无效")
    return t



def display_updates(text):
    if "DEMO_CONTROLLER_ON " in text:
        return {"vision": "starting", "panel": None, "page": None}
    if "DEMO_CONTROLLER_OFF " in text:
        stopped = re.search(r"\bstatus=0\b", text) is not None
        return {"vision": "stopped" if stopped else "fault", "panel": None, "page": None}
    if "DEMO_CHILD_UNEXPECTED_EXIT" in text:
        return {"vision": "fault", "panel": None, "page": None}
    if re.search(r"\bSINGLE_END status=[1-9]", text):
        return {"vision": "fault", "panel": None, "page": None}
    if "SINGLE_END " in text:
        return {"vision": "stopping", "panel": None, "page": None}
    if "SINGLE_READY " in text:
        return {"vision": "starting", "panel": "shown", "page": "camera"}
    if match := re.search(r"\bSINGLE_KEY1 (shown|hidden)\b", text):
        return {"panel": match[1]}
    if match := re.search(r"\bSINGLE_KEY2 (camera|data)\b", text):
        return {"page": match[1]}
    if "SINGLE_PROGRESS " in text:
        match = re.search(r"\bmode=(camera|data)\b", text)
        return {"vision": "running", "page": match[1]} if match else {"vision": "running"}
    return {}

"""Capture or replay a bounded fusion trial. Live capture never sends board controls."""

import argparse
from bisect import bisect_left
from dataclasses import asdict
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from queue import Empty, Queue
import re
import threading
import time

from board_data import (DEFAULT_SERIAL, Freshness, MonitorError, adb_snapshot, board_info, demo_snapshot,
                        find_adb, parse_environment, read_fusion_model, parse_status)
from fusion import DEMO_PROFILE, SENSOR_TTL, VISION_TTL, Profile, parse_frame
from rt_serial import SerialReader
from session import Timeline


PROGRESS = re.compile(r"^(SINGLE_PROGRESS|PREVIEW_PROGRESS) frames=(\d+) elapsed=(\d+(?:\.\d+)?)")
PROGRESS_TTL = {"SINGLE_PROGRESS": 5.0, "PREVIEW_PROGRESS": 12.0}
VISION_STOP = ("SINGLE_END ", "SINGLE_EXCEPTION ", "PREVIEW_END ", "DEMO_CONTROLLER_END ",
               "DEMO_CHILD_UNEXPECTED_EXIT ", "OpenSBI ", "U-Boot SPL ")
RANK = {"UNKNOWN": -1, "NORMAL": 0, "WATCH": 1, "WARNING": 2, "HIGH": 3}
INSIDE = "500 400 570 510 .88"
OUTSIDE = "970 110 1040 220 .89"
BOOT = "11111111-1111-1111-1111-111111111111"
NEW_BOOT = "22222222-2222-2222-2222-222222222222"


def add(timeline, start, receipt, kind, data):
    # Preserve the queue order when two producers report in the same millisecond.
    at = max(timeline.times[-1] if timeline.times else 0, round(receipt - start, 3))
    timeline._add({"t": at, "at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                   "kind": kind, "data": data})


def read_manifest(path, last_time):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("需要非空的完整事件清单")
    ids = set()
    previous_end = 0
    for row in rows:
        event_id, split = row["id"], row["split"]
        start, end, target = row["start_s"], row["end_s"], row["target"]
        if (not isinstance(event_id, str) or not event_id or event_id in ids
                or split not in ("development", "validation") or target not in RANK
                or type(start) not in (int, float) or type(end) not in (int, float)
                or not previous_end <= start < end <= last_time):
            raise ValueError("事件必须有唯一 ID、正时长、已标注目标及互不重叠的完整时间区间")
        ids.add(event_id)
        previous_end = end
    return rows


def replay_metrics(timeline, events):
    rows = []
    for event in events:
        first = bisect_left(timeline.times, event["start_s"])
        last = bisect_left(timeline.times, event["end_s"])
        states = [(timeline.times[i], timeline.fusion_at(i).state) for i in range(first, last)]
        peak = max((state for _, state in states), key=RANK.get, default="UNKNOWN")
        target = event["target"]
        trigger = next((t for t, state in states if RANK[state] >= max(2, RANK[target])), None)
        rows.append({**event, "states": list(dict.fromkeys(state for _, state in states)),
                     "peak": peak, "false_alarm": target in ("NORMAL", "WATCH") and trigger is not None,
                     "miss": RANK[target] >= 2 and trigger is None,
                     "delay_s": round(trigger - event["start_s"], 3) if trigger is not None else None,
                     "pass": RANK[peak] == RANK[target] and target in {state for _, state in states}})
    return rows


def fixture():
    """Deterministically generate complete events, including invalidity and session boundaries."""
    timeline = Timeline("模拟数据", DEMO_PROFILE)
    cases = [
        ("正常灶火", "NORMAL", "development"),
        ("短时越界", "WATCH", "development"),
        ("持续越界", "WARNING", "development"),
        ("仅温度异常", "WARNING", "development"),
        ("越界与温度重叠", "HIGH", "validation"),
        ("越界与MQ-2重叠", "HIGH", "validation"),
        ("断流后恢复", "WATCH", "validation"),
        ("重复采样", "WATCH", "validation"),
        ("重启清除持续证据", "WATCH", "validation"),
    ]
    manifest = []
    initial = {**demo_snapshot(), "guard": "", "processes": "",
               "sensor_log": "", "guard_log": "", "launcher_log": ""}
    timestamp = datetime.fromisoformat("2026-11-27T00:00:00+08:00")

    def record(t, kind, data):
        timeline._add({"t": t, "at": (timestamp + timedelta(seconds=t)).isoformat(),
                       "kind": kind, "data": data})

    for index, (name, target, split) in enumerate(cases):
        start = index * 24
        manifest.append({"id": f"sim-{index+1:02d}", "scenario": name, "split": split,
                         "start_s": start+13, "end_s": start+21, "target": target})
        record(start, "adb_error", {"text": "模拟事件边界"})
        record(start, "rt_state", {"text": "模拟视觉重新连接"})
        for step in range(42):
            dt = step / 2
            t = start + dt
            if dt == 13:
                record(t, "mark", {"text": f"模拟案例 {index+1:02d} · {name}"})
            restarted = index == 8 and dt >= 15
            # Keep the clock progress real while the identity and timestamp stay frozen.
            repeated = index == 7 and dt >= 13
            second = int(dt)
            seq = (13 if repeated else second) + 1
            age_ms = (100 + (13 if repeated else second)) * 1000
            hot = 65 if index in (3, 4, 7, 8) and dt >= 13 else 25
            mq = 550 if index == 5 and dt >= 13 else 390
            if index == 8 and not 13 <= dt <= 15.5:
                hot = 25
            if step % 2 == 0:
                board = {**initial, "board": NEW_BOOT if restarted else BOOT,
                         "status": f"v2 {second+1} 1 {hot} 50 1 1000 0 {mq} -1",
                         "fusion_env": f"v1 {2 if restarted else 1} {seq} {age_ms} 1 {hot} "
                                       f"{seq} {age_ms} 1 {mq}\n{100+dt:.2f} 0.00"}
                record(t, "sample", {"raw": board, "state": "fresh", "message": "模拟样本"})
            outside = ((index == 1 and 13 <= dt < 14)
                       or (index in (2, 4, 5) and dt >= 13)
                       or (index in (6, 8) and 13 <= dt <= 15.5))
            if index == 6 and 14 <= dt < 18:
                continue
            # The restart event has no uninterrupted two-second window on either boot.
            if index == 8 and dt == 15:
                record(t, "rt_state", {"text": "模拟重启后的串口"})
            record(t, "rt_line", {"text": f"SRTP_VIS1 {step+1} {step*500} 1280 720 1 "
                                           f"{OUTSIDE if outside else INSIDE}"})
        record(start+21, "mark", {"text": f"模拟案例 {index+1:02d} 结束"})
    return timeline, manifest


def valid_environment_reading(env, key):
    reading = getattr(env, key)
    bounds = (-40, 125) if key == "temp" else (0, 5000)
    return (reading.value is not None and bounds[0] <= reading.value <= bounds[1]
            and env.uptime_ms - reading.sampled_ms <= SENSOR_TTL * 1000)


class SourceContinuity:
    """Check the same producer and source-clock identities in capture and replay."""

    def __init__(self, profile=None):
        self.frame_size = profile.frame if profile and profile.calibrated else None
        self.frame = None
        self.environment = None
        self.valid = {}

    def observe_frame(self, frame):
        if self.frame_size and (frame.width, frame.height) != self.frame_size:
            raise ValueError("视觉原图尺寸与机位配置不匹配")
        previous = self.frame
        if previous == frame:
            return False
        if previous and (frame.seq <= previous.seq or frame.ms <= previous.ms):
            raise ValueError("视觉帧序号或源时间倒退")
        if previous and frame.ms - previous.ms > VISION_TTL * 1000:
            raise ValueError("视觉源时间持续断档")
        self.frame = frame
        return True

    def observe_environment(self, environment):
        previous = self.environment
        if previous and environment.producer != previous.producer:
            raise ValueError("环境采样进程在试跑期间更换")
        fresh = {}
        for key, label in (("temp", "温度"), ("mq2", "MQ-2")):
            reading = getattr(environment, key)
            old = getattr(previous, key, None)
            if old and reading != old and (reading.sequence <= old.sequence or reading.sampled_ms <= old.sampled_ms):
                raise ValueError(f"{label} 样本序号或源时间倒退")
            if valid_environment_reading(environment, key) and reading != self.valid.get(key):
                last_good = self.valid.get(key)
                if last_good and reading.sampled_ms - last_good.sampled_ms > SENSOR_TTL * 1000:
                    raise ValueError(f"{label} 有效样本源时间持续断档")
                fresh[key] = reading
        self.environment = environment
        self.valid.update(fresh)
        return fresh


def telemetry(timeline, required_seconds, baseline=None, *, baseline_only=False):
    boots, releases, models, samples = set(), set(), set(), {"temp": set(), "mq2": set()}
    stamps = {"temp": [], "mq2": []}
    profile = timeline.fusion.profile
    continuity = SourceContinuity(profile)
    invalid = {"temp": 0, "mq2": 0}
    rt_progress = {}
    frames = []
    empty_frames = 0
    errors = []
    for event in timeline.events:
        kind, data = event["kind"], event["data"]
        if kind == "adb_error" or kind == "mark" and data["text"].startswith("试跑中止："):
            errors.append(data["text"])
        if kind == "sample":
            raw = data["raw"]
            boot, release = board_info(raw)
            if boot:
                boots.add(boot)
            if release:
                releases.add(release)
            if raw.get("fusion_model"):
                models.add(raw["fusion_model"])
            try:
                env = parse_environment(raw.get("fusion_env", ""))
                if env and not baseline_only:
                    continuity.observe_environment(env)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if env:
                for key in samples:
                    reading = getattr(env, key)
                    if not valid_environment_reading(env, key):
                        invalid[key] += 1
                        continue
                    identity = env.producer, reading.sequence
                    if identity not in samples[key]:
                        stamps[key].append(event["t"])
                    samples[key].add(identity)
        elif kind == "rt_state" and not data["text"].endswith(("正在接收", "正在打开")):
            errors.append(data["text"])
        elif kind == "rt_line":
            text = data["text"]
            if (match := PROGRESS.match(text)):
                rt_progress.setdefault(match[1], []).append(
                    (int(match[2]), float(match[3]), event["t"]))
            if text.startswith(VISION_STOP):
                errors.append(f"视觉退出或整板重新启动：{text}")
            if text.startswith("SRTP_VIS1 "):
                try:
                    frame = parse_frame(text)
                    fresh = (not frames or frame.seq != frames[-1][1]) if baseline_only else continuity.observe_frame(frame)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue
                if fresh:
                    frames.append((event["t"], frame.seq))
                    empty_frames += frame.total == 0
    duration = timeline.times[-1] if timeline.times else 0.0

    def max_gap(items):
        return round(max((b-a for a, b in zip([0.0, *items], [*items, duration])), default=duration), 3)

    rates = {}
    for key, values in rt_progress.items():
        ahead = all(b[0] > a[0] and b[1] > a[1] for a, b in zip(values, values[1:]))
        if len(values) >= 2 and ahead:
            rates[key] = (values[-1][0] - values[0][0]) / (values[-1][1] - values[0][1])
    progress_gaps = {key: max_gap([at for _, _, at in rt_progress.get(key, ())])
                     for key in PROGRESS_TTL}
    errors.extend(f"{key} 进度持续中断" for key, gap in progress_gaps.items()
                  if gap > PROGRESS_TTL[key])
    gaps = {key: max_gap(value) for key, value in stamps.items()}
    frame_gap = max_gap([t for t, _ in frames])
    if baseline is not None:
        for key in ("SINGLE_PROGRESS", "PREVIEW_PROGRESS"):
            threshold = baseline.get(key)
            if not threshold or rates.get(key, 0) < .9 * threshold:
                errors.append(f"{key} 低于原版基线的 90% 或无有效对照")
    if (duration < required_seconds - 0.1 or len(boots) != 1 or len(releases) != 1 or len(models) != 1
            or not {"SINGLE_PROGRESS", "PREVIEW_PROGRESS"}.issubset(rates)):
        errors.append("时长、开机身份或速率门槛未满足")
    if not baseline_only and (
            not all(samples.values()) or frame_gap > VISION_TTL
            or any(gap > SENSOR_TTL for gap in gaps.values())):
        errors.append("独立环境样本或视觉帧连续性未达标")
    return {"duration_s": duration, "boots": sorted(boots), "releases": sorted(releases),
            "model_sha256": sorted(models), "frames": len(frames), "empty_frames": empty_frames,
            "frame_max_gap_s": frame_gap,
            "independent_samples": {key: len(value) for key, value in samples.items()},
            "invalid_samples": invalid, "sample_max_gap_s": gaps, "rates": rates,
            "progress_max_gap_s": progress_gaps,
            "baseline_only": baseline_only, "compared_to_baseline": baseline is not None,
            "errors": list(dict.fromkeys(errors)),
            "telemetry_pass": not errors,
            "calibrated_profile": bool(profile and profile.calibrated),
            "profile": asdict(profile) if profile else None,
            "highest_state": max((state.state for _, state in timeline.judgements),
                                 key=RANK.get, default="UNKNOWN")}


def capture(args):
    """Read only; stop and preserve the trace if the running device changes identity."""
    profile = Profile.read(args.profile, live=True) if args.profile else None
    if args.seconds == 300 and (profile is None or not profile.calibrated):
        raise ValueError("5 分钟融合试判需要已标定机位配置")
    precheck = adb_snapshot(args.adb, args.serial)
    boot, release = board_info(precheck)
    if not boot or not release:
        raise MonitorError("没有同时读取到启动号与演示版本")
    if args.short and (args.short["boots"] != [boot] or args.short["releases"] != [release]):
        raise MonitorError("短测与 5 分钟试判的板端身份不同")
    model = read_fusion_model(args.adb, args.serial, boot)
    if not model:
        raise MonitorError("无法核实板上 KModel")
    if args.short and args.short["model_sha256"] != [model]:
        raise MonitorError("短测与 5 分钟试判的模型身份不同")
    if args.baseline_record and (args.baseline_record["boots"] != [boot]
            or args.baseline_record["model_sha256"] != [model]):
        raise MonitorError("原版基线与候选的开机号或模型身份不同")
    if profile and profile.calibrated and profile.model_sha256 != model:
        raise MonitorError("KModel 与已标定机位配置不一致")
    timeline = Timeline(args.serial, profile)
    inbox = Queue()
    stop = threading.Event()

    def serial_event(kind, text):
        inbox.put((time.monotonic(), kind, {"text": text}))

    def poll():
        fresh = Freshness()
        while not stop.is_set():
            try:
                raw = adb_snapshot(args.adb, args.serial)
            except MonitorError as exc:
                inbox.put((time.monotonic(), "adb_error", {"text": str(exc)}))
                return
            raw["fusion_model"] = model if board_info(raw) == (boot, release) else ""
            now = time.monotonic()
            try:
                status = parse_status(raw["status"])
            except ValueError:
                state = "invalid"
            else:
                state = fresh.observe(boot, status.sequence, now)
            inbox.put((now, "sample", {"raw": raw, "state": state, "message": "试跑只读采样"}))
            stop.wait(1)

    reader = SerialReader(args.port, serial_event)
    start = time.monotonic()
    worker = threading.Thread(target=poll, daemon=True)
    try:
        worker.start()
        deadline = start + args.seconds
        continuity = SourceContinuity(profile)
        last_frame = None
        last_sources = {}
        progress = {}
        last_progress = {}
        while (left := deadline - time.monotonic()) > 0:
            try:
                receipt, kind, data = inbox.get(timeout=min(left, .25))
            except Empty:
                pass
            else:
                add(timeline, start, receipt, kind, data)
                if (kind == "adb_error"
                        or kind == "sample" and board_info(data["raw"]) != (boot, release)
                        or kind == "rt_state" and not data["text"].endswith(("正在接收", "正在打开"))):
                    add(timeline, start, time.monotonic(), "mark", {"text": "试跑中止：连接或设备身份变化"})
                    break
                if kind == "rt_line":
                    if data["text"].startswith(VISION_STOP):
                        add(timeline, start, receipt, "mark", {"text": "试跑中止：视觉退出或整板重新启动"})
                        break
                    if match := PROGRESS.match(data["text"]):
                        key, count, seconds = match[1], int(match[2]), float(match[3])
                        previous = last_progress.get(key)
                        if previous and (count <= previous[0] or seconds <= previous[1]):
                            add(timeline, start, receipt, "mark", {"text": f"试跑中止：{key} 计数或源时间倒退"})
                            break
                        last_progress[key] = count, seconds, receipt
                        initial_count, initial_seconds = progress.setdefault(key, (count, seconds))
                        elapsed = seconds - initial_seconds
                        if (args.baseline_record and elapsed >= 10
                                and (count - initial_count) / elapsed < .9 * args.baseline_record["rates"][key]):
                            add(timeline, start, receipt, "mark", {"text": f"试跑中止：{key} 速率低于原版 90%"})
                            break
                if not args.baseline_only and kind == "rt_line" and data["text"].startswith("SRTP_VIS1 "):
                    try:
                        frame = parse_frame(data["text"])
                        if continuity.observe_frame(frame):
                            last_frame = receipt
                    except ValueError as exc:
                        add(timeline, start, receipt, "mark", {"text": f"试跑中止：{exc}"})
                        break
                if not args.baseline_only and kind == "sample":
                    try:
                        env = parse_environment(data["raw"].get("fusion_env", ""))
                        if env:
                            for key in continuity.observe_environment(env):
                                last_sources[key] = receipt
                    except ValueError as exc:
                        add(timeline, start, receipt, "mark", {"text": f"试跑中止：{exc}"})
                        break
            now = time.monotonic()
            if any(now - last_progress.get(key, (0, 0, start))[2] > limit
                   for key, limit in PROGRESS_TTL.items()):
                add(timeline, start, now, "mark", {"text": "试跑中止：预览或推理进度持续中断"})
                break
            if not args.baseline_only and (
                    now - (last_frame if last_frame is not None else start) > (VISION_TTL if last_frame is not None else 5)
                    or any(now - last_sources.get(key, start) > SENSOR_TTL
                           for key in ("temp", "mq2"))):
                add(timeline, start, now, "mark", {"text": "试跑中止：独立采样或视觉帧持续断档"})
                break
        add(timeline, start, time.monotonic(), "mark", {"text": "试跑采集结束"})
    finally:
        stop.set()
        reader.close()
        worker.join(timeout=5)
    return timeline


def write_result(output, timeline, report):
    output.mkdir(parents=True, exist_ok=False)
    path = output / "session.jsonl"
    timeline.save(path)
    reopened = Timeline.open(path)
    if reopened.judgements != timeline.judgements:
        raise RuntimeError("会话重新打开后的状态转移不一致")
    (output / "acceptance.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    simulated = modes.add_parser("fixture")
    simulated.add_argument("--out", type=Path, required=True)
    replay = modes.add_parser("replay", help="Score annotated whole events from a saved recording")
    replay.add_argument("--session", type=Path, required=True)
    replay.add_argument("--events", type=Path, required=True)
    replay.add_argument("--out", type=Path, required=True)
    live = modes.add_parser("capture")
    live.add_argument("--seconds", type=int, choices=(60, 300), required=True)
    live.add_argument("--out", type=Path, required=True)
    live.add_argument("--adb", default=find_adb())
    live.add_argument("--serial", default=DEFAULT_SERIAL)
    live.add_argument("--port", default="COM6")
    live.add_argument("--profile", type=Path)
    live.add_argument("--baseline", type=Path, help="acceptance.json from the passing original baseline")
    live.add_argument("--baseline-only", action="store_true", help="Measure the original visual program")
    live.add_argument("--short-acceptance", type=Path, help="Passing 60-second candidate acceptance.json")
    args = parser.parse_args()
    if args.mode in ("fixture", "replay"):
        try:
            if args.mode == "fixture":
                timeline, events = fixture()
            else:
                timeline = Timeline.open(args.session)
                events = read_manifest(args.events, timeline.times[-1] if timeline.times else 0)
        except (KeyError, TypeError, OSError, ValueError) as exc:
            parser.exit(2, f"{exc}\n")
        rows = replay_metrics(timeline, events)
        profile = timeline.fusion.profile
        report = {"source": "synthetic" if args.mode == "fixture" else "provided_recording",
                  "profile": asdict(profile) if profile else None, "events": rows,
                  "false_alarms": sum(row["false_alarm"] for row in rows),
                  "misses": sum(row["miss"] for row in rows),
                  "pass": all(row["pass"] for row in rows), "hardware_accepted": False}
        write_result(args.out, timeline, report)
        (args.out / "events.json").write_text(
            json.dumps(events, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0 if report["pass"] else 1
    if args.out.exists():
        parser.error("输出目录已存在")
    if args.baseline_only and (args.baseline or args.seconds != 60):
        parser.error("原版基线固定采集 60 秒")
    if not args.baseline_only and args.baseline is None:
        parser.error("候选短测需要提供通过的原版速率基线")
    if args.seconds == 300 and args.short_acceptance is None:
        parser.error("5 分钟试判需要通过的 60 秒短测记录")
    try:
        baseline = None
        args.baseline_record = None
        if args.baseline:
            report = json.loads(args.baseline.read_text(encoding="utf-8"))
            args.baseline_record = report
            baseline = report["rates"]
            if not report["telemetry_pass"] or not report["baseline_only"] or not all(
                    type(baseline.get(key)) in (float, int)
                    and math.isfinite(baseline[key]) and baseline[key] > 0
                    for key in ("SINGLE_PROGRESS", "PREVIEW_PROGRESS")):
                raise ValueError("原版基线未通过或缺少有效速率")
        short = None
        if args.short_acceptance:
            short = json.loads(args.short_acceptance.read_text(encoding="utf-8"))
            if (not short["telemetry_pass"] or short["baseline_only"]
                    or not short["compared_to_baseline"] or not 59.9 <= short["duration_s"] < 65):
                raise ValueError("60 秒候选短测未通过")
        args.short = short
        timeline = capture(args)
    except (KeyError, TypeError, MonitorError, OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    report = telemetry(timeline, args.seconds, baseline, baseline_only=args.baseline_only)
    write_result(args.out, timeline, report)
    return 0 if report["telemetry_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

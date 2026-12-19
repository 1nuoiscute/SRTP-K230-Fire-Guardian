"""Opt-in Linux file consumer. No bus, GPIO, console, automatic open or default broker."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from fusion_guard import Guard, VisualPolicy
from fusion_io import Limits, Profile, publish, read_record
from mqtt_alerts import Alerts


def load_profile(path, limits):
    """No usable camera configuration: retain the independent physical channels."""
    if path is not None:
        try:
            return Profile.read(path, live=True)
        except (OSError, ValueError, RecursionError):
            pass
    return Profile("vision unavailable", False, (1280, 720), (0., 0., 1., 1.), 1., 1.,
                   limits.hot, limits.rise, limits.window, limits.alarm, limits.clear)


def bound_profile(profile, model):
    """Bind to the complete running KModel digest before accepting its wire prefix."""
    if profile.calibrated and model:
        try:
            h = hashlib.sha256()
            with model.open("rb") as f:
                for block in iter(lambda: f.read(65536), b""):
                    h.update(block)
            if h.hexdigest() == profile.model_sha256:
                return profile
        except OSError:
            pass
    # Missing/mismatched identity cannot disable gas or extreme-temperature trips.
    return replace(profile, calibrated=False, model_sha256="")


def restore_latch(path):
    if not path.exists():
        return ()
    try:
        data = json.loads(read_record(path, 8192) or "")
        if (isinstance(data, dict) and data.get("schema") == "srtp.guard.v1"
                and data.get("level") in (0, 1, 2, 3) and isinstance(data.get("latched"), list)
                and (data["level"] == 3) == bool(data["latched"])
                and all(isinstance(cause, str) for cause in data["latched"])):
            return tuple(data["latched"])
    except (ValueError, RecursionError):
        pass
    return ("state_corrupt",)


class CloseOnly:
    """Optional exclusive actuator adapter. Launch a single close, never an open.

    Completion means only that the adapter returned; no valve-position feedback.
    """
    def __init__(self, command=()):
        self.command = tuple(command)
        self.child = None
        self.sent_at = None
        self.result = "idle"

    def apply(self, decision):
        if self.child is not None:
            code = self.child.poll()
            if code is None:
                if decision.ms - self.sent_at > 2000:
                    try:
                        self.child.kill()
                    except ProcessLookupError:
                        pass
                    self.result = "timeout"
                return self.result
            self.child = None
            self.result = "returned" if code == 0 else "failed"
        if not decision.close:
            self.result, self.sent_at = "idle", None
        elif not self.command:
            self.result = "simulated_close"
        elif self.result != "returned" and (
                self.sent_at is None or decision.ms - self.sent_at >= 1000):
            self.sent_at = decision.ms
            try:
                self.child = subprocess.Popen([*self.command, "close"], stdin=subprocess.DEVNULL,
                                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.result = "requested"
            except OSError:
                self.result = "failed"
        return self.result


class Service:
    def __init__(self, guard, state_file, *, alerts=None, actuator=None):
        self.guard, self.state_file = guard, state_file
        self.alerts, self.actuator = alerts, actuator or CloseOnly()
        self.last_key = None
        self.storage_errors = 0

    def step(self, ms, visual, sensors, status, *, reset=False, present=None):
        d = self.guard.step(ms, visual, sensors, status, reset=reset, present=present)
        result = self.actuator.apply(d)
        key = (d.level, d.close, d.latched)
        if self.alerts and key != self.last_key:
            self.alerts.offer(d)
        self.last_key = key
        record = d.record()
        record.update(actuator=result, position="unknown", vision_bound=self.guard.profile.calibrated,
                      storage_errors=self.storage_errors,
                      mqtt=self.alerts.stats() if self.alerts else None)
        try:
            publish(self.state_file, record)
        except OSError:
            # The next tick must still evaluate local inputs even if storage failed.
            self.storage_errors += 1
        return record


def replay(service, stream):
    """Only synthetic or captured one-line file contents. Caller supplies Linux sample time."""
    count = 0
    for row in stream:
        event = json.loads(row)
        if type(event.get("reset", False)) is not bool:
            raise ValueError("reset must be boolean")
        if event.get("present") is not None and type(event["present"]) is not bool:
            raise ValueError("present must be true, false or null")
        print(json.dumps(service.step(event["ms"], event.get("visual"), event.get("sensors"),
                                      event.get("status"), reset=event.get("reset", False),
                                      present=event.get("present")),
                         ensure_ascii=True))
        count += 1
    if not count:
        raise ValueError("empty fixture")


def serve(service, args):
    running, reset = True, False

    def stop(*_):
        nonlocal running
        running = False

    def request_reset(*_):
        nonlocal reset
        reset = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGUSR1, request_reset)
    # A file left by an earlier process is not proof of a fresh visual frame.
    initial = read_record(args.vision)
    while running:
        visual = read_record(args.vision)
        if visual == initial:
            visual = None
        elif visual is not None:
            initial = None
        sensors = read_record(args.sensors, 256)
        status = read_record(args.bridge, 256)
        ms = time.clock_gettime_ns(time.CLOCK_BOOTTIME) // 1000000
        requested, reset = reset, False
        service.step(ms, visual, sensors, status, reset=requested)
        time.sleep(.1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--visual-policy", type=Path, help="opt-in JSON for window, area, stove and smoke rules")
    p.add_argument("--profile", type=Path, help="bound camera profile, otherwise vision disabled")
    p.add_argument("--conf", type=Path, default=Path("/etc/srtp_fireguard.conf"))
    p.add_argument("--state", required=True, type=Path, help="private guard state file")
    p.add_argument("--model", type=Path, help="running KModel, full SHA-256 verified on startup")
    p.add_argument("--replay", type=Path, help="offline JSONL; disables broker and actuator")
    p.add_argument("--vision", type=Path, default=Path(
        "/sharefs/srtp_clean/ui_overlay/status_ram/vision.v2"))
    p.add_argument("--sensors", type=Path, default=Path("/tmp/srtp_fusion_env.v1"))
    p.add_argument("--bridge", type=Path, default=Path(
        "/sharefs/srtp_clean/ui_overlay/status_ram/status.txt"))
    p.add_argument("--close-hook", type=Path, help="exclusive close-only executable (opt-in)")
    p.add_argument("--broker", help="IPv4 of isolated test broker (opt-in)")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--device", default="k230")
    p.add_argument("--spool", type=Path)
    args = p.parse_args()
    if args.replay and (args.broker or args.close_hook):
        p.error("offline replay has no live outputs")
    if args.broker and not args.spool:
        p.error("provide private --spool for S3")
    if not args.replay and (os.name != "posix" or not hasattr(time, "CLOCK_BOOTTIME")):
        p.error("file service requires Linux CLOCK_BOOTTIME")
    inputs = (args.visual_policy, args.profile, args.conf, args.model, args.replay, args.vision,
              args.sensors, args.bridge, args.close_hook)
    if any(path and args.state.resolve() == path.resolve() for path in inputs):
        p.error("state must not replace an input")
    limits = Limits.read(args.conf)
    profile = load_profile(args.profile, limits)
    if not args.replay:
        profile = bound_profile(profile, args.model)
    policy = (VisualPolicy(**json.loads(args.visual_policy.read_text(encoding="utf-8-sig")))
              if args.visual_policy else None)
    if policy and not args.replay and policy.reflection in ("area", "static", "combined"):
        p.error("suppressive reflection modes are offline experiments only")
    guard = Guard(profile, limits, restored=restore_latch(args.state), policy=policy)
    alerts = Alerts(args.broker, args.port, args.device, args.spool).start() if args.broker else None
    service = Service(guard, args.state, alerts=alerts,
                      actuator=CloseOnly([args.close_hook.resolve()] if args.close_hook else ()))
    try:
        if args.replay:
            with args.replay.open(encoding="utf-8-sig") as f:
                replay(service, f)
        else:
            serve(service, args)
    finally:
        if alerts:
            alerts.close()


if __name__ == "__main__":
    main()

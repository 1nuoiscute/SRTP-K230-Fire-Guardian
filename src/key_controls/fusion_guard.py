"""Linux shadow interlock. Policy layered on the monitor's exact Fusion instance."""
from collections import deque
from dataclasses import asdict, dataclass, replace
import statistics

from fusion_io import parse_bridge, parse_sensors, parse_vision
from fusion import Fusion, SENSOR_TTL, VISION_TTL, WARNING_SECONDS, Signal, VisualPolicy

BRIDGE_TIMEOUT_MS = 6000
RESET_HOLD_MS = 5000
STATES = ("NORMAL", "WATCH", "WARNING", "HIGH_SHUTOFF")


@dataclass(frozen=True)
class Decision:
    ms: int
    level: int
    advisory: str
    reasons: tuple[str, ...]
    faults: tuple[str, ...]
    latched: tuple[str, ...]
    reset_ready: bool
    close: bool
    baseline: dict
    visual: dict | None = None

    def record(self):
        data = asdict(self)
        if self.visual is None:
            data.pop("visual")
        return dict(data, schema="srtp.guard.v1", state=STATES[self.level],
                    request="CLOSE" if self.close else "HOLD", simulated=True)


class Baseline:
    """Last 60 accepted, independent NORMAL samples per channel; exclude the test point."""
    def __init__(self, floor, k=3.0):
        self.floor, self.k = floor, k
        self.values = deque(maxlen=60)
        self.signal = Signal()
        self.limit = None

    def observe(self, at, value):
        if value is None or at - self.signal.at > SENSOR_TTL:
            self.values.clear()
        self.limit = None
        if len(self.values) >= 12:
            self.limit = (statistics.fmean(self.values) +
                          self.k * max(self.floor, statistics.pstdev(self.values)))
        above = value is not None and self.limit is not None and value >= self.limit
        self.signal.update(at, above, SENSOR_TTL, "adaptive")


def parsed(parser, line, *args):
    if not isinstance(line, str):
        return None
    try:
        return parser(line, *args)
    except (ValueError, OverflowError):
        return None


class Guard:
    def __init__(self, profile, limits, *, restored=(), policy: VisualPolicy | None = None):
        self.limits = limits
        self.profile = limits.apply(profile)
        self.policy = policy
        self.fusion = Fusion(self.profile, policy=policy)
        self.latched = set(restored)
        self.clear_since = None
        self.previous_ms = None
        self.last_bridge = None
        self.bridge_at = None
        self.last_vision = None
        self.last_environment = None
        self.last_valid = {}
        self.baselines = {"temp": Baseline(.5), "mq2": Baseline(10)}

    def _vision(self, now, line, patches):
        msg = parsed(parse_vision, line)
        old = self.last_vision
        if msg is None or msg.model != self.profile.model_sha256[:16]:
            self.fusion.reset_visual("视觉快照缺失或模型身份不匹配")
            return
        if old is not None:
            if msg == old:
                return
            if msg.session < old.session or (msg.session == old.session and
                    (msg.frame.seq <= old.frame.seq or msg.frame.ms <= old.frame.ms)):
                self.fusion.reset_visual("视觉序号或源时间回退")
                return
            if msg.session != old.session:
                self.fusion.reset_visual()
        self.last_vision = msg
        # Optional PC-only luminance grids may be missing. Bad grids must not
        # disable gas/temperature trips or qualify a frame as pixel-stable.
        if patches is not None and (not isinstance(patches, (tuple, list))
                                    or len(patches) != len(msg.frame.boxes)
                                    or any(not isinstance(x, bytes) or not 1 <= len(x) <= 144
                                           for x in patches)):
            patches = None
        self.fusion.observe_visual(now, msg.frame, patches=patches)

    def _environment(self, ms, line):
        """Track raw freshness separately: a valid cool sample can lack a rise baseline."""
        env = parsed(parse_sensors, line, ms)
        previous = self.last_environment
        changed = set()
        if env is None or previous and env.producer < previous.producer:
            self.last_valid.clear()
            self.fusion.reset_environment("快照缺失或代次回退")
            return changed
        if previous is None or previous.producer != env.producer:
            previous = None
            self.last_valid.clear()
            self.baselines = {"temp": Baseline(.5), "mq2": Baseline(10)}
        for name in self.baselines:
            sample = getattr(env, name)
            old = getattr(previous, name) if previous else None
            if old is not None and sample.sequence <= old.sequence:
                if sample != old:
                    self.last_valid.pop(name, None)
                    # Never lower a channel's watermark. A replay of the old
                    # "good" packet must not restore a channel after a rollback.
                    env = replace(env, **{name: old})
                continue
            changed.add(name)
            if old is not None and sample.sampled_ms <= old.sampled_ms:
                sample = replace(sample, sampled_ms=old.sampled_ms, value=None)
                env = replace(env, **{name: sample})
            if sample.value is None or ms - sample.sampled_ms > SENSOR_TTL * 1000:
                self.last_valid.pop(name, None)
            else:
                self.last_valid[name] = sample
        self.fusion.observe_environment(ms / 1000, env)
        self.last_environment = env
        return changed

    def _bridge(self, ms, line, faults, trips):
        sample = parsed(parse_bridge, line)
        if self.bridge_at is None:
            self.bridge_at = ms
        old = self.last_bridge
        if ms - self.bridge_at > BRIDGE_TIMEOUT_MS:
            trips.add("bridge_frozen")
        if sample is None:
            faults.add("bridge_missing")
            return None
        if old is None or sample.seq != old.seq:
            if old and sample.seq < old.seq:
                trips.add("bridge_rollback")
            self.last_bridge, self.bridge_at = sample, ms
        elif sample != old:
            faults.add("bridge_inconsistent")
        if sample.bad_temp:
            faults.add("bridge_temp")
        if sample.bad_gas:
            faults.add("bridge_mq2")
        if sample.flame_mv is None:
            faults.add("flame")
        elif sample.flame_mv >= self.limits.flame_on:
            trips.add("flame_hard")
        return sample.flame_mv

    def _cooking_risk(self, now, temp, present, reasons):
        """Only current, fresh evidence. Unobserved presence is never absence."""
        gate, p = self.fusion.gate, self.policy
        if not gate or not gate.latest or now-self.fusion.visual.at > VISION_TTL:
            return 0, None
        evidence = gate.latest
        if evidence.large:
            reasons.add("LARGE_BOX")
        if evidence.filtered:
            reasons.add("EXPERIMENTAL_FILTER")
        if evidence.outside and not evidence.confirmed:
            reasons.add("OUTSIDE_PENDING")
        if evidence.confirmed:
            reasons.add("OUTSIDE_FIRE")
        level = 0
        history = self.fusion.temperatures
        rise = bool(temp and history and
                    self.limits.window <= history[-1][0]-history[0][0] <= self.limits.window+SENSOR_TTL
                    and temp.value-history[0][1] >= self.limits.rise)
        if p.stove_long_ms and evidence.stove_ms >= p.stove_long_ms:
            reasons.add("STOVE_ON_LONG")
            level = 1
            hot = temp and temp.value >= self.limits.hot
            if present is False or rise or hot:
                reasons.add("DRY_BOIL_RISK")
                if present is False:
                    reasons.add("UNATTENDED")
                if rise:
                    reasons.add("TEMP_RISE")
                if hot:
                    reasons.add("OVER_TEMP")
                level = 2
        if evidence.smoke and rise:
            reasons.update(("SMOKE_WITH_RISE", "DRY_BOIL_RISK"))
            level = 2
        return level, asdict(evidence)

    def step(self, ms, visual, sensors, status, *, reset=False, present=None, patches=None):
        if type(ms) is not int or ms < 0 or self.previous_ms is not None and ms < self.previous_ms:
            raise ValueError("Linux boottime must not regress")
        if self.previous_ms is not None and ms - self.previous_ms > VISION_TTL * 1000:
            self.clear_since = None
        self.previous_ms = ms
        now = ms / 1000
        faults, trips, reasons = set(), set(), set()
        self._vision(now, visual, patches)
        changed = self._environment(ms, sensors)
        flame = self._bridge(ms, status, faults, trips)
        limits = self.limits
        for name in self.baselines:
            sample = self.last_valid.get(name)
            if not sample or ms - sample.sampled_ms > SENSOR_TTL * 1000:
                self.last_valid.pop(name, None)
                faults.add(name)
        temp, gas = self.last_valid.get("temp"), self.last_valid.get("mq2")
        if gas and gas.value >= limits.alarm:
            trips.add("mq2_hard")
        if temp and temp.value >= limits.hot:
            trips.add("temp_hard")
        judge = self.fusion.judgement(now)
        if judge.state == "HIGH":
            trips.add("corroborated")
        # A missing physical channel inhibits release immediately. Visual coverage
        # and the rise warm-up are reported separately, without disabling hard trips.
        inhibit = bool(faults)
        if self.fusion.visual.current(now, VISION_TTL) is None:
            faults.add("vision")
        if self.fusion.heat.current(now, SENSOR_TTL) is None and temp:
            faults.add("heat_unready")
        level = {"NORMAL": 0, "UNKNOWN": 1, "WATCH": 1, "WARNING": 2, "HIGH": 3}[judge.state]
        cooking, evidence = self._cooking_risk(now, temp, present, reasons)
        level = max(level, cooking)
        if inhibit:
            level = max(level, 2)
        if judge.state in ("WATCH", "WARNING", "HIGH"):
            reasons.update(judge.evidence)
        if judge.state == "UNKNOWN":
            reasons.add("incomplete")
        for name, baseline in self.baselines.items():
            sample = self.last_valid.get(name)
            if not sample:
                baseline.observe(now, None)
            elif name in changed:
                baseline.observe(sample.sampled_ms / 1000, sample.value)
            if baseline.signal.current(now, SENSOR_TTL):
                reasons.add(name + "_adaptive")
                level = max(level, 2 if baseline.signal.duration(now, SENSOR_TTL) >= WARNING_SECONDS else 1)
        # Either channel in WATCH freezes learning on both. Never absorb a
        # full multi-sensor event into the other channel's normal baseline.
        if not (self.latched or trips or faults or level):
            for name in changed:
                self.baselines[name].values.append(self.last_valid[name].value)
        self.latched.update(trips)
        # Require true negative evidence, full coverage, cool values and a full
        # fresh hold period before accepting one explicit local reset edge.
        history = self.fusion.temperatures
        clear = (level == 0 and not faults and not trips and gas.value <= limits.clear
                 and temp.value < limits.cool and flame <= limits.flame_off
                 and history and temp.value - history[0][1] <= limits.rise_clear)
        if not clear or not self.latched:
            self.clear_since = None
        elif self.clear_since is None:
            self.clear_since = ms
        # Wall-clock polling alone cannot satisfy the recovery hold. Require
        # new safe evidence from every source through the end of the interval.
        ready = False
        if self.clear_since is not None:
            through = min(temp.sampled_ms, gas.sampled_ms, self.bridge_at,
                          round(self.fusion.visual.at * 1000))
            ready = through - self.clear_since >= RESET_HOLD_MS
        if reset and ready:
            self.latched.clear()
            self.clear_since, ready = None, False
            reasons.add("manual_reset")
        elif reset:
            reasons.add("reset_denied")
        if self.latched:
            level = 3
        return Decision(ms, level, judge.state, tuple(sorted(reasons | trips)),
                        tuple(sorted(faults)), tuple(sorted(self.latched)), ready,
                        inhibit or bool(self.latched),
                        {key: {"n": len(b.values), "limit": b.limit}
                         for key, b in self.baselines.items()}, evidence)

from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest

from board_data import Environment, SensorReading, demo_snapshot, parse_environment
from fusion import DEMO_PROFILE as PROFILE, Frame, Fusion, Profile, parse_frame
from session import Timeline


INSIDE = (500, 400, 570, 510, .9)
OUTSIDE = (970, 110, 1040, 220, .9)
BOOT_A = "11111111-1111-1111-1111-111111111111"
BOOT_B = "22222222-2222-2222-2222-222222222222"


def frame(seq, t, *boxes, total=None):
    return Frame(seq, int(t*1000), 1280, 720, len(boxes) if total is None else total, boxes)


def status(seq, temp=25, gas=380, *, t=None, age=0):
    ms = int(1000 * (100 + (seq if t is None else t)))
    return Environment(10, ms + int(age * 1000), SensorReading(seq+1, ms, temp),
                       SensorReading(seq+1, ms, gas if gas >= 0 else None))


def record(timeline, t, kind, data):
    timeline._add({"t": t, "at": "2026-11-27T10:00:00+08:00", "kind": kind, "data": data})


def snapshot(boot, seq):
    return {**demo_snapshot(), "board": boot,
            "status": f"v2 {seq} 1 64 50 1 1000 0 520 -1",
            "fusion_env": f"v1 10 {seq+1} {(100+seq)*1000} 1 64 "
                          f"{seq+1} {(100+seq)*1000} 1 520\n{100+seq:.2f} 0.00"}


class FusionTest(unittest.TestCase):
    def test_valid_empty_frame_and_partial_or_broken_geometry(self):
        self.assertEqual(parse_frame("SRTP_VIS1 1 0 1280 720 0").boxes, ())
        self.assertIsNone(parse_frame("SINGLE_PROGRESS frames=1 boxes=0"))
        for damaged in ("SRTP_VIS1 1 0 1280 720 1", "SRTP_VIS1 1 0 1280 720 1 1 2 1281 4 .6",
                        "SRTP_VIS1 1 0 1280 720 1 1 2 3 4 nan"):
            with self.subTest(damaged=damaged), self.assertRaises(ValueError):
                parse_frame(damaged)
        f = Fusion(PROFILE)
        f.observe_visual(1, frame(1, 1, INSIDE, total=100))
        self.assertIsNone(f.visual.value)
        f.observe_visual(2, frame(2, 2, OUTSIDE, total=100))
        self.assertEqual(f.judgement(2).state, "WATCH")

    def test_in_roi_fire_and_genuine_empty_frames_can_be_normal(self):
        f = Fusion(PROFILE)
        for t in range(13):
            f.observe_environment(t, status(t))
            f.observe_visual(t, frame(t+1, t, INSIDE))
        self.assertEqual(f.judgement(12).state, "NORMAL")
        f.observe_visual(13, frame(14, 13))
        self.assertEqual(f.judgement(13).state, "NORMAL")
        self.assertEqual(f.judgement(15).state, "UNKNOWN")

    def test_visual_warns_alone_and_visual_plus_heat_confirms(self):
        f = Fusion(PROFILE)
        for t in range(4):
            f.observe_visual(t, frame(t+1, t, OUTSIDE))
            self.assertEqual(f.judgement(t).state, "WATCH" if t < 2 else "WARNING")
        f.reset()
        for t in range(4):
            f.observe_visual(t, frame(t+1, t, OUTSIDE))
            f.observe_environment(t, status(t, temp=65, gas=-1))
        self.assertEqual(f.judgement(3).state, "HIGH")
        self.assertEqual(f.judgement(3).evidence, ("视觉越界", "温度异常"))
        self.assertEqual(f.judgement(5).state, "WARNING")  # Retain independent heat.

    def test_duplicate_samples_and_clock_gaps_do_not_extend_a_streak(self):
        f = Fusion(PROFILE)
        f.observe_visual(0, frame(1, 0, OUTSIDE))
        f.observe_visual(1.5, frame(1, 0, OUTSIDE))  # same frame
        self.assertEqual(f.judgement(2).state, "UNKNOWN")
        f.observe_visual(2, frame(2, 2, OUTSIDE))
        self.assertEqual(f.judgement(2).state, "WATCH")
        f.observe_visual(3, frame(3, 3, OUTSIDE))
        f.observe_visual(4, frame(1, 4, OUTSIDE))  # new producer sequence
        self.assertEqual(f.judgement(4).state, "WATCH")
        f.observe_environment(4, status(7, temp=64, gas=540, t=4))
        f.observe_environment(7, status(7, temp=64, gas=540, t=4))  # stale bridge seq
        self.assertEqual(f.judgement(7).state, "WATCH")
        self.assertEqual(f.judgement(10).state, "UNKNOWN")

    def test_temperature_rise_mq2_hysteresis_and_independent_channels(self):
        f = Fusion(PROFILE)
        for t in range(13):
            f.observe_environment(t, status(t, 25 if t == 0 else 32, gas=465 if t >= 10 else 400))
        self.assertTrue(f.heat.value)
        f.observe_environment(13, status(13, temp=None, gas=430))
        self.assertEqual(f.judgement(13).evidence, ("MQ-2 偏高",))
        f.observe_environment(14, status(14, temp=None, gas=410))
        self.assertEqual(f.judgement(14).state, "UNKNOWN")

    def test_visual_and_mq2_can_corroborate_without_inventing_heat(self):
        f = Fusion(PROFILE)
        for t in range(4):
            f.observe_visual(t, frame(t+1, t, OUTSIDE))
            f.observe_environment(t, status(t, temp=None, gas=550))
        result = f.judgement(3)
        self.assertEqual(result.state, "HIGH")
        self.assertEqual(result.evidence, ("视觉越界", "MQ-2 偏高"))
        self.assertEqual(result.coverage[1], "缺失或未就绪")

    def test_fusion_profile_is_explicit_and_validated(self):
        self.assertEqual(Profile.parse(asdict(PROFILE)), PROFILE)
        with self.assertRaises(ValueError):
            Profile.parse({**asdict(PROFILE), "roi": (.8, .2, .4, .8)})
        for profile in (None, replace(PROFILE, calibrated=False)):
            f = Fusion(profile)
            f.observe_visual(0, frame(1, 0, OUTSIDE))
            f.observe_environment(0, status(1, temp=65, gas=500))
            self.assertEqual(f.judgement(0).state, "UNKNOWN")

    def test_uncalibrated_view_preserves_capture_quality_and_invalid_readings(self):
        f = Fusion(replace(PROFILE, calibrated=False))
        f.observe_visual(0, frame(1, 0))
        f.observe_environment(0, status(1, temp=37.08, gas=-1))
        decision = f.judgement(0)
        self.assertEqual(decision.state, "UNKNOWN")
        self.assertEqual(decision.details, (
            "有效空帧 · 机位未标定", "37.08 ℃ · 未标定", "样本无效"))
        f.observe_visual(1, frame(2, 1, INSIDE, total=20))
        self.assertIn("检测框传输截断", f.judgement(1).details[0])
        f.observe_environment(1.5, status(1, temp=37.08, gas=-1))
        self.assertEqual(f.judgement(5.1).details[1:], ("采样已过期", "采样已过期"))

    def test_stalled_heat_does_not_inherit_mq2_progress(self):
        f = Fusion(PROFILE)
        first = status(1, temp=66, gas=510)
        for t in range(4):
            new_gas = SensorReading(t+1, first.mq2.sampled_ms+t*1000, 400)
            f.observe_environment(t, Environment(10, 101000+t*1000, first.temp, new_gas))
            f.observe_visual(t, frame(t+1, t, OUTSIDE))
        decision = f.judgement(3)
        self.assertEqual(decision.state, "WARNING")
        self.assertEqual(decision.durations[1], 0)
        self.assertEqual(decision.overlap, 0)

    def test_old_samples_are_aged_before_receipt_and_new_process_resets(self):
        f = Fusion(PROFILE)
        f.observe_environment(10, status(1, temp=65, gas=540, age=5.1))
        self.assertEqual(f.judgement(10).state, "UNKNOWN")
        for t in (11, 12, 13):
            f.observe_environment(t, status(t, temp=65, gas=540))
        self.assertEqual(f.judgement(13).state, "WARNING")
        f.observe_environment(14, replace(status(1, temp=65, gas=540), producer=20))
        self.assertEqual(f.judgement(14).state, "WATCH")

    def test_old_sessions_cannot_use_legacy_bridge_sequence(self):
        timeline = Timeline("fixture", PROFILE)
        for t in range(5):
            raw = snapshot(BOOT_A, t)
            del raw["fusion_env"]
            record(timeline, t, "sample", {"state": "fresh", "message": "fixture", "raw": raw})
            record(timeline, t, "rt_line",
                   {"text": f"SRTP_VIS1 {t+1} {1000*t} 1280 720 1 970 110 1040 220 .89"})
        decision = timeline.fusion_at(9)
        self.assertEqual(decision.state, "WARNING")
        self.assertEqual(decision.details[1:], ("缺少独立样本身份", "缺少独立样本身份"))

    def test_distinguishes_empty_low_confidence_truncated_and_disconnect(self):
        f = Fusion(PROFILE)
        for t, data, expected in (
                (0, frame(1, 0), "有效空帧"),
                (1, frame(2, 1, (*OUTSIDE[:4], .29)), "检测框置信度不足"),
                (2, frame(3, 2, INSIDE, total=100), "检测框传输截断"),
                (3, frame(4, 3, OUTSIDE), "检测框越界")):
            f.observe_visual(t, data)
            self.assertEqual(f.judgement(t).details[0], expected)
        self.assertEqual(f.judgement(5).details[0], "采样已过期")

    def test_protocol_preserves_each_channels_stamp_and_validity(self):
        env = parse_environment("v1 1234567 5 10400 1 26.1 6 10700 0 0\n11.24 0.00")
        self.assertEqual(env.temp, SensorReading(5, 10400, 26.1))
        self.assertEqual(env.mq2, SensorReading(6, 10700, None))
        self.assertEqual(env.uptime_ms, 11249)
        self.assertIsNone(parse_environment("11.24 0.00"))
        with self.assertRaises(ValueError):
            parse_environment("v1 1234567 5 12000 1 26.1 6 10700 0 0\n11.24 0.00")

    def test_verified_model_required_for_bound_profile(self):
        profile = replace(PROFILE, model_sha256="1"*64, revision="fixture")
        timeline = Timeline("fixture", profile)
        for t in range(5):
            raw = {**snapshot(BOOT_A, t), "fusion_model": "2"*64}
            record(timeline, t, "sample", {"state": "fresh", "message": "fixture", "raw": raw})
            record(timeline, t, "rt_line",
                   {"text": f"SRTP_VIS1 {t+1} {1000*t} 1280 720 1 970 110 1040 220 .89"})
        self.assertEqual(timeline.fusion_at(9).state, "WARNING")
        self.assertIn("模型身份", timeline.fusion_at(9).details[0])

    def test_profile_and_judgements_survive_real_session_playback(self):
        timeline = Timeline("fixture", PROFILE)
        for t in range(5):
            record(timeline, t, "sample", {"state": "fresh", "message": "fixture",
                                           "raw": snapshot(BOOT_A, t)})
            record(timeline, t, "rt_line",
                   {"text": f"SRTP_VIS1 {t+1} {1000*t} 1280 720 1 970 110 1040 220 .89"})
        self.assertEqual(timeline.fusion_at(9).state, "HIGH")
        record(timeline, 5, "sample", {"state": "waiting", "message": "fixture",
                                      "raw": {**snapshot(BOOT_B, 1), "fusion_env": ""}})
        self.assertEqual(timeline.fusion_at(10).state, "UNKNOWN")
        with tempfile.TemporaryDirectory() as out:
            path = Path(out) / "session.jsonl"
            timeline.save(path)
            reopened = Timeline.open(path)
        self.assertEqual(reopened.fusion.profile, PROFILE)
        self.assertEqual(reopened.fusion_at(9), timeline.fusion_at(9))
        self.assertEqual(reopened.fusion_at(10), timeline.fusion_at(10))

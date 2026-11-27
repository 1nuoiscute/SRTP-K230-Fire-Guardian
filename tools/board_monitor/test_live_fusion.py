from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest

from board_data import demo_snapshot, parse_status
from fusion import DEMO_PROFILE as PROFILE, Frame, Fusion, Profile, parse_frame
from session import Timeline


INSIDE = (500, 400, 570, 510, .9)
OUTSIDE = (970, 110, 1040, 220, .9)
BOOT_A = "11111111-1111-1111-1111-111111111111"
BOOT_B = "22222222-2222-2222-2222-222222222222"


def frame(seq, t, *boxes, total=None):
    return Frame(seq, int(t*1000), 1280, 720, len(boxes) if total is None else total, boxes)


def status(seq, temp=25, gas=380):
    return parse_status(f"v2 {seq} {int(temp is not None)} {temp or 0} 50 1 1000 0 {gas} -1")


def record(timeline, t, kind, data):
    timeline._add({"t": t, "at": "2026-11-27T10:00:00+08:00", "kind": kind, "data": data})


def snapshot(boot, seq):
    return {**demo_snapshot(), "board": boot,
            "status": f"v2 {seq} 1 64 50 1 1000 0 520 -1"}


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
        f.observe_environment(4, status(7, temp=64, gas=540))
        f.observe_environment(7, status(7, temp=64, gas=540))  # stale bridge seq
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

    def test_profile_and_judgements_survive_real_session_playback(self):
        timeline = Timeline("fixture", PROFILE)
        for t in range(4):
            record(timeline, t, "sample", {"state": "fresh", "message": "fixture",
                                           "raw": snapshot(BOOT_A, t)})
            record(timeline, t, "rt_line",
                   {"text": f"SRTP_VIS1 {t+1} {1000*t} 1280 720 1 970 110 1040 220 .89"})
        self.assertEqual(timeline.fusion_at(7).state, "HIGH")
        record(timeline, 4, "sample", {"state": "waiting", "message": "fixture",
                                      "raw": snapshot(BOOT_B, 1)})
        self.assertEqual(timeline.fusion_at(8).state, "UNKNOWN")
        with tempfile.TemporaryDirectory() as out:
            path = Path(out) / "session.jsonl"
            timeline.save(path)
            reopened = Timeline.open(path)
        self.assertEqual(reopened.fusion.profile, PROFILE)
        self.assertEqual(reopened.fusion_at(7), timeline.fusion_at(7))
        self.assertEqual(reopened.fusion_at(8), timeline.fusion_at(8))

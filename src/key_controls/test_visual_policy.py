"""Offline, artificial inputs only, including warm-up and independent source identities."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from fusion_guard import Guard, VisualPolicy
from fusion_io import parse_vision
from test_fusion_guard import (INNER, OUTER, START, PROFILE, LIMITS, bridge, environment,
                               tick, vision)

GIANT = "0 0 1000000 1000000 900000"
SMOKE = "420000 100000 610000 400000 820000"


def v3(i, fire="", smoke=SMOKE):
    peak = int(smoke.split()[4]) if smoke else 0
    return vision(i, fire).replace("VIS2", "VIS3") + f" {len(smoke.split())//5} {peak} {smoke}".rstrip()


def prepared(**kwargs):
    guard = Guard(PROFILE, LIMITS, policy=VisualPolicy(**kwargs))
    for i in range(41):
        tick(guard, i)
    return guard


def update(g, i, box=INNER, *, present=None, temp=25, gas=420, smoke=None, patches=None):
    message = vision(i, box) if smoke is None else v3(i, box, smoke)
    return g.step(START+i*1000, message, environment(i, temp, gas), bridge(i),
                  present=present, patches=patches)


class Confirmation(unittest.TestCase):
    def test_single_frame_in_838_no_warning_or_high(self):
        guard = prepared(n=3, m=5)
        levels = []
        for i in range(838):
            ms = START+41000+round(i*1000/30)
            line = vision(i+41, GIANT if i == 726 else "").split()
            line[3] = str(ms)
            sec = 41+i//30
            d = guard.step(ms, " ".join(line), environment(sec), bridge(sec))
            if i == 726:
                self.assertIn("OUTSIDE_PENDING", d.reasons)
                self.assertIn("LARGE_BOX", d.reasons)
                self.assertFalse(d.visual["confirmed"])
            levels.append(d.level)
        self.assertEqual(len(levels), 838)
        self.assertLess(max(levels), 2)

    def test_three_of_five_requires_current_hit(self):
        g = prepared(n=3, m=5)
        out = [tick(g, i+41, box) for i, box in enumerate([OUTER, "", OUTER, "", OUTER, ""])]
        self.assertEqual([d.visual["confirmed"] for d in out], [False]*4+[True, False])
        self.assertIn("OUTSIDE_FIRE", out[4].reasons)

    def test_confirmation_does_not_erase_persistent_fire(self):
        g = prepared(n=3, m=5)
        ds = [tick(g, i, OUTER) for i in range(41, 46)]
        self.assertEqual([d.level for d in ds], [1, 1, 1, 1, 2])

    def test_duplicate_poll_is_not_evidence(self):
        g = prepared(n=2, m=3)
        tick(g, 41, OUTER)
        self.assertFalse(g.step(START+42000, vision(41, OUTER), environment(42),
                                bridge(42)).visual["confirmed"])

    def test_missing_frame_cancels_vote(self):
        g = prepared(n=2, m=3)
        tick(g, 41, OUTER)
        tick(g, 42, None)
        self.assertFalse(tick(g, 43, OUTER).visual["confirmed"])

    def test_sampled_frame_counter_can_skip_at_two_hz(self):
        g = prepared(n=3, m=5)
        for i in range(8):
            line = vision(i+41, OUTER, seq=45+3*i).split()
            line[3] = str(41000+i*500)
            t = 41+i//2
            d = g.step(START+41000+500*i, " ".join(line), environment(t), bridge(t))
        self.assertEqual(d.level, 2)
        self.assertTrue(d.visual["confirmed"])

    def test_source_time_gap_always_breaks_confirmation(self):
        g = prepared(n=2, m=3)
        tick(g, 41, OUTER)
        d = g.step(START+42000, vision(48, OUTER), environment(42), bridge(42))
        self.assertFalse(d.visual["confirmed"])

    def test_seq_gap_resets_window(self):
        g = prepared(n=2, m=3, require_adjacent_seq=True)
        tick(g, 41, OUTER)
        d = g.step(START+42000, vision(42, OUTER, seq=50), environment(42), bridge(42))
        self.assertFalse(d.visual["confirmed"])

    def test_restarted_session(self):
        g = prepared(n=2, m=3)
        tick(g, 41, OUTER)
        d = g.step(START+42000, vision(42, OUTER, session=12), environment(42), bridge(42))
        self.assertFalse(d.visual["confirmed"])

    def test_invalid_parameters(self):
        for args in (dict(n=3, m=2), dict(n=0), dict(n=True), dict(m=10001),
                     dict(stove_long_ms=-1), dict(static_ms=0), dict(smoke_rise=1),
                     dict(reflection="on"), dict(smoke_score=.24), dict(static_samples=1),
                     dict(center_jitter=float("nan")), dict(max_box_area_ratio=float("inf"))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                VisualPolicy(**args)


class Stove(unittest.TestCase):
    def test_long_alone_is_watch_not_spread(self):
        g = prepared(stove_long_ms=2000)
        self.assertEqual([update(g, i).level for i in (41, 42)], [0, 0])
        d = update(g, 43)
        self.assertIn(d.level, (1, 2))
        self.assertEqual(d.visual["stove_ms"], 2000)
        self.assertEqual(d.reasons, ("STOVE_ON_LONG",))
        self.assertFalse(d.close)

    def test_unattended_requires_positive_signal(self):
        g = prepared(stove_long_ms=1000)
        update(g, 41, present=False)
        self.assertEqual(update(g, 42).level, 1)
        d = update(g, 43, present=False)
        self.assertEqual(d.level, 2)
        self.assertIn("UNATTENDED", d.reasons)
        self.assertIn("DRY_BOIL_RISK", d.reasons)
        self.assertNotIn("OUTSIDE_FIRE", d.reasons)
        self.assertEqual(update(g, 44, present=True).level, 1)

    def test_rise_requires_fresh_history(self):
        g = prepared(stove_long_ms=1000)
        update(g, 41)
        d = update(g, 42, temp=33)
        self.assertEqual(d.level, 2)
        self.assertIn("DRY_BOIL_RISK", d.reasons)
        self.assertIn("TEMP_RISE", d.reasons)

    def test_overheat_preserves_hard_trip(self):
        g = prepared(stove_long_ms=1000)
        update(g, 41)
        d = update(g, 42, temp=60)
        self.assertEqual(d.level, 3)
        self.assertIn("OVER_TEMP", d.reasons)
        self.assertIn("temp_hard", d.latched)

    def test_mixed_fire_is_not_stove_only(self):
        g = prepared(stove_long_ms=1000)
        update(g, 41)
        d = update(g, 42, INNER+" "+OUTER, present=False)
        self.assertNotIn("STOVE_ON_LONG", d.reasons)
        self.assertIn("OUTSIDE_FIRE", d.reasons)

    def test_no_vision_coverage_no_duration_credit(self):
        g = prepared(stove_long_ms=1000)
        update(g, 41)
        self.assertIsNone(tick(g, 42, None).visual)
        self.assertEqual(update(g, 43).visual["stove_ms"], 0)

    def test_stale_poll_cannot_extend_duration(self):
        g = prepared(stove_long_ms=1000)
        update(g, 41)
        d = g.step(START+42000, vision(41, INNER), environment(42), bridge(42))
        self.assertEqual(d.visual["stove_ms"], 0)
        d = g.step(START+43000, vision(41, INNER), environment(43), bridge(43))
        self.assertIsNone(d.visual)

    def test_camera_model_mismatch(self):
        g = prepared(stove_long_ms=1000)
        update(g, 41)
        d = g.step(START+42000, vision(42, INNER, prefix="1"*16), environment(42), bridge(42))
        self.assertIsNone(d.visual)
        self.assertIn("vision", d.faults)

    def test_absent_when_disabled(self):
        g = Guard(PROFILE, LIMITS)
        d = update(g, 1, present=False)
        self.assertNotIn("visual", d.record())
        self.assertNotIn("STOVE_ON_LONG", d.reasons)

    def test_truncation_inhibits_cooking_certification(self):
        g = prepared(stove_long_ms=1000)
        update(g, 41)
        line = vision(42, " ".join([INNER]*12)).replace("720 12 ", "720 13 ")
        d = g.step(START+42000, line, environment(42), bridge(42))
        self.assertEqual(d.visual["stove_ms"], 0)
        self.assertNotIn("STOVE_ON_LONG", d.reasons)


class Reflection(unittest.TestCase):
    def test_default_flag_does_not_remove_real_large_fire(self):
        g = prepared(max_box_area_ratio=.12)
        for i in range(41, 44):
            d = update(g, i, GIANT)
        self.assertEqual((d.level, d.visual["large"], d.visual["filtered"]), (2, 1, 0))
        self.assertIn("LARGE_BOX", d.reasons)

    def test_strict_area_boundary(self):
        g = prepared(reflection="area", max_box_area_ratio=1.)
        d = update(g, 41, GIANT)
        self.assertEqual(d.visual["large"], 0)
        self.assertTrue(d.visual["confirmed"])

    def test_filtered_is_unknown_not_proof_of_safety(self):
        g = prepared(reflection="area")
        d = update(g, 41, GIANT)
        self.assertEqual(d.advisory, "UNKNOWN")
        self.assertIn("vision", d.faults)
        self.assertEqual(d.visual["filtered"], 1)

    def test_other_box_remains(self):
        g = prepared(reflection="area")
        d = update(g, 41, GIANT+" "+OUTER)
        self.assertTrue(d.visual["confirmed"])
        self.assertEqual(d.visual["outside"], 1)

    def test_static_needs_count_and_duration(self):
        g = prepared(reflection="static", static_ms=3000, static_samples=3)
        ds = [update(g, i, OUTER) for i in range(41, 45)]
        self.assertEqual([d.visual["filtered"] for d in ds], [0, 0, 0, 1])

    def test_static_without_pixels_fails_open_for_flame(self):
        g = prepared(reflection="static", static_samples=2, require_pixels=True)
        update(g, 41, OUTER)
        self.assertTrue(update(g, 42, OUTER).visual["confirmed"])

    def test_luma_stable(self):
        g = prepared(reflection="static", static_samples=2, require_pixels=True)
        ds = [update(g, i, OUTER, patches=[bytes([52]*4)]) for i in (41, 42)]
        self.assertEqual([d.visual["filtered"] for d in ds], [0, 1])

    def test_edge_changes_at_same_mean(self):
        g = prepared(reflection="static", static_samples=2, require_pixels=True)
        update(g, 41, OUTER, patches=[bytes([1, 240])])
        d = update(g, 42, OUTER, patches=[bytes([240, 1])])
        self.assertEqual(d.visual["filtered"], 0)

    def test_suppression_preserves_hard_channel(self):
        g = prepared(reflection="combined")
        d = update(g, 41, GIANT, gas=650)
        self.assertIn("mq2_hard", d.latched)
        self.assertTrue(d.close)

    def test_malformed_luminance_cannot_mask_an_independent_trip(self):
        g = prepared(reflection="static", require_pixels=True, static_samples=2)
        update(g, 41, OUTER, patches=[bytes(144)])
        d = update(g, 42, OUTER, patches=["bad grid"], gas=690)
        self.assertEqual(d.visual["filtered"], 0)
        self.assertIn("mq2_hard", d.latched)

    def test_inhibited_reset(self):
        g = prepared(reflection="area")
        update(g, 41, GIANT, temp=62)
        for i in range(42, 80):
            d = tick(g, i, GIANT, reset=True)
        self.assertFalse(d.reset_ready)
        self.assertTrue(d.close)


class Smoke(unittest.TestCase):
    def test_optional_fields(self):
        f = parse_vision(v3(1, INNER)).frame
        self.assertEqual(f.boxes, parse_vision(vision(1, INNER)).frame.boxes)
        self.assertEqual(f.smoke_boxes[0], (537.6, 72., 780.8, 288., .82))

    def test_silent_when_absent(self):
        one, two = prepared(), prepared(smoke_rise=True)
        for i in range(41, 50):
            self.assertEqual(update(one, i, INNER, temp=34), update(two, i, INNER, smoke="", temp=34))

    def test_silent_when_disabled(self):
        one, two = prepared(), prepared()
        self.assertEqual(update(one, 41), update(two, 41, smoke=SMOKE))

    def test_smoke_with_rise_no_fire(self):
        g = prepared(smoke_rise=True)
        d = update(g, 41, "", smoke=SMOKE, temp=33)
        self.assertEqual(d.level, 2)
        self.assertIn("SMOKE_WITH_RISE", d.reasons)
        self.assertIn("DRY_BOIL_RISK", d.reasons)
        self.assertNotIn("OUTSIDE_FIRE", d.reasons)
        self.assertFalse(d.close)

    def test_smoke_only(self):
        g = prepared(smoke_rise=True)
        d = update(g, 41, "", smoke=SMOKE)
        self.assertTrue(d.visual["smoke"])
        self.assertEqual(d.level, 0)

    def test_weak_smoke_cannot_confirm(self):
        g = prepared(smoke_rise=True, smoke_score=.9)
        d = update(g, 41, "", smoke=SMOKE, temp=33)
        self.assertFalse(d.visual["smoke"])
        self.assertNotIn("DRY_BOIL_RISK", d.reasons)

    def test_smoke_uses_window(self):
        g = prepared(smoke_rise=True, n=2, m=3)
        self.assertFalse(update(g, 41, smoke=SMOKE).visual["smoke"])
        self.assertTrue(update(g, 42, smoke=SMOKE).visual["smoke"])

    def test_partial_vis3_and_wrong_peak(self):
        for line in (v3(1).rsplit(" ", 1)[0], v3(1).replace("820000", "830000", 1),
                     vision(1)+" 0 0", vision(1).replace("VIS2", "VIS3")):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_vision(line)

    def test_bad_smoke_cannot_mask_mq2(self):
        g = prepared(smoke_rise=True)
        d = g.step(START+41000, v3(41)+" extra", environment(41, gas=800), bridge(41))
        self.assertIn("mq2_hard", d.latched)
        self.assertTrue(d.close)


class ServiceIntegration(unittest.TestCase):
    def run_policy(self, event_list, policy):
        here = Path(__file__).resolve().parent
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"p.json").write_text(json.dumps(asdict(PROFILE)))
            (root/"policy.json").write_text(json.dumps(policy))
            (root/"fixture.jsonl").write_text("".join(json.dumps(e)+"\n" for e in event_list))
            return subprocess.run([sys.executable, "-B", "-S", str(here/"fusion_service.py"),
                                   "--conf", str(here/"srtp_fireguard.conf"), "--profile", "p.json",
                                   "--state", "state.json", "--visual-policy", "policy.json",
                                   "--replay", "fixture.jsonl"], cwd=root, capture_output=True,
                                  text=True, timeout=15)

    def test_json_config_and_presence_roundtrip(self):
        events = [dict(ms=START+i*1000, visual=vision(i, INNER), sensors=environment(i),
                       status=bridge(i), present=(i != 35)) for i in range(37)]
        result = self.run_policy(events, dict(n=3, m=5, stove_long_ms=30000, reflection="flag"))
        self.assertEqual(result.returncode, 0, result.stderr)
        reports = list(map(json.loads, result.stdout.splitlines()))
        self.assertEqual(reports[35]["visual"]["stove_ms"], 35000)
        self.assertIn("UNATTENDED", reports[35]["reasons"])
        self.assertEqual([row["level"] for row in reports[-3:]], [1, 2, 1])

    def test_invalid_presence_is_not_absence(self):
        result = self.run_policy([dict(ms=START, present="false")], {})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("present must be", result.stderr)

    def test_smoke_cli_with_no_site_packages(self):
        events = [dict(ms=START+i*1000, visual=v3(i), sensors=environment(i, temp=34 if i==34 else 25),
                       status=bridge(i)) for i in range(35)]
        result = self.run_policy(events, dict(smoke_rise=True, n=3, m=5))
        self.assertEqual(result.returncode, 0, result.stderr)
        final = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(final["level"], 2)
        self.assertIn("SMOKE_WITH_RISE", final["reasons"])


class SlidingWarning(unittest.TestCase):
    def test_window_is_opt_in_and_allows_short_gap(self):
        g = prepared(n=1, m=1, warning_window_ms=2000, warning_ratio=.75, warning_max_gap_ms=500, warning_min_samples=8)
        levels=[]
        for i in range(13): levels.append(tick(g, 41+i, '' if i == 5 else OUTER).level)
        self.assertEqual(levels[-1], 2)
        self.assertTrue(any(level == 1 for level in levels))

    def test_gap_over_limit_resets_window(self):
        g = prepared(n=1, m=1, warning_window_ms=2000, warning_ratio=.75, warning_max_gap_ms=500, warning_min_samples=8)
        for i in range(8): tick(g, 41+i, OUTER)
        self.assertEqual(tick(g, 49, OUTER).level, 2)
        d = g.step(START+55000, vision(55, OUTER), environment(55), bridge(55))
        self.assertLess(d.level, 2)

    def test_default_policy_keeps_duration_rule(self):
        g = prepared(n=1, m=1)
        for i in range(3): d=tick(g, 41+i, OUTER)
        self.assertIn(d.level, (1, 2))

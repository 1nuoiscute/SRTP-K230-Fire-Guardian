"""Deterministic fault injection. No hardware interfaces or wall-clock sleeps."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from fusion_guard import Guard
from fusion_io import Limits, parse_bridge, parse_sensors, parse_vision, publish, read_record
from fusion import Fusion, Profile

HERE = Path(__file__).resolve().parent
LIMITS = Limits.read(HERE / "srtp_fireguard.conf")
PROFILE = Profile("fixture", True, (1280, 720), (.30, .35, .70, .85), .50, .35,
                  60, 8, 30, 650, 490, "fixture-1", "a" * 64)
INNER = "400000 400000 550000 600000 900000"
OUTER = "10000 10000 120000 220000 900000"
START = 100000


def vision(i, box="", *, seq=None, session=11, prefix="a"*16):
    count = len(box.split()) // 5
    peak = int(box.split()[4]) if count else 0
    return (f"SRTP_VIS2 {session} {i+1 if seq is None else seq} {i*1000+1} "
            f"1280 720 {count} {peak} {prefix} {box}").strip()


def environment(i, temp=25, gas=420, *, producer=10, ti=None, gi=None):
    ti, gi = i if ti is None else ti, i if gi is None else gi
    return (f"v1 {producer} {ti+1} {START+ti*1000} {int(temp is not None)} {temp or 0} "
            f"{gi+1} {START+gi*1000} {int(gas is not None)} {gas or 0}")


def bridge(i, flame=800):
    return f"v2 {i+1} 1 25 55 1 970 0 420 {flame}"


def tick(g, i, box="", temp=25, gas=420, *, reset=False, flame=800,
         bridge_i=None, ti=None, gi=None, producer=10):
    return g.step(START + i*1000, vision(i, box) if box is not None else None,
                  environment(i, temp, gas, ti=ti, gi=gi, producer=producer),
                  bridge(i if bridge_i is None else bridge_i, flame), reset=reset)


def warm(end=45, box=""):
    g = Guard(PROFILE, LIMITS)
    for i in range(end+1):
        tick(g, i, box)
    return g


class Contracts(unittest.TestCase):
    def test_empty_is_a_valid_frame(self):
        self.assertEqual(parse_vision(vision(0)).frame.boxes, ())

    def test_original_coordinates(self):
        f = parse_vision(vision(0, INNER)).frame
        self.assertEqual(f.boxes[0], (512., 288., 704., 432., .9))

    def test_wrong_width_bound(self):
        with self.assertRaises(ValueError):
            parse_vision(vision(0).replace("1280", "4097"))

    def test_no_unreported_extra_boxes(self):
        with self.assertRaises(ValueError):
            parse_vision(vision(0) + " " + INNER)

    def test_missing_reported_box(self):
        with self.assertRaises(ValueError):
            parse_vision(vision(0, INNER).rsplit(" ", 1)[0])

    def test_invalid_peak_confidence(self):
        with self.assertRaises(ValueError):
            parse_vision(vision(0, INNER).replace("900000", "800000", 1))

    def test_model_identity_format(self):
        with self.assertRaises(ValueError):
            parse_vision(vision(0, prefix="not-a-model"))

    def test_reject_invalid_geometry(self):
        for box in ("400000 400000 400000 600000 900000", "10 10 1000001 100 900000",
                    "nan 0 3 3 250000", "10 10 20 20 249999"):
            with self.assertRaises(ValueError):
                parse_vision(vision(0, box))

    def test_reject_non_monotone_scores(self):
        with self.assertRaises(ValueError):
            parse_vision(vision(0, INNER.replace("900000", "800000") + " " + OUTER))

    def test_preserve_truncation(self):
        line = vision(0, " ".join([INNER]*12)).replace("720 12 ", "720 99 ")
        msg = parse_vision(line)
        self.assertEqual((msg.frame.total, len(msg.frame.boxes)), (99, 12))

    def test_independent_sensor_identities(self):
        a = parse_sensors(environment(3, ti=1), START + 3000)
        self.assertEqual((a.temp.sequence, a.mq2.sequence), (2, 4))

    def test_malformed_temperature_does_not_discard_gas(self):
        env = parse_sensors(environment(1, "broken", 880), START+1000)
        self.assertIsNone(env.temp.value)
        self.assertEqual(env.mq2.value, 880)

    def test_bad_gas_timestamp_is_local(self):
        env = parse_sensors(environment(0, 65, 400, gi=2), START)
        self.assertEqual(env.temp.value, 65)
        self.assertIsNone(env.mq2.value)

    def test_bridge_version_and_validity_flags(self):
        for row in (bridge(0).replace("v2", "v1"), "v2", bridge(1).replace(" 55 ", " nan ")):
            with self.assertRaises(ValueError):
                parse_bridge(row)

    def test_partial_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "snapshot"
            for data in (b"", b"partial", b"two\nlines\n", b"\xff\n", b"abc\0\n", b"z"*2048+b"\n"):
                p.write_bytes(data)
                self.assertIsNone(read_record(p))
            p.write_bytes(b"complete\n")
            self.assertEqual(read_record(p), "complete")

    def test_atomic_record_survives_serialization_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "state"
            publish(p, {"old": 1})
            with self.assertRaises(ValueError):
                publish(p, {"bad": float("nan")})
            self.assertEqual(json.loads(read_record(p)), {"old": 1})
            self.assertEqual(list(p.parent.iterdir()), [p])

    def test_config_overrides_inconsistent_profile(self):
        g = Guard(replace(PROFILE, mq2_on_mv=500, mq2_off_mv=400), LIMITS)
        self.assertEqual((g.profile.mq2_on_mv, g.profile.mq2_off_mv), (650, 490))

    def test_no_shell_config_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.conf"
            source = (HERE / "srtp_fireguard.conf").read_text()
            for value in ("$(echo 100)", "490", "700\nMQ2_ALARM_MV=800"):
                path.write_text(source.replace("MQ2_ALARM_MV=650", "MQ2_ALARM_MV="+value))
                with self.assertRaises(ValueError):
                    Limits.read(path)


class Policy(unittest.TestCase):
    def test_shared_fusion_matches_monitor_step_by_step(self):
        g, monitor = Guard(PROFILE, LIMITS), Fusion(PROFILE)
        for i in range(81):
            now = START + i*1000
            v = vision(i, OUTER if 35 < i < 60 else INNER)
            s = environment(i, 25 if i < 37 else 34, 650 if 70 <= i < 73 else 420)
            decision = g.step(now, v, s, bridge(i))
            monitor.observe_visual(now/1000, parse_vision(v).frame)
            monitor.observe_environment(now/1000, parse_sensors(s, now))
            self.assertEqual(g.fusion.judgement(now/1000), monitor.judgement(now/1000))
            self.assertEqual(decision.advisory, monitor.judgement(now/1000).state)

    def test_warmup_does_not_claim_normal(self):
        d = tick(Guard(PROFILE, LIMITS), 0)
        self.assertEqual((d.level, d.advisory), (1, "UNKNOWN"))
        self.assertIn("heat_unready", d.faults)

    def test_normal_cooking(self):
        d = tick(warm(), 46)
        self.assertEqual((d.level, d.close, d.advisory), (0, False, "NORMAL"))

    def test_under_pot_blue_flame(self):
        self.assertEqual(tick(warm(box=INNER), 46, INNER).level, 0)

    def test_single_steam_flash(self):
        g = warm()
        self.assertEqual(tick(g, 46, OUTER).level, 1)
        self.assertEqual(tick(g, 47, INNER).level, 0)

    def test_oil_fume_transient(self):
        g = warm()
        self.assertEqual(tick(g, 46, gas=480).level, 1)
        self.assertEqual(tick(g, 47).level, 0)

    def test_persistent_outside_without_partner(self):
        g = warm()
        for i in range(46, 54):
            d = tick(g, i, OUTER)
        self.assertEqual((d.level, d.close), (2, False))

    def test_mixed_inside_outside_frames(self):
        self.assertEqual(tick(warm(), 46, INNER + " " + OUTER).advisory, "WATCH")

    def test_rise_only_without_vision(self):
        g = warm()
        for i in range(46, 51):
            d = tick(g, i, None, 33)
        self.assertEqual((d.level, d.advisory), (2, "WARNING"))

    def test_fire_spread_three_seconds_of_overlap(self):
        g = warm()
        levels = [tick(g, i, OUTER, 33).level for i in range(46, 50)]
        self.assertEqual(levels, [1, 1, 2, 3])
        self.assertIn("corroborated", g.latched)

    def test_independent_gas_trip_without_vision(self):
        self.assertIn("mq2_hard", tick(Guard(PROFILE, LIMITS), 0, None, None, 650).latched)

    def test_independent_heat_trip_without_gas(self):
        self.assertIn("temp_hard", tick(Guard(PROFILE, LIMITS), 0, None, 60, None).latched)

    def test_unbound_camera_does_not_disable_hard_path(self):
        g = Guard(replace(PROFILE, calibrated=False, model_sha256=""), LIMITS)
        d = tick(g, 0, gas=900)
        self.assertEqual((d.level, d.advisory, d.close), (3, "UNKNOWN", True))

    def test_below_hard_boundary(self):
        d = tick(Guard(PROFILE, LIMITS), 0, None, 59.99, 649)
        self.assertFalse(d.latched)

    def test_legacy_flame_trip(self):
        self.assertIn("flame_hard", tick(warm(), 46, flame=1200).latched)

    def test_adaptive_baseline_has_noise_floor(self):
        d = tick(warm(), 46)
        self.assertEqual(d.baseline["temp"]["limit"], 26.5)
        self.assertEqual(d.baseline["mq2"]["limit"], 450)

    def test_adaptation_escalates_without_overriding_hard_trip(self):
        g = warm()
        for i in range(46, 49):
            d = tick(g, i, temp=27)
        self.assertIn("temp_adaptive", d.reasons)
        self.assertEqual((d.level, d.advisory), (2, "NORMAL"))
        self.assertEqual(tick(g, 49, temp=60).level, 3)

    def test_adaptation_does_not_learn_outlier(self):
        g = warm()
        old = tuple(g.baselines["mq2"].values)
        tick(g, 46, gas=590)
        self.assertEqual(tuple(g.baselines["mq2"].values), old)

    def test_adaptive_anomaly_freezes_both_windows(self):
        g = warm()
        old = tuple(g.baselines["mq2"].values)
        tick(g, 46, temp=28, gas=423)
        self.assertEqual(tuple(g.baselines["mq2"].values), old)

    def test_baseline_bounded(self):
        g = warm(end=150)
        self.assertEqual(len(g.baselines["temp"].values), 60)

    def test_duplicate_sensor_does_not_train_or_age_into_warning(self):
        g = warm()
        d = tick(g, 46, temp=28)
        for i in range(47, 51):
            again = tick(g, i, temp=28, ti=46)
        self.assertEqual(again.baseline["temp"], d.baseline["temp"])
        self.assertEqual(again.level, 1)


class Faults(unittest.TestCase):
    def test_temp_unplugged(self):
        d = tick(warm(), 46, temp=None)
        self.assertEqual((d.level, d.close), (2, True))
        self.assertIn("temp", d.faults)

    def test_mq2_unplugged(self):
        d = tick(warm(), 46, gas=None)
        self.assertEqual((d.level, d.close), (2, True))
        self.assertIn("mq2", d.faults)

    def test_flame_unplugged(self):
        d = tick(warm(), 46, flame=-1)
        self.assertEqual((d.level, d.close), (2, True))
        self.assertIn("flame", d.faults)

    def test_expired_temperature_does_not_disable_gas(self):
        g = warm()
        for i in range(46, 52):
            d = tick(g, i, ti=45)
        self.assertIn("temp", d.faults)
        self.assertNotIn("mq2", d.faults)
        self.assertEqual(tick(g, 52, gas=700, ti=45).level, 3)

    def test_mq2_ttl_is_inclusive(self):
        g = warm()
        for i in range(46, 51):
            d = tick(g, i, gi=45)
        self.assertNotIn("mq2", d.faults)
        self.assertIn("mq2", tick(g, 51, gi=45).faults)

    def test_bridge_exactly_six_seconds(self):
        g = warm()
        for i in range(46, 52):
            d = tick(g, i, bridge_i=45)
        self.assertFalse(d.latched)
        d = g.step(START+51001, vision(51), environment(51), bridge(45))
        self.assertIn("bridge_frozen", d.latched)

    def test_bridge_changes_in_content_do_not_reset_watchdog(self):
        g = warm()
        for i in range(46, 53):
            d = tick(g, i, bridge_i=45, flame=800+i)
        self.assertIn("bridge_inconsistent", d.faults)
        self.assertIn("bridge_frozen", d.latched)

    def test_missing_bridge_inhibits_then_latches(self):
        g = Guard(PROFILE, LIMITS)
        self.assertTrue(g.step(START, vision(0), environment(0), None).close)
        self.assertEqual(g.step(START+6001, vision(6), environment(6), None).level, 3)

    def test_old_gas_replay_cannot_repair_rollback(self):
        g = warm()
        self.assertIn("mq2", tick(g, 46, gi=40).faults)
        self.assertIn("mq2", tick(g, 47, gi=45).faults)
        self.assertNotIn("mq2", tick(g, 48).faults)

    def test_repeated_older_timestamp_cannot_repair_rollback(self):
        g = warm()
        for i in (46, 47):
            row = environment(i).replace(f"{START+i*1000} 1 420", f"{START+(i-5)*1000} 1 420")
            self.assertIn("mq2", g.step(START+i*1000, vision(i), row, bridge(i)).faults)
        self.assertNotIn("mq2", tick(g, 48).faults)

    def test_rollback_bridge(self):
        d = tick(warm(), 46, bridge_i=2)
        self.assertIn("bridge_rollback", d.latched)

    def test_no_invalid_data_is_normal(self):
        d = Guard(PROFILE, LIMITS).step(START, "torn", "torn", "torn")
        self.assertEqual((d.level, d.close), (2, True))

    def test_model_mismatch(self):
        d = warm().step(START+46000, vision(46, OUTER, prefix="b"*16),
                        environment(46), bridge(46))
        self.assertIn("vision", d.faults)
        self.assertEqual(d.advisory, "UNKNOWN")

    def test_visual_stale_does_not_sustain_confirmation(self):
        g = warm()
        for i in range(46, 51):
            d = g.step(START+i*1000, vision(46, OUTER), environment(i, 33), bridge(i))
        self.assertIn("vision", d.faults)
        self.assertNotIn("corroborated", d.latched)

    def test_fresh_ts_with_frozen_seq_fails(self):
        g = warm()
        d = g.step(START+46000, vision(46, OUTER, seq=46), environment(46), bridge(46))
        self.assertIn("vision", d.faults)

    def test_truncated_negative_means_unknown(self):
        line = vision(46, " ".join([INNER]*12)).replace("720 12 ", "720 25 ")
        d = warm().step(START+46000, line, environment(46), bridge(46))
        self.assertIn("vision", d.faults)

    def test_restarted_visual_resets_persistence(self):
        g = warm()
        for i in (46, 47):
            tick(g, i, OUTER)
        d = g.step(START+48000, vision(0, OUTER, session=12), environment(48), bridge(48))
        self.assertEqual(d.advisory, "WATCH")

    def test_producer_change_resets_baseline(self):
        d = tick(warm(), 46, producer=20)
        self.assertIn("heat_unready", d.faults)
        self.assertEqual(d.baseline["mq2"]["n"], 0)

    def test_regressive_host_time_rejected(self):
        with self.assertRaises(ValueError):
            tick(warm(), 25)

    def test_clock_jump_breaks_temperature_history(self):
        d = tick(warm(), 51, temp=36)
        self.assertIn("heat_unready", d.faults)

    def test_corrupt_temperature_still_honors_mq2(self):
        self.assertIn("mq2_hard", tick(warm(), 46, temp="nan", gas=680).latched)

    def test_corrupt_mq2_still_honors_temp(self):
        self.assertIn("temp_hard", tick(warm(), 46, temp=65, gas="bad").latched)


class Recovery(unittest.TestCase):
    def setUp(self):
        self.g = warm()
        self.assertTrue(tick(self.g, 46, gas=700).close)

    def test_early_manual_reset_is_not_queued(self):
        self.assertIn("reset_denied", tick(self.g, 47, reset=True).reasons)
        for i in range(48, 62):
            d = tick(self.g, i)
        self.assertTrue(d.reset_ready and d.close)

    def test_mq2_hysteresis_above_clear(self):
        for i in range(47, 63):
            d = tick(self.g, i, gas=491, reset=True)
        self.assertTrue(d.close)
        self.assertFalse(d.reset_ready)

    def test_temp_clear_is_strict(self):
        for i in range(47, 90):
            d = tick(self.g, i, temp=45, reset=True)
        self.assertTrue(d.close)

    def test_still_rising_blocks_reset(self):
        for i in range(47, 56):
            d = tick(self.g, i, temp=28, reset=True)
        self.assertTrue(d.close)

    def test_healthy_reset_after_full_hold(self):
        for i in range(47, 52):
            self.assertFalse(tick(self.g, i).reset_ready)
        self.assertTrue(tick(self.g, 52).reset_ready)
        d = tick(self.g, 53, reset=True)
        self.assertEqual((d.level, d.close, d.record()["request"]), (0, False, "HOLD"))
        self.assertIn("manual_reset", d.reasons)

    def test_old_gas_sample_cannot_complete_hold(self):
        for i in range(47, 53):
            d = tick(self.g, i, gi=47, reset=True)
        self.assertFalse(d.reset_ready)
        self.assertEqual(d.level, 3)

    def test_unchanged_bridge_cannot_complete_hold(self):
        for i in range(47, 53):
            d = tick(self.g, i, bridge_i=47, reset=True)
        self.assertFalse(d.reset_ready)
        self.assertIn("reset_denied", d.reasons)

    def test_missing_vision_prevents_reset(self):
        for i in range(47, 55):
            d = tick(self.g, i, None, reset=True)
        self.assertTrue(d.close)

    def test_gap_breaks_hold(self):
        for i in range(47, 51):
            tick(self.g, i)
        self.assertIn("reset_denied", tick(self.g, 53, reset=True).reasons)

    def test_new_hard_fault_overrides_ready_reset(self):
        for i in range(47, 55):
            tick(self.g, i)
        d = tick(self.g, 55, temp=70, reset=True)
        self.assertTrue(d.close)
        self.assertIn("temp_hard", d.latched)


if __name__ == "__main__":
    unittest.main()

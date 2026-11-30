from types import SimpleNamespace
import unittest
from unittest.mock import patch

from board_data import MODEL_PATH, demo_snapshot, parse_environment, read_fusion_model
from fusion_trial import capture, SourceContinuity, telemetry
from fusion import parse_frame
from session import Timeline


class BaselineCoverageTest(unittest.TestCase):
    def recording(self, *, stop_after=60, boot_banner=False, candidate=False, restart=None, aborted=False):
        timeline = Timeline("RTT_K230_ADB")
        for second in range(61):
            def add(kind, data):
                timeline._add({"t": second, "at": "2026-11-30T10:00:00+08:00",
                               "kind": kind, "data": data})

            raw = demo_snapshot()
            raw["fusion_env"] = ""
            if candidate:
                producer = 20 if restart is not None and second >= restart else 10
                ms = 100000 + second * 1000
                seq = second + 1
                raw["fusion_env"] = f"v1 {producer} {seq} {ms} 1 35 {seq} {ms} 1 400\n{100+second}.00"
                add("rt_line", {"text": f"SRTP_VIS1 {seq} {ms} 1280 720 0"})
            raw["fusion_model"] = "a" * 64
            add("sample", {"raw": raw, "state": "waiting", "message": "fixture"})
            if second <= stop_after:
                add("rt_line", {"text": f"SINGLE_PROGRESS frames={second * 6} elapsed={second}"})
                if second % 5 == 0:
                    add("rt_line", {"text": f"PREVIEW_PROGRESS frames={second * 30} elapsed={second}"})
            if second == 59 and boot_banner:
                add("rt_line", {"text": "OpenSBI v0.9"})
            if second == 60 and aborted:
                add("mark", {"text": "试跑中止：独立采样或视觉帧持续断档"})
        return timeline

    def test_continuous_progress_passes_without_fusion_sources(self):
        result = telemetry(self.recording(), 60, baseline_only=True)
        self.assertTrue(result["telemetry_pass"], result["errors"])
        self.assertEqual(result["rates"], {"SINGLE_PROGRESS": 6, "PREVIEW_PROGRESS": 30})

    def test_brief_progress_cannot_pass_a_full_baseline(self):
        result = telemetry(self.recording(stop_after=15), 60, baseline_only=True)
        self.assertFalse(result["telemetry_pass"])
        self.assertEqual(result["rates"]["SINGLE_PROGRESS"], 6)
        self.assertEqual(result["progress_max_gap_s"]["SINGLE_PROGRESS"], 45)

    def test_boot_banner_invalidates_an_otherwise_passing_trial(self):
        result = telemetry(self.recording(boot_banner=True), 60, baseline_only=True)
        self.assertFalse(result["telemetry_pass"])
        self.assertTrue(any("OpenSBI" in msg for msg in result["errors"]))

    def test_candidate_replay_rejects_a_different_producer_despite_no_host_gap(self):
        result = telemetry(self.recording(candidate=True), 60)
        self.assertTrue(result["telemetry_pass"], result["errors"])
        self.assertEqual(result["independent_samples"], {"temp": 61, "mq2": 61})
        result = telemetry(self.recording(candidate=True, restart=30), 60)
        self.assertFalse(result["telemetry_pass"])
        self.assertIn("环境采样进程在试跑期间更换", result["errors"])

    def test_abort_marker_cannot_pass_when_capture_already_hit_the_time_floor(self):
        result = telemetry(self.recording(candidate=True, aborted=True), 60)
        self.assertFalse(result["telemetry_pass"])
        self.assertIn("试跑中止：独立采样或视觉帧持续断档", result["errors"])


class SourceContinuityTest(unittest.TestCase):
    def test_repeated_frames_and_source_clock_gap(self):
        tracker = SourceContinuity()
        frame = parse_frame("SRTP_VIS1 1 9000 1280 720 0")
        self.assertTrue(tracker.observe_frame(frame))
        self.assertFalse(tracker.observe_frame(frame))
        with self.assertRaisesRegex(ValueError, "源时间持续断档"):
            tracker.observe_frame(parse_frame("SRTP_VIS1 2 12000 1280 720 0"))

    def test_host_observations_do_not_hide_a_source_sample_gap(self):
        tracker = SourceContinuity()
        first = parse_environment("v1 10 1 1000 1 25 1 1000 1 400\n5.01")
        repeated = parse_environment("v1 10 1 1000 1 25 1 1000 1 400\n6.00")
        later = parse_environment("v1 10 2 7000 1 25 2 7000 1 400\n7.00")
        self.assertEqual(set(tracker.observe_environment(first)), {"mq2", "temp"})
        self.assertEqual(tracker.observe_environment(repeated), {})
        with self.assertRaisesRegex(ValueError, "有效样本源时间持续断档"):
            tracker.observe_environment(later)

    def test_long_trial_without_calibration_fails_before_board_access(self):
        with patch("fusion_trial.adb_snapshot") as snapshot:
            with self.assertRaisesRegex(ValueError, "已标定机位配置"):
                capture(SimpleNamespace(seconds=300, profile=None))
        snapshot.assert_not_called()


class DeviceLineEndingsTest(unittest.TestCase):
    def test_model_identity_accepts_extra_empty_lines_from_adb(self):
        boot = "d9ed61b1-ed12-41b9-8603-14b453390c79"
        digest = "e" * 64
        for end_boot, expected in ((boot, digest), ("other-boot", "")):
            output = f"{boot}\n\n{digest}  {MODEL_PATH}\n\n{end_boot}\n\n"
            with patch("board_data.run_adb_shell", return_value=output):
                self.assertEqual(read_fusion_model("adb", "device", boot), expected)

    def test_environment_preserves_both_rows_with_adb_line_endings(self):
        record = "v1 123 1 100000 1 25 2 100010 1 398\n\n100.50 40.00\n\n"
        sample = parse_environment(record)
        self.assertEqual((sample.temp.value, sample.mq2.value), (25, 398))
        self.assertEqual(sample.uptime_ms, 100509)

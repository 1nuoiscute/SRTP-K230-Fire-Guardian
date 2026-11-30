import unittest
from unittest.mock import patch

from board_data import MODEL_PATH, demo_snapshot, parse_environment, read_fusion_model
from fusion_trial import telemetry
from session import Timeline


class BaselineCoverageTest(unittest.TestCase):
    def recording(self, *, stop_after=60, boot_banner=False):
        timeline = Timeline("RTT_K230_ADB")
        for second in range(61):
            def add(kind, data):
                timeline._add({"t": second, "at": "2026-11-30T10:00:00+08:00",
                               "kind": kind, "data": data})

            raw = demo_snapshot()
            raw["fusion_env"] = ""
            raw["fusion_model"] = "a" * 64
            add("sample", {"raw": raw, "state": "waiting", "message": "fixture"})
            if second <= stop_after:
                add("rt_line", {"text": f"SINGLE_PROGRESS frames={second * 6} elapsed={second}"})
                if second % 5 == 0:
                    add("rt_line", {"text": f"PREVIEW_PROGRESS frames={second * 30} elapsed={second}"})
            if second == 59 and boot_banner:
                add("rt_line", {"text": "OpenSBI v0.9"})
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

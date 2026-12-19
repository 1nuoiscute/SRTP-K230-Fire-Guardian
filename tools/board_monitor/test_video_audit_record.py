"""Validate the public numerical record without requesting any original footage."""
import json
from pathlib import Path
import unittest

from compare_stove_replays import GROUPS, SAMPLES, WOK
from offline_video_fusion_bench import digest

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "docs" / "v22_stove_crop_and_fusion_audit_20261220.json"


class ArchivedComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RECORD.read_text(encoding="utf-8"))
        cls.cases = json.loads(Path(__file__).with_name("development_video_cases.json").read_text(encoding="utf-8"))

    def test_input_and_sample_identity(self):
        self.assertFalse(self.data["hardware_validated"])
        self.assertEqual(digest(SAMPLES), self.data["samples_sha256"])
        self.assertEqual(self.data["provider"], "CPUExecutionProvider")
        self.assertEqual(set(self.data["runs"]["full"]["videos"]), set(self.cases))
        for run in self.data["runs"].values():
            for name, v in run["videos"].items():
                self.assertEqual(v["sha256"], self.cases[name]["sha256"])
                self.assertEqual(v["frames"], self.cases[name]["frames"])
                self.assertEqual(v["roi"], self.cases[name]["roi"])

    def test_all_views_conserve_frame_counts(self):
        for run in self.data["runs"].values():
            for v in run["videos"].values():
                self.assertEqual(sum(v["guard"].values()), v["frames"])
                cutoffs = sorted(v["scan"])
                counts = [v["scan"][t]["detected"] for t in cutoffs]
                self.assertEqual(counts, sorted(counts, reverse=True))
                self.assertEqual(v["metrics"]["detected"], v["scan"]["0.25"]["detected"])
                for event in v["scan"].values():
                    self.assertEqual(sum(event["states"].values()), v["frames"])
                    self.assertLessEqual(event["confirmed"], event["outside"])
                    self.assertLessEqual(event["outside"], event["detected"])
                for mode in v["ablation"].values():
                    self.assertEqual(mode["kept_frames"]+mode["lost_frames"], v["metrics"]["detected"])
                    self.assertGreaterEqual(mode["removed_boxes"], mode["lost_frames"])

    def test_cross_view_gains_and_losses(self):
        full = self.data["runs"]["full"]["videos"][WOK]
        for view, pairs in self.data["pair_sweep"].items():
            crop = self.data["runs"][view]["videos"][WOK]
            for key, row in pairs.items():
                self.assertEqual(row["both"]+row["full_only"], full["scan"][key]["detected"])
                self.assertEqual(row["both"]+row["crop_only"], crop["scan"][key]["detected"])
                self.assertEqual(sum(row[k] for k in ("both", "neither", "full_only", "crop_only")),
                                 full["frames"])
                for group in GROUPS:
                    metrics = row["sparse_at_iou20"][group]
                    self.assertEqual(metrics["full"]+len(metrics["gained"]), metrics["either"])
                    self.assertEqual(metrics["crop"]+len(metrics["lost"]), metrics["either"])

    def test_reviewable_threshold_matches(self):
        for group in GROUPS:
            data = self.data["wok"][group]
            for t, metrics in data["metrics"].items():
                for mode in ("full", "crop"):
                    self.assertEqual(metrics[mode], sum(r[mode+"_iou"] >= float(t) for r in data["samples"]))
                self.assertEqual(metrics["samples"], len(data["samples"]))
                self.assertEqual(len({x["index"] for x in data["samples"]}), len(data["samples"]))

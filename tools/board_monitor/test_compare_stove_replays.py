"""Synthetic independent checks for sparse-target matching and policy costs."""
from copy import deepcopy
import json
import unittest

from compare_stove_replays import (BOAT, GROUPS, SAMPLES, WOK, Run, regional, sample_hits,
                                   sample_rect, synthetic_costs, zone)


def box(xyxy, removed=()):
    return dict(xyxy_score=(*xyxy, .8), removed_by=removed)


class Review(unittest.TestCase):
    def test_map_reference_from_original_annotation_view(self):
        labels = dict(crop=[.25, .25, .75, .75], tile_wh=[50, 50])
        self.assertEqual(sample_rect([1, 10, 20, 40, 50], labels, (200, 200)), (70, 90, 130, 150))

    def test_other_burner_not_a_match(self):
        labels = dict(crop=[0, 0, 1, 1], tile_wh=[100, 100], **{k: [[0, 20, 50, 40, 80]] for k in GROUPS})
        left = [dict(boxes=[box((65, 44, 72, 66))])]
        right = [dict(boxes=[box((20, 50, 40, 80)), box((21, 51, 41, 81))])]
        result = sample_hits(labels, (100, 100), left, right)
        self.assertEqual(result["weak"]["metrics"]["0.50"],
                         dict(samples=1, full=0, crop=1, either=1, gained=[0], lost=[]))

    def test_predefined_sparse_regions(self):
        labels = json.loads(SAMPLES.read_text(encoding="utf-8"))
        self.assertEqual(labels["source"], WOK)
        w, h = labels["tile_wh"]
        for group in GROUPS:
            self.assertEqual(len(labels[group]), len({r[0] for r in labels[group]}))
            for i, l, t, r, b in labels[group]:
                self.assertTrue(0 <= i < 469 and i%10 == 0)
                self.assertTrue(0 <= l < r <= w and 0 <= t < b <= h)

    def test_count_frames_not_boxes(self):
        v = dict(video=BOAT, width=100, height=100)
        objs = [box((30, 15, 40, 55), ["area"]), box((32, 15, 42, 55)), box((62, 18, 90, 55), ["area"])]
        rows = [{"boxes": objs}, {"boxes": []}]
        self.assertEqual(regional(v, rows), {"kettle_region": 1, "pot_region": 1})
        self.assertEqual(regional(v, rows, "area"), {"kettle_region": 1})

    def test_separate_regions(self):
        self.assertEqual(zone(WOK, (.44, .53, .56, .80)), "wok_region")
        self.assertEqual(zone(WOK, (.62, .52, .71, .6)), "soup_region")
        self.assertEqual(zone(BOAT, (.62, .62, .71, .66)), "other")

    def test_unpaired_inputs_rejected(self):
        r = Run.__new__(Run)
        r.report = dict(resize="release", n=3, m=5, sensor_mode="normal", thresholds=[.25], model_sha256="a"*64)
        r.videos = {WOK: (dict(sha256="b"*64, frames=1, width=100, height=100, profile={}, audit=dict(policy={})),
                          [dict(ms=0)])}
        other = deepcopy(r)
        other.videos[WOK][0]["stove_crop"] = [.25, .25, .75, .75]
        r.verify_pair(other, WOK, crop=True)
        for field, value in (("resize", "opencv"), ("model_sha256", "1"*64), ("n", 1)):
            bad = deepcopy(other)
            bad.report[field] = value
            with self.assertRaises(ValueError):
                r.verify_pair(bad, WOK, crop=True)
        other.videos[WOK][1][0]["ms"] = 40
        with self.assertRaises(ValueError):
            r.verify_pair(other, WOK, crop=True)

    def test_costs_are_visible(self):
        result = synthetic_costs()
        self.assertEqual(result["static_reflection"]["off"]["peak"], 2)
        self.assertEqual(result["static_reflection"]["pixels"]["peak"], 1)
        self.assertEqual(result["stationary_fire"]["off"]["peak"], 3)
        self.assertEqual(result["stationary_fire"]["pixels"]["peak"], 2)
        self.assertEqual(result["flicker_fire"]["pixels"]["first_high_ms"], 8000)
        self.assertEqual(result["large_fire"]["area"]["peak"], 2)
        self.assertEqual({v["first_high_ms"] for v in result["gas_with_giant"].values()}, {1000})

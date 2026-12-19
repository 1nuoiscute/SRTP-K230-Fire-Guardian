#!/usr/bin/env python3
"""Unit tests for v21 dataset builder: deduplication, zero-leakage, weight caps, labels."""
from __future__ import annotations

import unittest

from build_fire_dataset_v21_20261219 import (
    MAX_ALLOWED_WEIGHT,
    assign_v20_weight,
    format_fire_yolo_label,
    greedy_diverse_select,
    verify_zero_leakage,
)


class TestBuildFireDatasetV2120261219(unittest.TestCase):
    def test_weight_cap_never_exceeds_3(self):
        for src in (
            "commons_reviewed",
            "context_queue3",
            "context_queue4",
            "kitchen_stove_fire",
            "ks_flame",
            "generic_fire",
            "nofire_real_indoor",
            "object_pan",
        ):
            w = assign_v20_weight(src)
            self.assertGreaterEqual(w, 1)
            self.assertLessEqual(w, MAX_ALLOWED_WEIGHT)

    def test_format_fire_yolo_label_clamps_and_validates(self):
        txt = format_fire_yolo_label([[0.5, 0.5, 0.2, 0.3], [0.01, 0.01, 0.05, 0.05]])
        lines = txt.strip().splitlines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertTrue(line.startswith("0 "))
        self.assertEqual(format_fire_yolo_label([]), "")

    def test_greedy_diverse_select_enforces_intra_and_cross_dhash(self):
        # Construct 64-bit hashes with known Hamming distances
        forbid = [0x0000000000000000]
        cands = [
            {"id": "too_close_forbid", "dhash": 0x00000000000000FF},  # dist 8 from forbid -> rejected (<11)
            {"id": "ok_a", "dhash": 0x00000000FFFFFFFF},              # dist 32 from forbid -> kept
            {"id": "dup_a", "dhash": 0x00000000FFFFFFF0},             # dist 4 from ok_a -> rejected (<9)
            {"id": "ok_b", "dhash": 0xFFFFFFFF00000000},              # dist 32 from forbid, 64 from ok_a -> kept
        ]
        sel = greedy_diverse_select(
            cands, limit=10, min_hamming=9, forbidden_dhashes=forbid, forbidden_min_hamming=11, seed=1
        )
        ids = {x["id"] for x in sel}
        self.assertEqual(len(sel), 2)
        self.assertIn("ok_b", ids)
        self.assertNotIn("too_close_forbid", ids)

    def test_verify_zero_leakage_detects_exact_and_near(self):
        a = [{"sha256": "aaa", "dhash": 0x0}]
        b_clean = [{"sha256": "bbb", "dhash": 0xFFFFFFFFFFFFFFFF}]
        b_exact = [{"sha256": "aaa", "dhash": 0xFFFFFFFFFFFFFFFF}]
        b_near = [{"sha256": "ccc", "dhash": 0x000000000000000F}]
        self.assertEqual(verify_zero_leakage(a, b_clean), {"exact_sha_overlap": 0, "near_dhash_overlap": 0})
        self.assertEqual(verify_zero_leakage(a, b_exact)["exact_sha_overlap"], 1)
        self.assertEqual(verify_zero_leakage(a, b_near)["near_dhash_overlap"], 1)


if __name__ == "__main__":
    unittest.main()

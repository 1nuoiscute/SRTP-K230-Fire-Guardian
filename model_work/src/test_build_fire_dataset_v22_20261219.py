#!/usr/bin/env python3
"""Unit tests for v22 dataset builder filters."""
from __future__ import annotations

import unittest

from build_fire_dataset_v22_20261219 import max_yolo_box_area, should_drop_giant_generic_fire


class TestBuildFireDatasetV2220261219(unittest.TestCase):
    def test_giant_generic_fire_dropped_while_kitchen_preserved(self):
        giant_lbl = "0 0.500000 0.500000 0.800000 0.700000\n"  # area = 0.56 > 0.45
        small_lbl = "0 0.500000 0.500000 0.200000 0.200000\n"  # area = 0.04 <= 0.45
        self.assertAlmostEqual(max_yolo_box_area(giant_lbl), 0.56, places=5)
        self.assertTrue(should_drop_giant_generic_fire("generic_fire", giant_lbl))
        self.assertFalse(should_drop_giant_generic_fire("generic_fire", small_lbl))
        self.assertFalse(should_drop_giant_generic_fire("ks_flame", giant_lbl))
        self.assertFalse(should_drop_giant_generic_fire("generic_fire", ""))


if __name__ == "__main__":
    unittest.main()

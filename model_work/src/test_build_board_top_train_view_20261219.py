#!/usr/bin/env python3
"""Unit tests for board-top training view YOLO box coordinate transformation."""
from __future__ import annotations

import unittest

from build_board_top_train_view_20261219 import transform_yolo_boxes_to_board_top


class TestBuildBoardTopTrainView20261219(unittest.TestCase):
    def test_16_9_box_transforms_to_top_360_region(self):
        # Original 1280x720 box centered at (0.5, 0.5) size (0.2, 0.5)
        # On 640x640 board_top (new_w=640, new_h=360, pad=0):
        # x stays 0.5, w stays 0.2; y becomes 0.5 * (360/640) = 0.28125, h becomes 0.5 * (360/640) = 0.28125
        meta = {
            "orig_w": 1280,
            "orig_h": 720,
            "scale_x": 0.5,
            "scale_y": 0.5,
            "pad_x": 0,
            "pad_y": 0,
            "size": 640,
        }
        out = transform_yolo_boxes_to_board_top("0 0.500000 0.500000 0.200000 0.500000\n", meta)
        cls, xc, yc, bw, bh = map(float, out.strip().split())
        self.assertEqual(int(cls), 0)
        self.assertAlmostEqual(xc, 0.5, places=5)
        self.assertAlmostEqual(yc, 0.28125, places=5)
        self.assertAlmostEqual(bw, 0.2, places=5)
        self.assertAlmostEqual(bh, 0.28125, places=5)

    def test_empty_label_remains_empty(self):
        meta = {"orig_w": 1280, "orig_h": 720, "scale_x": 0.5, "scale_y": 0.5, "pad_x": 0, "pad_y": 0, "size": 640}
        self.assertEqual(transform_yolo_boxes_to_board_top("", meta), "")


if __name__ == "__main__":
    unittest.main()

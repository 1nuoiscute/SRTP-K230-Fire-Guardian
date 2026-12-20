#!/usr/bin/env python3
"""Unit tests for v24 dim-violet augmentation and 384x640 native1 Fast ABI preprocessing."""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from build_fire_dataset_v24_20261220 import NEW18_BOXES, WIKI21_BOXES, synthesize_dim_violet_flame, xyxy_to_yolo
from rect384_tools_20261220 import RECT_H, RECT_W, preprocess_board_top_rect


class TestV24Pipeline(unittest.TestCase):
    def test_preprocess_board_top_rect_1280x720_exact_padding(self) -> None:
        arr = np.full((720, 1280, 3), 200, dtype=np.uint8)
        nchw, meta = preprocess_board_top_rect(Image.fromarray(arr))
        self.assertEqual(nchw.shape, (1, 3, RECT_H, RECT_W))
        self.assertEqual(nchw.dtype, np.uint8)
        self.assertEqual(meta["new_w"], 640)
        self.assertEqual(meta["new_h"], 360)
        self.assertEqual(int(nchw[0, 0, 0, 0]), 200)
        self.assertEqual(int(nchw[0, 0, 359, 639]), 200)
        # Rows 360..383 are exact 114 gray padding (only 24 rows!)
        self.assertTrue(np.all(nchw[0, :, 360:, :] == 114))

    def test_synthesize_dim_violet_flame_dims_and_shifts_cyan_toward_violet(self) -> None:
        cyan = np.zeros((32, 32, 3), dtype=np.uint8)
        cyan[:, :, 1] = 200  # G
        cyan[:, :, 2] = 250  # B
        out = synthesize_dim_violet_flame(cyan, dim_factor=0.55)
        self.assertEqual(out.shape, cyan.shape)
        self.assertEqual(out.dtype, np.uint8)
        # R increased relative to G, overall brightness dimmed
        self.assertGreater(float(out[:, :, 0].mean()), 20.0)
        self.assertLess(float(out[:, :, 1].mean()), 100.0)
        self.assertGreater(float(out[:, :, 2].mean()), float(out[:, :, 1].mean()))

    def test_curated_v24_boxes_are_valid_normalized_coordinates(self) -> None:
        for table in (WIKI21_BOXES, NEW18_BOXES):
            for fn, boxes in table.items():
                self.assertTrue(boxes, f"Empty boxes for {fn}")
                for x1, y1, x2, y2 in boxes:
                    self.assertGreaterEqual(x1, 0.0)
                    self.assertGreaterEqual(y1, 0.0)
                    self.assertLessEqual(x2, 1.0)
                    self.assertLessEqual(y2, 1.0)
                    self.assertLess(x1, x2)
                    self.assertLess(y1, y2)
                yolo = xyxy_to_yolo(boxes)
                self.assertEqual(len(yolo), len(boxes))
                self.assertTrue(all(b[0] == 0 for b in yolo))


if __name__ == "__main__":
    unittest.main()

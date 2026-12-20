#!/usr/bin/env python3
"""Unit tests for v25 native 384x640 dataset builder and distant-underpot augmentation."""
from __future__ import annotations

import random
import unittest

import numpy as np

from build_fire_dataset_v25_20261220 import (
    NEW9_V25_BOXES,
    V25_COCO_HARD_NEGS,
    V25_WIKI_HARD_NEGS,
    synthesize_distant_underpot_view,
    transform_boxes_rect384,
)


class V25PipelineTests(unittest.TestCase):
    def test_transform_boxes_rect384_preserves_16_9_top_alignment(self) -> None:
        # 1280x720 -> 640x360 at y=0..360 inside 640x384 canvas
        boxes = [(0, 0.5, 0.5, 0.2, 0.2)]
        out = transform_boxes_rect384(boxes, orig_w=1280, orig_h=720)
        self.assertEqual(len(out), 1)
        cls, cx, cy, bw, bh = out[0]
        self.assertEqual(cls, 0)
        self.assertAlmostEqual(cx, 0.5, places=4)
        self.assertAlmostEqual(cy, 180.0 / 384.0, places=4)
        self.assertAlmostEqual(bw, 0.2, places=4)
        self.assertAlmostEqual(bh, (0.2 * 360.0) / 384.0, places=4)

    def test_synthesize_distant_underpot_view_returns_valid_boxes(self) -> None:
        rng = random.Random(42)
        src = np.full((300, 400, 3), 80, dtype=np.uint8)
        bg = np.full((360, 640, 3), 40, dtype=np.uint8)
        out_img, out_boxes = synthesize_distant_underpot_view(
            src, [(0, 0.5, 0.7, 0.25, 0.2)], bg, rng, dim_violet=True
        )
        self.assertEqual(out_img.shape, (360, 640, 3))
        self.assertEqual(out_img.dtype, np.uint8)
        self.assertEqual(len(out_boxes), 1)
        _, cx, cy, bw, bh = out_boxes[0]
        self.assertTrue(0.0 < cx < 1.0 and 0.0 < cy < 1.0)
        self.assertTrue(0.0 < bw < 0.3 and 0.0 < bh < 0.3)

    def test_v25_curated_tables_valid(self) -> None:
        self.assertEqual(len(NEW9_V25_BOXES), 9)
        self.assertGreaterEqual(len(V25_WIKI_HARD_NEGS), 15)
        self.assertGreaterEqual(len(V25_COCO_HARD_NEGS), 15)
        for rel, boxes in NEW9_V25_BOXES.items():
            self.assertTrue(boxes, msg=f"empty boxes for {rel}")
            for x1, y1, x2, y2 in boxes:
                self.assertTrue(0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0)


if __name__ == "__main__":
    unittest.main()

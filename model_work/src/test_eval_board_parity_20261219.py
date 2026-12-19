#!/usr/bin/env python3
"""Unit tests for board-exact preprocessing, decoding, and AP/F1 evaluation."""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from eval_board_parity_20261219 import (
    compute_ap50,
    decode_fire_boxes,
    evaluate_at_threshold,
    preprocess_image,
    stratified_subset,
    zero_channel_max_abs,
)


class TestEvalBoardParity20261219(unittest.TestCase):
    def test_board_top_letterbox_exact_1280x720_2x2_average(self):
        # 1280x720 image with constant color (40, 80, 120) -> top 360 rows match color,
        # bottom 280 rows strictly 114 gray padding.
        arr = np.zeros((720, 1280, 3), dtype=np.uint8)
        arr[:, :, 0] = 40
        arr[:, :, 1] = 80
        arr[:, :, 2] = 120
        nchw, meta = preprocess_image(Image.fromarray(arr), size=640, mode="board_top")
        self.assertEqual(nchw.shape, (1, 3, 640, 640))
        self.assertEqual(nchw.dtype, np.uint8)
        self.assertEqual(meta["new_w"], 640)
        self.assertEqual(meta["new_h"], 360)
        self.assertEqual(meta["pad_x"], 0)
        self.assertEqual(meta["pad_y"], 0)
        self.assertAlmostEqual(meta["scale_x"], 0.5)
        self.assertAlmostEqual(meta["scale_y"], 0.5)
        self.assertTrue(np.all(nchw[0, 0, :360, :] == 40))
        self.assertTrue(np.all(nchw[0, 1, :360, :] == 80))
        self.assertTrue(np.all(nchw[0, 2, :360, :] == 120))
        self.assertTrue(np.all(nchw[0, :, 360:, :] == 114))

    def test_center_letterbox_padding(self):
        img = Image.new("RGB", (1280, 720), (10, 20, 30))
        nchw, meta = preprocess_image(img, size=640, mode="center")
        self.assertEqual(meta["pad_x"], 0)
        self.assertEqual(meta["pad_y"], 140)
        self.assertTrue(np.all(nchw[0, :, :140, :] == 114))
        self.assertTrue(np.all(nchw[0, :, 500:, :] == 114))
        self.assertTrue(np.all(nchw[0, 0, 140:500, :] == 10))

    def test_decode_vendor80_channel7_and_nms(self):
        raw = np.zeros((1, 84, 10), dtype=np.float32)
        # Box 0: high score at (cx=200, cy=100, w=40, h=20) in 640 space -> (360,180,440,220) in 1280x720
        raw[0, 0:4, 0] = [200.0, 100.0, 40.0, 20.0]
        raw[0, 7, 0] = 0.85
        # Box 1: heavily overlapping duplicate with lower score -> should be suppressed by NMS 0.6
        raw[0, 0:4, 1] = [201.0, 100.0, 40.0, 20.0]
        raw[0, 7, 1] = 0.70
        # Box 2: non-overlapping box in channel 7 -> kept
        raw[0, 0:4, 2] = [500.0, 200.0, 60.0, 40.0]
        raw[0, 7, 2] = 0.40
        # Box 3: score only in non-fire channel 5 -> ignored
        raw[0, 0:4, 3] = [100.0, 100.0, 20.0, 20.0]
        raw[0, 5, 3] = 0.99

        meta = {
            "orig_w": 1280,
            "orig_h": 720,
            "scale_x": 0.5,
            "scale_y": 0.5,
            "pad_x": 0,
            "pad_y": 0,
        }
        boxes = decode_fire_boxes(raw, meta, conf_thres=0.25, iou_thres=0.6)
        self.assertEqual(len(boxes), 2)
        self.assertAlmostEqual(boxes[0]["x1"], 360.0)
        self.assertAlmostEqual(boxes[0]["y1"], 180.0)
        self.assertAlmostEqual(boxes[0]["x2"], 440.0)
        self.assertAlmostEqual(boxes[0]["y2"], 220.0)
        self.assertAlmostEqual(boxes[0]["score"], 0.85, places=5)
        self.assertAlmostEqual(boxes[1]["score"], 0.40, places=5)
        self.assertAlmostEqual(zero_channel_max_abs(raw), 0.99, places=5)

    def test_ap50_and_threshold_metrics(self):
        items = [
            {"id": "img1", "source": "kitchen", "gt_xyxy": [[10.0, 10.0, 50.0, 50.0]]},
            {"id": "img2", "source": "nofire", "gt_xyxy": []},
        ]
        preds = {
            "img1": [{"x1": 10.0, "y1": 10.0, "x2": 50.0, "y2": 50.0, "score": 0.9}],
            "img2": [{"x1": 5.0, "y1": 5.0, "x2": 20.0, "y2": 20.0, "score": 0.3}],
        }
        self.assertAlmostEqual(compute_ap50(items, preds), 1.0, places=6)
        m25 = evaluate_at_threshold(items, preds, conf_thres=0.25)
        self.assertEqual((m25["tp"], m25["fp"], m25["fn"]), (1, 1, 0))
        self.assertEqual(m25["empty_fp_images"], 1)
        m40 = evaluate_at_threshold(items, preds, conf_thres=0.40)
        self.assertEqual((m40["tp"], m40["fp"], m40["fn"]), (1, 0, 0))
        self.assertEqual(m40["empty_fp_images"], 0)
        self.assertAlmostEqual(m40["f1"], 1.0, places=6)

    def test_stratified_subset_preserves_sources(self):
        items = [{"id": f"a{i}", "source": "a", "gt_xyxy": []} for i in range(60)]
        items += [{"id": f"b{i}", "source": "b", "gt_xyxy": []} for i in range(40)]
        sub = stratified_subset(items, 20)
        self.assertEqual(len(sub), 20)
        a_cnt = sum(1 for x in sub if x["source"] == "a")
        b_cnt = sum(1 for x in sub if x["source"] == "b")
        self.assertEqual(a_cnt, 12)
        self.assertEqual(b_cnt, 8)


if __name__ == "__main__":
    unittest.main()

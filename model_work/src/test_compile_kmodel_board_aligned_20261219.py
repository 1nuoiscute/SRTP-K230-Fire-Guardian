#!/usr/bin/env python3
"""Unit tests for stratified calibration selection and board-aligned tensor builder."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from compile_kmodel_board_aligned_20261219 import (
    build_calibration_tensors,
    select_stratified_calibration_images,
)


class TestCompileKmodelBoardAligned20261219(unittest.TestCase):
    def test_stratified_selection_covers_all_sources_deterministically(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for src, n in (("generic_fire", 50), ("ks_flame", 20), ("commons_blue", 5), ("nofire_indoor", 25)):
                for i in range(n):
                    p = root / f"{src}__{i:03d}.jpg"
                    p.write_bytes(b"fake")
                    paths.append(p)
            c1 = select_stratified_calibration_images(paths, count=20, seed=42)
            c2 = select_stratified_calibration_images(paths, count=20, seed=42)
            self.assertEqual(len(c1), 20)
            self.assertEqual(c1, c2)
            sources = {item["source"] for item in c1}
            self.assertEqual(sources, {"generic_fire", "ks_flame", "commons_blue", "nofire_indoor"})

    def test_calibration_tensors_use_board_top_114_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ks_flame__001.jpg"
            Image.new("RGB", (1280, 720), (30, 60, 90)).save(p, format="PNG")
            tensors = build_calibration_tensors([{"path": str(p), "name": p.name, "source": "ks_flame"}], size=640)
            self.assertEqual(len(tensors), 1)
            arr = tensors[0][0]
            self.assertEqual(arr.shape, (1, 3, 640, 640))
            self.assertEqual(arr.dtype, np.uint8)
            self.assertTrue(np.all(arr[0, :, 360:, :] == 114))
            self.assertTrue(np.all(arr[0, 0, :360, :] == 30))


if __name__ == "__main__":
    unittest.main()

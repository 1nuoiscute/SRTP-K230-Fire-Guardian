#!/usr/bin/env python3
"""Unit tests for v23 dual-class label remapping and vendor80 dual channel adapter."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from build_fire_smoke_dataset_v23_20261219 import remap_dfire_dual_label, transform_boxes_board_top
from export_vendor80_dual_20261219 import FIRE_OUT_CH, SMOKE_OUT_CH, adapt_dual_to_vendor80, dual_zero_channels_max_abs


class TestV23DualPipeline(unittest.TestCase):
    def test_remap_dfire_inverts_fire_and_smoke(self) -> None:
        raw = "0 0.5 0.5 0.2 0.3\n1 0.25 0.75 0.1 0.1\n"
        out = remap_dfire_dual_label(raw)
        self.assertEqual(len(out), 2)
        # D-Fire 0=smoke -> our 1=smoke; D-Fire 1=fire -> our 0=fire
        self.assertEqual(out[0][0], 1)
        self.assertEqual(out[1][0], 0)

    def test_board_top_box_transform_preserves_class_id(self) -> None:
        boxes = [(0, 0.5, 0.5, 0.2, 0.4), (1, 0.5, 0.5, 0.4, 0.4)]
        bt = transform_boxes_board_top(boxes, orig_w=1280, orig_h=720, size=640)
        self.assertEqual([b[0] for b in bt], [0, 1])
        # y centered at 0.5 of 360px -> 180/640 = 0.28125
        self.assertAlmostEqual(bt[0][2], 180.0 / 640.0, places=5)
        self.assertAlmostEqual(bt[1][4], (0.4 * 360.0) / 640.0, places=5)

    def test_adapt_dual_to_vendor80_maps_ch7_fire_ch8_smoke_and_zeros_78(self) -> None:
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "dual.onnx"
            dst = Path(td) / "v80.onnx"
            inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 6, 10])
            out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 6, 10])
            node = helper.make_node("Identity", ["x"], ["y"])
            graph = helper.make_graph([node], "g", [inp], [out])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
            onnx.save(model, str(src))

            info = adapt_dual_to_vendor80(src, dst, overwrite=True)
            self.assertEqual(info["output_dims"], [1, 84, 10])
            sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
            x = np.arange(60, dtype=np.float32).reshape(1, 6, 10)
            y = np.asarray(sess.run(None, {"x": x})[0], dtype=np.float32)
            self.assertEqual(y.shape, (1, 84, 10))
            np.testing.assert_allclose(y[:, 0:4, :], x[:, 0:4, :])
            np.testing.assert_allclose(y[:, FIRE_OUT_CH, :], x[:, 4, :])
            np.testing.assert_allclose(y[:, SMOKE_OUT_CH, :], x[:, 5, :])
            self.assertEqual(dual_zero_channels_max_abs(y), 0.0)


if __name__ == "__main__":
    unittest.main()

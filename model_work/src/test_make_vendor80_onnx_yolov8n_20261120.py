#!/usr/bin/env python3
"""Unit tests for the single-class YOLOv8n -> vendor-80 ONNX adapter.

Run from model_work/src:
    python -m unittest -v test_make_vendor80_onnx_yolov8n_20261120

The tests use small synthetic ONNX graphs (constant outputs) so they do not
depend on trained weights, GPU, nncase, or the development board.
"""

from __future__ import annotations

import hashlib
import unittest
import uuid
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import onnxruntime as ort

import make_vendor80_onnx_yolov8n_20261120 as adapter


def _make_synthetic_model(
    side: int,
    *,
    input_shape: list[object] | None = None,
    output_channels: int = 5,
    rows: int | None = None,
) -> tuple[onnx.ModelProto, np.ndarray]:
    """Build a model whose single output is a deterministic constant tensor.

    The Constant output makes the mapping check exact: channel values encode
    their source channel index, and the adapter must preserve boxes, move the
    single class channel into vendor class slot 3, and zero-fill the rest.
    """
    if rows is None:
        rows = adapter.expected_rows(side)
    if input_shape is None:
        input_shape = [1, 3, side, side]

    values = np.arange(output_channels * rows, dtype=np.float32).reshape(
        1, output_channels, rows
    )
    constant = helper.make_node(
        "Constant",
        [],
        ["output0"],
        name="SyntheticOutput",
        value=numpy_helper.from_array(values),
    )
    graph = helper.make_graph(
        [constant],
        "synthetic_single_class",
        [
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, input_shape
            )
        ],
        [
            helper.make_tensor_value_info(
                "output0", TensorProto.FLOAT, [1, output_channels, rows]
            )
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    model.producer_name = "unit-test"
    onnx.checker.check_model(model)
    return model, values


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _test_paths(suffix: str = "") -> tuple[Path, Path]:
    """Return unique paths in the existing model_work/out directory.

    The DSH Windows sandbox rejects Python-created temporary subdirectories, so
    tests create uniquely named files directly in the existing output folder
    and remove only those files afterwards.
    """
    root = Path(__file__).resolve().parents[1] / "out"
    if not root.is_dir():
        raise unittest.SkipTest(f"missing test output directory: {root}")
    stem = f"_vendor80_test_{uuid.uuid4().hex}{suffix}"
    return root / f"{stem}_source.onnx", root / f"{stem}_vendor80.onnx"


class ExpectedRowsTests(unittest.TestCase):
    def test_expected_rows_formula_for_supported_sides(self) -> None:
        self.assertEqual(adapter.expected_rows(320), 2100)
        self.assertEqual(adapter.expected_rows(480), 4725)
        self.assertEqual(adapter.expected_rows(640), 8400)

    def test_validate_accepts_all_supported_sides(self) -> None:
        for side in (320, 480, 640):
            with self.subTest(side=side):
                model, _ = _make_synthetic_model(side)
                self.assertEqual(
                    adapter.validate_io(model), (side, adapter.expected_rows(side))
                )


class MappingTests(unittest.TestCase):
    def test_fire_moves_to_output_channel_7_class_slot_3(self) -> None:
        side = 320
        rows = adapter.expected_rows(side)
        model, values = _make_synthetic_model(side)
        source_path, output_path = _test_paths()
        try:
            onnx.save(model, source_path)
            source_hash_before = _sha256(source_path)
            source_size_before = source_path.stat().st_size

            summary = adapter.convert_file(source_path, output_path)

            self.assertEqual(summary["side"], side)
            self.assertEqual(summary["rows"], rows)
            self.assertEqual(summary["output_shape"], [1, 84, rows])
            self.assertEqual(summary["fire_output_channel"], 7)
            self.assertEqual(summary["zero_class_channels"], 79)
            self.assertEqual(source_path.stat().st_size, source_size_before)
            self.assertEqual(_sha256(source_path), source_hash_before)

            converted = onnx.load(output_path)
            onnx.checker.check_model(converted)
            self.assertEqual(
                [d.dim_value for d in converted.graph.output[0].type.tensor_type.shape.dim],
                [1, 84, rows],
            )
            op_types = {node.op_type for node in converted.graph.node}
            self.assertTrue({"Slice", "Concat", "Constant"}.issubset(op_types))

            session = ort.InferenceSession(
                str(output_path), providers=["CPUExecutionProvider"]
            )
            output = session.run(
                None,
                {
                    "images": np.zeros(
                        (1, 3, side, side), dtype=np.float32
                    )
                },
            )[0]
            self.assertEqual(output.shape, (1, 84, rows))

            expected = np.zeros((1, 84, rows), dtype=np.float32)
            expected[:, 0:4, :] = values[:, 0:4, :]
            expected[:, 7, :] = values[:, 4, :]
            np.testing.assert_array_equal(output, expected)

            # Explicit channel checks: 0-3 boxes, 4-6 zero (class slots 0-2),
            # 7 fire (class slot 3), 8-83 zero (class slots 4-79).
            np.testing.assert_array_equal(output[:, 0:4, :], values[:, 0:4, :])
            np.testing.assert_array_equal(output[:, 7, :], values[:, 4, :])
            self.assertEqual(int(np.count_nonzero(output[:, 4:7, :])), 0)
            self.assertEqual(int(np.count_nonzero(output[:, 8:, :])), 0)
        finally:
            for path in (source_path, output_path):
                path.unlink(missing_ok=True)


class RejectionTests(unittest.TestCase):
    def test_rejects_unsupported_or_non_square_input(self) -> None:
        cases = [
            _make_synthetic_model(416)[0],
            _make_synthetic_model(320, input_shape=[1, 3, 320, 480])[0],
            _make_synthetic_model(320, input_shape=[1, 4, 320, 320])[0],
            _make_synthetic_model(
                320, input_shape=[1, 3, "height", "width"]
            )[0],
        ]
        for model in cases:
            with self.subTest(input_shape=[d.dim_value or d.dim_param for d in model.graph.input[0].type.tensor_type.shape.dim]):
                with self.assertRaises(ValueError):
                    adapter.validate_io(model)

    def test_rejects_wrong_output_channels_or_rows(self) -> None:
        width_model, _ = _make_synthetic_model(320, output_channels=6)
        rows_model, _ = _make_synthetic_model(320, rows=2099)
        for model in (width_model, rows_model):
            with self.assertRaises(ValueError):
                adapter.validate_io(model)

    def test_rejects_multiple_outputs(self) -> None:
        model, values = _make_synthetic_model(320)
        model.graph.output.append(
            helper.make_tensor_value_info(
                "extra", TensorProto.FLOAT, [1, 5, 2100]
            )
        )
        with self.assertRaises(ValueError):
            adapter.validate_io(model)

    def test_refuses_to_overwrite_input_or_existing_output(self) -> None:
        model, _ = _make_synthetic_model(320)
        source_path, existing_path = _test_paths("_existing")
        try:
            onnx.save(model, source_path)
            existing_path.write_bytes(b"do-not-touch")
            source_hash = _sha256(source_path)

            with self.assertRaises(ValueError):
                adapter.convert_file(source_path, source_path)
            with self.assertRaises(FileExistsError):
                adapter.convert_file(source_path, existing_path)
            self.assertEqual(existing_path.read_bytes(), b"do-not-touch")
            self.assertEqual(_sha256(source_path), source_hash)

            adapter.convert_file(source_path, existing_path, overwrite=True)
            self.assertGreater(existing_path.stat().st_size, 0)
            self.assertEqual(_sha256(source_path), source_hash)
        finally:
            for path in (source_path, existing_path):
                path.unlink(missing_ok=True)


class CliTests(unittest.TestCase):
    def test_module_entry_point_help_does_not_require_nncase(self) -> None:
        # The module must be importable without nncase; only the optional
        # compile script needs nncase.  argparse help exits through SystemExit.
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-B", "-c", "import make_vendor80_onnx_yolov8n_20261120; print('ok')"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)


if __name__ == "__main__":
    unittest.main()

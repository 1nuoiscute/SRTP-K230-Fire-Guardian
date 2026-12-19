#!/usr/bin/env python3
"""Adapt a single-class YOLOv8n ONNX export to the vendor ob_det.elf interface.

The deployed vendor ``ob_det.elf`` is an 80-class COCO YOLOv8 detector.  Its
output tensor is ``[1, 84, N]`` (4 box channels + 80 class channels), while a
single-class YOLOv8n export is ``[1, 5, N]`` (4 box channels + 1 class channel).
This script adds a deterministic output adapter that keeps the boxes, puts the
single ``fire`` score into COCO class slot 3 (the ``motorcycle`` slot used by
the historical adapter), and zero-fills the other 79 class channels.

The adapter is built only from ONNX ``Slice``, ``Concat`` and ``Constant``
nodes.  The original model graph is copied, never modified in place, and the
input ONNX file is never overwritten.

Usage:
    python make_vendor80_onnx_yolov8n_20261120.py INPUT.onnx OUTPUT.onnx

The input must have a static ``[1, 3, S, S]`` image input with S in
{320, 480, 640}, and one float output ``[1, 5, N]`` where
N = (S/8)^2 + (S/16)^2 + (S/32)^2.

This script validates tensor shapes only.  It cannot prove that the source
model is semantically trained for the single ``fire`` class; that must be
checked from the training/export lineage.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ALLOWED_SIDES = (320, 480, 640)
FIRE_CLASS_SLOT = 3  # 0-based COCO slot: motorcycle in the unpatched vendor ELF
VENDOR_CLASS_COUNT = 80
VENDOR_CHANNEL_COUNT = 4 + VENDOR_CLASS_COUNT  # 84
SOURCE_CHANNEL_COUNT = 5  # 4 boxes + 1 class


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def expected_rows(side: int) -> int:
    """Return the YOLOv8 detection grid size N for a square input side."""
    return sum((side // stride) ** 2 for stride in (8, 16, 32))


def _static_dims(value_info: onnx.ValueInfoProto, role: str) -> list[int]:
    shape = value_info.type.tensor_type.shape
    if not shape.dim:
        raise ValueError(f"{role} has no tensor shape")
    dims: list[int] = []
    for index, dim in enumerate(shape.dim):
        if not dim.HasField("dim_value") or dim.dim_value <= 0:
            raise ValueError(
                f"{role} must have static positive dimensions; "
                f"dimension {index} is not a static positive integer"
            )
        dims.append(int(dim.dim_value))
    return dims


def _check_float(value_info: onnx.ValueInfoProto, role: str) -> None:
    if value_info.type.tensor_type.elem_type != TensorProto.FLOAT:
        raise ValueError(f"{role} must be float32 (TensorProto.FLOAT)")


def validate_io(model: onnx.ModelProto) -> tuple[int, int]:
    """Validate the single-class YOLOv8n interface; return (side, rows)."""
    if len(model.graph.input) != 1:
        raise ValueError(
            f"Expected exactly one model input, found {len(model.graph.input)}"
        )
    if len(model.graph.output) != 1:
        raise ValueError(
            f"Expected exactly one model output, found {len(model.graph.output)}"
        )

    input_info = model.graph.input[0]
    output_info = model.graph.output[0]
    _check_float(input_info, "model input")
    _check_float(output_info, "model output")

    input_shape = _static_dims(input_info, "model input")
    output_shape = _static_dims(output_info, "model output")

    if len(input_shape) != 4 or input_shape[0] != 1 or input_shape[1] != 3:
        raise ValueError(
            f"Unsupported input shape {input_shape}; expected [1, 3, S, S]"
        )
    if input_shape[2] != input_shape[3]:
        raise ValueError(
            f"Input must be square, got {input_shape[2]}x{input_shape[3]}"
        )
    side = input_shape[2]
    if side not in ALLOWED_SIDES:
        raise ValueError(
            f"Unsupported input side {side}; allowed values are {ALLOWED_SIDES}"
        )

    rows = expected_rows(side)
    if (
        len(output_shape) != 3
        or output_shape[0] != 1
        or output_shape[1] != SOURCE_CHANNEL_COUNT
        or output_shape[2] != rows
    ):
        raise ValueError(
            f"Unsupported output shape {output_shape}; expected "
            f"[1, {SOURCE_CHANNEL_COUNT}, {rows}] for a single-class YOLOv8n "
            f"export at {side}x{side}"
        )
    return side, rows


def _constant_node(name: str, array: np.ndarray) -> onnx.NodeProto:
    return helper.make_node(
        "Constant",
        [],
        [name],
        name=f"Constant_{name}",
        value=numpy_helper.from_array(array),
    )


def _slice_node(
    name: str, source: str, start: int, end: int
) -> list[onnx.NodeProto]:
    """Build Slice(source, starts=[start], ends=[end], axes=[1], steps=[1])."""
    values = {
        "starts": np.asarray([start], dtype=np.int64),
        "ends": np.asarray([end], dtype=np.int64),
        "axes": np.asarray([1], dtype=np.int64),
        "steps": np.asarray([1], dtype=np.int64),
    }
    nodes = [
        _constant_node(f"{name}_{key}", array)
        for key, array in values.items()
    ]
    nodes.append(
        helper.make_node(
            "Slice",
            [
                source,
                f"{name}_starts",
                f"{name}_ends",
                f"{name}_axes",
                f"{name}_steps",
            ],
            [f"{name}_out"],
            name=f"Slice_{name}",
        )
    )
    return nodes


def build_vendor80_model(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int, int]:
    """Return a copy of *model* with an appended [1, 84, N] output adapter."""
    side, rows = validate_io(model)

    opsets = [opset.version for opset in model.opset_import if opset.domain in ("", "ai.onnx")]
    if not opsets or max(opsets) < 10:
        raise ValueError(
            "The ONNX model must use opset >= 10 so Slice can take tensor inputs"
        )

    adapted = onnx.ModelProto()
    adapted.CopyFrom(model)
    source = adapted.graph.output[0].name

    # The 80-class part is class channels 0..79.  Slot 3 carries fire; all
    # other class channels must be exactly zero.  In the full [1, 84, N]
    # tensor, class k is channel 4 + k, so fire lands on channel 7.
    zero_head = np.zeros((1, FIRE_CLASS_SLOT, rows), dtype=np.float32)
    zero_tail_channels = VENDOR_CLASS_COUNT - FIRE_CLASS_SLOT - 1  # 76
    zero_tail = np.zeros((1, zero_tail_channels, rows), dtype=np.float32)

    adapted.graph.node.extend(_slice_node("boxes", source, 0, 4))
    adapted.graph.node.extend(_slice_node("fire", source, 4, 5))
    adapted.graph.node.append(_constant_node("zero_class_0_2", zero_head))
    adapted.graph.node.append(_constant_node("zero_class_4_79", zero_tail))

    adapted.graph.node.append(
        helper.make_node(
            "Concat",
            [
                "boxes_out",
                "zero_class_0_2",
                "fire_out",
                "zero_class_4_79",
            ],
            ["vendor_output0"],
            name="Concat_vendor80",
            axis=1,
        )
    )

    del adapted.graph.output[:]
    adapted.graph.output.append(
        helper.make_tensor_value_info(
            "vendor_output0", TensorProto.FLOAT, [1, VENDOR_CHANNEL_COUNT, rows]
        )
    )

    adapted = onnx.shape_inference.infer_shapes(adapted)
    onnx.checker.check_model(adapted)
    return adapted, side, rows


def _same_path(first: Path, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)
    except OSError:
        return first.resolve() == second.resolve()


def convert_file(
    input_path: Path,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> dict[str, object]:
    """Convert one ONNX file and return a small JSON-serialisable summary."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input ONNX not found: {input_path}")
    if _same_path(input_path, output_path):
        raise ValueError("Output path must differ from the input path")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (refusing to overwrite): {output_path}")

    input_hash_before = sha256_file(input_path)
    model = onnx.load(input_path)
    adapted, side, rows = build_vendor80_model(model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(adapted, output_path)

    input_hash_after = sha256_file(input_path)
    if input_hash_after != input_hash_before:
        raise RuntimeError("Input ONNX changed during conversion; refusing to report success")

    summary: dict[str, object] = {
        "input": str(input_path),
        "input_sha256": input_hash_before,
        "input_size": input_path.stat().st_size,
        "side": side,
        "rows": rows,
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "output_size": output_path.stat().st_size,
        "output_shape": [1, VENDOR_CHANNEL_COUNT, rows],
        "fire_output_channel": 4 + FIRE_CLASS_SLOT,
        "zero_class_channels": VENDOR_CLASS_COUNT - 1,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append a [1,84,N] vendor ob_det.elf output adapter to a "
        "single-class YOLOv8n ONNX model."
    )
    parser.add_argument("input", type=Path, help="single-class YOLOv8n ONNX file")
    parser.add_argument("output", type=Path, help="new vendor-80 ONNX file")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing output file (never the input)",
    )
    args = parser.parse_args()

    summary = convert_file(args.input, args.output, overwrite=args.overwrite)
    for key in (
        "input",
        "input_sha256",
        "input_size",
        "side",
        "rows",
        "output",
        "output_sha256",
        "output_size",
        "output_shape",
        "fire_output_channel",
        "zero_class_channels",
    ):
        print(f"{key}={summary[key]}")


if __name__ == "__main__":
    main()

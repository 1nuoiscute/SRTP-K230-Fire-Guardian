#!/usr/bin/env python3
"""Export trained single-class YOLOv8n weights to static ONNX and verify parity.

The exported ONNX models keep the Ultralytics raw detection head output
[1, 5, N] (4 box channels + one fire class).  A separate vendor adapter script
maps that to the old 80-class ELF interface [1, 84, N].

Parity is checked both on raw tensors and after Ultralytics NMS on real
development images.  This script does not overwrite any existing ONNX file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

ROOT = Path(__file__).resolve().parents[2]
IMG_SIZE = 640


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def letterbox(image: np.ndarray, size: int) -> torch.Tensor:
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_w, new_h = round(width * ratio), round(height * ratio)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    return tensor


def compare_outputs(torch_raw: np.ndarray, onnx_raw: np.ndarray, expected_rows: int):
    if torch_raw.shape != (1, 5, expected_rows) or onnx_raw.shape != (1, 5, expected_rows):
        raise ValueError(f"Unexpected raw shapes: {torch_raw.shape} vs {onnx_raw.shape}")
    raw_diff = float(np.max(np.abs(torch_raw - onnx_raw)))
    torch_boxes = non_max_suppression(torch.from_numpy(torch_raw), conf_thres=0.25, iou_thres=0.6, max_det=300)[0]
    onnx_boxes = non_max_suppression(torch.from_numpy(onnx_raw), conf_thres=0.25, iou_thres=0.6, max_det=300)[0]
    if torch_boxes is None or onnx_boxes is None:
        return dict(raw_max_abs_diff=raw_diff, torch_boxes=0, onnx_boxes=0, box_count_equal=False)
    torch_boxes = torch_boxes.cpu().numpy()
    onnx_boxes = onnx_boxes.cpu().numpy()
    if len(torch_boxes) != len(onnx_boxes):
        return dict(raw_max_abs_diff=raw_diff, torch_boxes=len(torch_boxes),
                    onnx_boxes=len(onnx_boxes), box_count_equal=False)
    if len(torch_boxes) == 0:
        return dict(raw_max_abs_diff=raw_diff, torch_boxes=0, onnx_boxes=0, box_count_equal=True,
                    max_coord_diff=0.0, max_conf_diff=0.0)
    # Sort by confidence and compare in order; outputs are deterministic.
    torch_boxes = torch_boxes[np.argsort(-torch_boxes[:, 4])]
    onnx_boxes = onnx_boxes[np.argsort(-onnx_boxes[:, 4])]
    return dict(
        raw_max_abs_diff=raw_diff,
        torch_boxes=int(len(torch_boxes)),
        onnx_boxes=int(len(onnx_boxes)),
        box_count_equal=True,
        max_coord_diff=float(np.max(np.abs(torch_boxes[:, :4] - onnx_boxes[:, :4]))),
        max_conf_diff=float(np.max(np.abs(torch_boxes[:, 4] - onnx_boxes[:, 4]))),
        max_class_diff=float(np.max(np.abs(torch_boxes[:, 5] - onnx_boxes[:, 5]))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parity-image", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Existing output directory; never overwrite")
    args.out.mkdir(parents=True)
    image = cv2.imread(str(args.parity_image))
    if image is None:
        raise ValueError("Parity image decode failed")
    input_tensor = letterbox(image, IMG_SIZE)
    report = {
        "role": "YOLOv8n static ONNX export and PyTorch/ONNX parity",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "training": str(args.training.resolve()),
        "parity_image": str(args.parity_image.resolve()),
        "parity_image_sha256": sha256(args.parity_image),
        "models": {},
        "environment": {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "cuda": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    for name in ("best", "last"):
        weight = args.training / "native/weights" / f"{name}.pt"
        if not weight.is_file():
            raise ValueError(f"Missing weight: {weight}")
        model = YOLO(str(weight))
        if model.names != {0: "fire"}:
            raise ValueError(f"Not a single-class fire model: {model.names}")
        model.model.eval()
        entry = {"weight_sha256": sha256(weight), "sizes": {}}
        for size in (320, 480, 640):
            size_tensor = letterbox(image, size)
            with torch.no_grad():
                torch_out = model.model(size_tensor)
            torch_raw = (torch_out[0] if isinstance(torch_out, (tuple, list)) else torch_out).cpu().numpy()
            export_path = Path(model.export(format="onnx", imgsz=size, opset=12,
                                           simplify=False, dynamic=False, batch=1,
                                           device="cpu"))
            destination = args.out / f"yolov8n_fire_{name}_{size}.onnx"
            if destination.exists():
                raise ValueError(f"Refusing to overwrite {destination}")
            shutil.copyfile(export_path, destination)
            onnx_model = onnx.load(destination)
            input_shape = [d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim]
            output_shape = [d.dim_value for d in onnx_model.graph.output[0].type.tensor_type.shape.dim]
            rows = sum((size // stride) ** 2 for stride in (8, 16, 32))
            if input_shape != [1, 3, size, size] or output_shape != [1, 5, rows]:
                raise ValueError(f"Unexpected ONNX shapes for {name}@{size}: {input_shape} -> {output_shape}")
            session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
            onnx_raw = session.run(None, {session.get_inputs()[0].name: size_tensor.numpy()})[0]
            parity = compare_outputs(torch_raw, onnx_raw, rows)
            entry["sizes"][str(size)] = dict(
                onnx=str(destination.resolve()), onnx_sha256=sha256(destination),
                bytes=destination.stat().st_size, input_shape=input_shape,
                output_shape=output_shape, parity=parity,
            )
            print(f"{name}@{size}: {parity}", flush=True)
        report["models"][name] = entry
    report["all_parity_pass"] = all(
        size["parity"]["raw_max_abs_diff"] <= 5e-3
        and size["parity"]["box_count_equal"]
        and size["parity"].get("max_coord_diff", 0.0) <= 0.05
        and size["parity"].get("max_conf_diff", 0.0) <= 1e-4
        for model in report["models"].values() for size in model["sizes"].values()
    )
    (args.out / "onnx_export.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("ONNX export complete", flush=True)


if __name__ == "__main__":
    main()

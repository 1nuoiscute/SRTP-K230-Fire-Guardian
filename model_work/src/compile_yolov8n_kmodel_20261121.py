#!/usr/bin/env python3
"""Offline KModel compilation for the final YOLOv8n fire model (no board access).

Run inside the already-provisioned WSL nncase 2.9 environment:
  wsl -d Ubuntu-22.04 -- bash /mnt/d/SRTP_Deploy_20261120/run_env.sh \
    /mnt/c/Users/ASUS/Documents/ChatGPT/SRTP/model_work/src/compile_yolov8n_kmodel_20261121.py

Compiles the vendor80-adapted ONNX (fire in class slot 3, output [1,84,N])
for 320/480/640 and checks each KModel numerically against ONNX Runtime on a
small calibration subset.  It does not connect to, flash, or modify a board.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import nncase
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path("/mnt/c/Users/ASUS/Documents/ChatGPT/SRTP")
DEPLOY = ROOT / "model_work/deploy/yolov8n_fire_20261120"
ONNX_DIR = DEPLOY / "vendor80"
OUT = DEPLOY / "kmodel"
TRAIN_IMAGES = Path("/mnt/d/SRTP_Datasets/fire_kitchen_source_v20_20261003/images/train")
SIZES = (320, 480, 640)
CALIBRATION_COUNT = 100


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in TRAIN_IMAGES.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})[:CALIBRATION_COUNT]
    if len(images) != CALIBRATION_COUNT:
        raise SystemExit(f"not enough calibration images: {len(images)}")
    calibration = []
    for path in images:
        calibration.append({"path": str(path), "sha256": sha256(path)})
    (OUT / "calibration_manifest.json").write_text(
        json.dumps({"role": "v20 approved training images only", "count": len(calibration),
                    "images": calibration}, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    def samples_for(size):
        result = []
        for item in calibration:
            image = Image.open(item["path"]).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.uint8).transpose(2, 0, 1)[None, ...].copy()
            result.append([array])
        return result

    report = {"role": "offline KModel compilation for final YOLOv8n fire model",
              "nncase": getattr(nncase, "__version__", "2.9.0"),
              "nncase_module": nncase.__file__, "calibration_count": len(calibration),
              "board_accessed": False, "models": {}}
    for size in SIZES:
        source = ONNX_DIR / f"yolov8n_fire_best_{size}_vendor80.onnx"
        if not source.is_file():
            raise SystemExit(f"missing adapted ONNX: {source}")
        samples = samples_for(size)
        print(f"COMPILE_START size={size} samples={len(samples)} source={source.name}", flush=True)
        options = nncase.CompileOptions()
        options.target = "k230"
        options.preprocess = True
        options.input_shape = [1, 3, size, size]
        options.input_type = "uint8"
        options.input_range = [0, 1]
        options.mean = [0, 0, 0]
        options.std = [1, 1, 1]
        options.swapRB = False
        options.input_layout = "NCHW"
        options.quant_type = "uint8"
        compiler = nncase.Compiler(options)
        compiler.import_onnx(source.read_bytes(), nncase.ImportOptions())
        ptq = nncase.PTQTensorOptions()
        ptq.samples_count = len(samples)
        ptq.set_tensor_data(samples)
        compiler.use_ptq(ptq)
        started = time.monotonic()
        compiler.compile()
        payload = compiler.gencode_tobytes()
        target = OUT / f"yolov8n_fire_best_{size}_vendor80.kmodel"
        target.write_bytes(payload)
        compile_seconds = time.monotonic() - started
        # Numerical smoke: ONNX vs KModel simulator on three calibration images.
        session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
        simulator = nncase.Simulator()
        simulator.load_model(payload)
        checks = []
        for item, sample in list(zip(calibration, samples))[::max(1, len(samples) // 3)][:3]:
            x = sample[0]
            onnx_out = session.run(None, {session.get_inputs()[0].name: x.astype(np.float32) / 255.0})[0]
            simulator.set_input_tensor(0, nncase.RuntimeTensor.from_numpy(x))
            simulator.run()
            kmodel_out = simulator.get_output_tensor(0).to_numpy()
            if kmodel_out.shape != onnx_out.shape:
                raise RuntimeError(f"shape mismatch {kmodel_out.shape} vs {onnx_out.shape}")
            zero_channels = [i for i in range(4, 84) if i != 7]
            checks.append({
                "image": item["path"],
                "image_sha256": item["sha256"],
                "fire_max_abs_diff": float(np.max(np.abs(onnx_out[0, 7] - kmodel_out[0, 7]))),
                "zero_channels_max_abs": float(np.max(np.abs(kmodel_out[0, zero_channels]))),
                "onnx_max_fire": float(onnx_out[0, 7].max()),
                "kmodel_max_fire": float(kmodel_out[0, 7].max()),
            })
        report["models"][str(size)] = {
            "source_onnx": str(source), "source_onnx_sha256": sha256(source),
            "kmodel": str(target), "kmodel_sha256": sha256(target), "bytes": len(payload),
            "compile_seconds": compile_seconds, "input_shape": [1, 3, size, size],
            "output_shape": [1, 84, sum((size // s) ** 2 for s in (8, 16, 32))],
            "fire_output_channel": 7, "zero_class_channels": 79,
            "checks": checks,
        }
        print(f"COMPILE_DONE size={size} bytes={len(payload)} seconds={compile_seconds:.1f}", flush=True)
    (OUT / "kmodel_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("ALL_KMODELS_DONE", flush=True)


if __name__ == "__main__":
    main()

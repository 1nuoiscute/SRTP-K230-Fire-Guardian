#!/usr/bin/env python3
"""Assemble the offline YOLOv8n fire deployment package (no board writes)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import make_vendor80_onnx_yolov8n_20261120 as adapter


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Existing output directory; never overwrite")
    args.out.mkdir(parents=True)
    (args.out / "weights").mkdir()
    (args.out / "onnx").mkdir()
    (args.out / "vendor80").mkdir()
    (args.out / "kmodel").mkdir()
    export = json.loads((args.onnx / "onnx_export.json").read_text(encoding="utf8"))
    manifest = {"role": "YOLOv8n single-class fire offline deployment package",
                "board_touched": False, "kmodel_generated": False,
                "kmodel_reason": "nncase 2.9.0 / K230 SDK not installed on this machine; see YOLOV8N_DEPLOY_COMPAT_20261120.md",
                "weights": {}, "onnx": {}, "vendor80": {}}
    for name in ("best", "last"):
        source = args.training / "native/weights" / f"{name}.pt"
        target = args.out / "weights" / f"yolov8n_fire_{name}.pt"
        shutil.copyfile(source, target)
        manifest["weights"][f"yolov8n_fire_{name}.pt"] = {"path": str(target.resolve()), "sha256": sha256(target), "bytes": target.stat().st_size}
    for name, model in export["models"].items():
        for size, entry in model["sizes"].items():
            source = Path(entry["onnx"])
            target = args.out / "onnx" / source.name
            shutil.copyfile(source, target)
            manifest["onnx"][target.name] = {"path": str(target.resolve()), "sha256": sha256(target), "bytes": target.stat().st_size}
            vendor_target = args.out / "vendor80" / (source.stem + "_vendor80.onnx")
            summary = adapter.convert_file(source, vendor_target)
            manifest["vendor80"][vendor_target.name] = {
                "path": str(vendor_target.resolve()), "sha256": summary["output_sha256"].lower(),
                "bytes": vendor_target.stat().st_size, "output_shape": summary["output_shape"],
                "fire_output_channel": summary["fire_output_channel"],
            }
    (args.out / "kmodel" / "README.md").write_text(
        "# KModel not generated\n\n"
        "本机没有 `nncase 2.9.0` / K230 SDK 编译环境，未运行 PTQ，也未生成或覆盖任何 KModel。\n"
        "条件具备时，应使用 `src/kitchen_fire_yolov8/compile_vendor80_kmodel.py` 对 `vendor80/` 下的 "
        "ONNX 分别编译，并逐尺寸核对预处理、量化校准、输入输出形状与 fire 所在槽位。\n",
        encoding="utf8",
    )
    (args.out / "README.md").write_text(
        "# YOLOv8n single-class fire deployment package (2026-11-20)\n\n"
        "- `weights/`: best.pt and last.pt (single-class fire).\n"
        "- `onnx/`: raw single-class Ultralytics ONNX `[1,5,N]` at 320/480/640.\n"
        "- `vendor80/`: adapted `[1,84,N]` ONNX for the old 80-class vendor ELF; fire is in COCO slot 3 (channel 7), all other 79 class channels are zero.\n"
        "- `kmodel/`: intentionally empty; nncase 2.9.0 / K230 SDK is absent. No board files were written.\n\n"
        "Do not overwrite the vendor ELF or any on-board model with these files. The old ELF cannot accept a single-class `[1,5,N]` output directly; use the vendor80 adapter or a new single-class postprocess. Board compatibility and FPS are unverified.\n",
        encoding="utf8",
    )
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"deployment package: {args.out}")


if __name__ == "__main__":
    main()

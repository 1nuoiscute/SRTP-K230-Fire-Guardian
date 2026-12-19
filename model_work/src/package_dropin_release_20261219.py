#!/usr/bin/env python3
"""Assemble the verified Drop-in 640x640 vendor80 KModel release bundle for K230 teammate handoff.

Copies all frozen release artifacts into a single self-contained directory:
  model_work/deploy/release_20261219_yolov8n_v21_dropin640/
    - last640.kmodel                                (Drop-in filename matching single_owner_vision.cc)
    - yolov8n_fire_v21_polish_640_vendor80.kmodel   (Canonical named copy, byte-identical)
    - yolov8n_fire_v21_polish_640_vendor80.onnx
    - yolov8n_fire_v21_polish_640_single.onnx
    - yolov8n_fire_v21_polish.pt
    - visual_compare/*.jpg
    - SHA256SUMS.txt
    - RELEASE_MANIFEST.json
    - README_TEAMMATE_DROPIN.md
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE_DIR = ROOT / "model_work/deploy/release_20261219_yolov8n_v21_dropin640"

PT_SRC = ROOT / "model_work/runs/fire-yolov8n-v21-best-polish-20261219/native/weights/last.pt"
SINGLE_ONNX_SRC = ROOT / "model_work/deploy/m2_v21_candidates_20261219/onnx/yolov8n_v21_polish_ep8_640_single.onnx"
V80_ONNX_SRC = ROOT / "model_work/deploy/m2_v21_candidates_20261219/onnx/yolov8n_v21_polish_ep8_640_vendor80.onnx"
KMODEL_SRC = ROOT / "model_work/deploy/m2_v21_candidates_20261219/kmodel/yolov8n_v21_polish_ep8_640_vendor80_noclip.kmodel"
KMODEL_RECEIPT_SRC = KMODEL_SRC.with_suffix(".receipt.json")
EXPORT_RECEIPT_SRC = ROOT / "model_work/deploy/m2_v21_candidates_20261219/onnx/yolov8n_v21_polish_ep8_640_export_receipt.json"
VIS_DIR_SRC = ROOT / "model_work/out/m2_v21_eval_20261219/visual_compare"
EV_DIR = ROOT / "model_work/out/m2_v21_eval_20261219"
M0_DIR = ROOT / "model_work/out/m0_board_parity_20261219"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_metric_summary(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf8"))
    return {
        "ap50": d["ap50"],
        "f1_at_025": d["at_025"]["f1"],
        "precision_at_025": d["at_025"]["precision"],
        "recall_at_025": d["at_025"]["recall"],
        "best_f1": d["best_f1"]["f1"],
        "best_conf": d["best_f1"]["conf"],
        "empty_fp_images_at_025": d["at_025"]["empty_fp_images"],
        "empty_images": d["at_025"]["empty_images"],
        "zero_channels_max_abs": d["zero_channels_max_abs"],
        "evaluated_images": d["evaluated_images"],
    }


def main() -> None:
    if RELEASE_DIR.exists():
        shutil.rmtree(RELEASE_DIR)
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    copies = [
        (KMODEL_SRC, RELEASE_DIR / "last640.kmodel"),
        (KMODEL_SRC, RELEASE_DIR / "yolov8n_fire_v21_polish_640_vendor80.kmodel"),
        (V80_ONNX_SRC, RELEASE_DIR / "yolov8n_fire_v21_polish_640_vendor80.onnx"),
        (SINGLE_ONNX_SRC, RELEASE_DIR / "yolov8n_fire_v21_polish_640_single.onnx"),
        (PT_SRC, RELEASE_DIR / "yolov8n_fire_v21_polish.pt"),
        (KMODEL_RECEIPT_SRC, RELEASE_DIR / "kmodel_compile_receipt.json"),
        (EXPORT_RECEIPT_SRC, RELEASE_DIR / "onnx_export_receipt.json"),
    ]
    for src, dst in copies:
        if not src.is_file():
            raise FileNotFoundError(f"Missing release input: {src}")
        shutil.copy2(src, dst)

    vis_dst = RELEASE_DIR / "visual_compare"
    vis_dst.mkdir(exist_ok=True)
    for jpg in sorted(VIS_DIR_SRC.glob("*.jpg")):
        shutil.copy2(jpg, vis_dst / jpg.name)

    km_sha = sha256_file(RELEASE_DIR / "last640.kmodel")
    assert km_sha == sha256_file(RELEASE_DIR / "yolov8n_fire_v21_polish_640_vendor80.kmodel")

    metrics = {
        "onnx_board_top": {
            "val_clean_200": load_metric_summary(EV_DIR / "onnx_polish_ep8_val_clean_board_top.json"),
            "val243": load_metric_summary(EV_DIR / "onnx_polish_ep8_val243_board_top.json"),
            "legacy286": load_metric_summary(EV_DIR / "onnx_polish_ep8_legacy286_board_top.json"),
            "blue5": load_metric_summary(EV_DIR / "onnx_polish_ep8_blue5_board_top.json"),
            "sealed_holdout_310": load_metric_summary(EV_DIR / "sealed_holdout_NEW_v21_polish_ep8_board_top.json"),
        },
        "baseline_old_last640_onnx_board_top": {
            "val_clean_200": load_metric_summary(M0_DIR / "onnx_last640_val_clean_board_top.json"),
            "val243": load_metric_summary(M0_DIR / "onnx_last640_val243_board_top.json"),
            "legacy286": load_metric_summary(M0_DIR / "onnx_last640_legacy286_board_top.json"),
            "blue5": load_metric_summary(M0_DIR / "onnx_last640_blue5_board_top.json"),
            "sealed_holdout_310": load_metric_summary(EV_DIR / "sealed_holdout_OLD_last640_board_top.json"),
        },
        "kmodel_simulator_board_top": {},
    }
    for name, fname in (
        ("blue5", "sim_polish_ep8_noclip_blue5_board_top.json"),
        ("legacy20", "sim_polish_ep8_noclip_legacy20_board_top.json"),
        ("val_clean15", "sim_polish_ep8_noclip_valclean15_board_top.json"),
    ):
        p = EV_DIR / fname
        if p.is_file():
            metrics["kmodel_simulator_board_top"][name] = load_metric_summary(p)

    readme = f"""# K230 Drop-in 火焰模型交付包（2026-12-19｜YOLOv8n v21_polish）

本目录是面向队友 K230 现行录制/演示程序（`src/recording_demo/single_owner_vision.cc`）的**零代码修改即插即用（Drop-in）单类火焰模型交付包**。

## 1. 接口契约（与板上旧 `last640.kmodel` 100% 兼容）

- **文件名**：`last640.kmodel`（与 `yolov8n_fire_v21_polish_640_vendor80.kmodel` 字节完全相同）
- **SHA-256**：`{km_sha}`
- **体积**：`{(RELEASE_DIR / 'last640.kmodel').stat().st_size}` bytes（约 6.04 MiB）
- **输入**：`[1, 3, 640, 640]` `uint8` NCHW RGB（顶部对齐 `640×360` + 底部 280 行 `114` 灰边）
- **输出**：`[1, 84, 8400]` `float32`（`vendor80` 格式，`fire` 在 channel 7 / COCO slot 3，其余 79 类通道经仿真校验严格为 `0.0`）
- **量化方案**：WSL `nncase 2.9.0`，`v21` 分层 200 图 + 板端 `board_top` 预处理，`NoClip` (`uint8/uint8`)

## 2. 队友上板 3 步替换与回滚

1. **先备份板上原模型**（旧 SHA `e9e529c7cff080eeb11f37983ea4ac5ce49a0a91a7e3f6807ee6321b50e12b96`）：
   - 保留原 `/sharefs/srtp_clean/demo_last640_20261124/last640.kmodel`（或对应 RAM/eMMC 路径）为 `last640.kmodel.bak`。
2. **仅做 RAM 试跑或压缩传输替换**：
   - 按既有稳定方式先 `xz` 压缩再传至板端并校验解压后 `sha256sum` 等于 `{km_sha}`；
   - 维持已验证的 **KPU 200 MHz（或充电头+新线复核通过的 400 MHz）** 运行，**不要切回 800 MHz**。
3. **可选阈值微调（非必须）**：
   - 不改任何 C++ 代码（沿用 `score >= 0.25f`）即可直接获得全面提升；
   - 若实景希望进一步压低偶发误报，可将 `single_owner_vision.cc` 中的 `0.25f` 调整为 `0.35f`（离线封存集与旧集综合 F1 最优区间为 `0.35–0.45`）。

## 3. 核心离线验收成绩（全部按板端 `board_top` 前处理）

| 评估集 | 旧板上 `last640` (AP50 / F1@0.25 / 空图误报) | **新版 `v21_polish` (AP50 / F1@0.25 / 空图误报)** |
|---|---|---|
| `val_clean`（200 图干净集） | `0.1582` / `0.2334` / `12/90` | **`0.5981` / `0.6007` / `8/90`** |
| `legacy286`（灶台+室内负例） | `0.2072` / `0.3444` / `11/215` | **`0.5509` / `0.6829` (`0.7237@0.40`) / `1/215`** |
| `blue5`（5 图蓝焰诊断） | `0.5500` / `0.6667` | **`0.8000` / `0.6667` (`0.8000@0.50`)** |
| **封存独立集（310 图 `PublicDataset`）** | `0.2114` / `0.2975` / `43/180` | **`0.3912` / `0.4458` (`0.4686@0.45`) / `36/180`**（仅烟无火误报 `27/80 → 13/80`） |

> 边界说明：本交付包已完成 PyTorch↔ONNX 数值一致性与 WSL `nncase 2.9.0 Simulator` 40 图离线量化仿真验收；**尚未在实体 K230 摄像头上跑实机验收**，请队友上板后补充实屏画框、FPS 与长时运行记录。
"""
    (RELEASE_DIR / "README_TEAMMATE_DROPIN.md").write_text(readme, encoding="utf8")

    # Compute SHA256SUMS for every file in release dir
    file_entries = []
    sha_lines = []
    for f in sorted(p for p in RELEASE_DIR.rglob("*") if p.is_file() and p.name not in {"SHA256SUMS.txt", "RELEASE_MANIFEST.json"}):
        rel = f.relative_to(RELEASE_DIR).as_posix()
        digest = sha256_file(f)
        sha_lines.append(f"{digest}  {rel}")
        file_entries.append({"path": rel, "bytes": f.stat().st_size, "sha256": digest})
    (RELEASE_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf8")

    manifest = {
        "release_id": "release_20261219_yolov8n_v21_dropin640",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "abi": {
            "input_shape": [1, 3, 640, 640],
            "input_dtype": "uint8",
            "preprocess": "board_top_114_letterbox",
            "output_shape": [1, 84, 8400],
            "output_dtype": "float32",
            "fire_channel": 7,
            "coco_slot": 3,
            "nms_iou": 0.6,
            "default_board_conf": 0.25,
            "recommended_conf_range": [0.30, 0.40],
        },
        "dropin_kmodel_sha256": km_sha,
        "board_tested": False,
        "metrics": metrics,
        "files": file_entries,
    }
    (RELEASE_DIR / "RELEASE_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(f"RELEASE_PACKAGED dir={RELEASE_DIR} kmodel_sha={km_sha} files={len(file_entries)}", flush=True)


if __name__ == "__main__":
    main()

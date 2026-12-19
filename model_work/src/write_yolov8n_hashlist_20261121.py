import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
manifest = json.loads((ROOT / "model_work/docs/YOLOV8N_FIRE_20261120_MANIFEST.json").read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


lines = [
    "# YOLOv8n 单类火焰：数据、模型、版本与 SHA-256 清单（2026-11-20/21）",
    "",
    "## 数据",
    "",
    "| 项目 | 路径 | SHA-256 |",
    "|---|---|---|",
    f"| v20 训练清单 | `{manifest['data']['manifest']}` | `{manifest['data']['manifest_sha256']}` |",
]
for label, path in (
    ("v20 train.txt", "D:/SRTP_Datasets/fire_kitchen_source_v20_20261003/train.txt"),
    ("v20 data.yaml", "D:/SRTP_Datasets/fire_kitchen_source_v20_20261003/data.yaml"),
    ("legacy manifest.csv", "D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927/manifest.csv"),
):
    if Path(path).exists():
        lines.append(f"| {label} | `{path}` | `{sha(path)}` |")
lines += [
    "",
    "## 模型与部署文件",
    "",
    "| 文件 | SHA-256 | 字节 |",
    "|---|---:|---:|",
    f"| official yolov8n.pt | `{manifest['pretrained']['sha256']}` | {manifest['pretrained']['bytes']} |",
]
for name, value in manifest["training"]["weights"].items():
    lines.append(f"| baseline {name} | `{value['sha256']}` | {value['bytes']} |")
for name, value in manifest["deployment"]["files"].items():
    lines.append(f"| deploy/{name} | `{value['sha256']}` | {value['bytes']} |")
for name, value in manifest.get("kmodel", {}).items():
    lines.append(f"| deploy/kmodel/{name} | `{value['sha256']}` | {value['bytes']} |")
lines.append(f"| report | `{manifest['report']['sha256']}` | {Path(manifest['report']['path']).stat().st_size} |")
env = manifest["training"]["environment"]
lines += [
    "",
    "## 版本",
    "",
    f"- Python: {env['python']}",
    f"- torch: {env['torch']}",
    f"- ultralytics: {env['ultralytics']}",
    f"- GPU: {env['cuda_device_name']}",
    f"- 驱动: {env['nvidia_driver']}",
    "",
    "## 备注",
    "",
    "- 四张历史预留图 SHA 命中 train/val/test 为 0/4；数据审计见 `YOLOV8N_DATA_AUDIT_20261120.md`。",
    "- KModel 已在 WSL nncase 2.9.0 离线生成（best 320/480/640），未上板验证；见 `deploy/yolov8n_fire_20261120/kmodel/kmodel_manifest.json`。",
    "- 报告：`YOLOV8N_FIRE_20261120_REPORT.md`。",
]
path = ROOT / "model_work/docs/YOLOV8N_FIRE_20261120_HASHES.md"
path.write_text("\n".join(lines) + "\n", encoding="utf8")
print(f"wrote {path}")

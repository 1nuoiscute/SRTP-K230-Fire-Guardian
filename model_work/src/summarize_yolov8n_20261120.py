#!/usr/bin/env python3
"""Build the final YOLOv8n report tables and hash manifest from verified JSONs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def fmt(value, digits=4):
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    training = read(args.training / "training_complete.json")
    comparison = read(args.comparison / "comparison_complete.json")
    onnx = read(args.onnx / "onnx_export.json")
    render = read(args.comparison / "representative" / "index.json")

    lines = []
    lines.append("# YOLOv8n 单类火焰训练与 YOLO11s 对照结果（2026-11-20）")
    lines.append("")
    lines.append("> 电脑端训练、开发集评估与离线部署包准备。未连接或操作开发板，不刷固件，不覆盖板上模型。")
    lines.append("")
    lines.append("## 1. 训练结果")
    lines.append("")
    lines.append(f"- 正式目录：`{args.training.as_posix()}`")
    lines.append(f"- 完成轮数：**{training['epochs_completed']}**；best epoch：**{training['best_epoch']}**；best fitness(mAP50-95)：**{fmt(training['best_fitness_mAP50_95'])}**")
    lines.append(f"- best.pt：`{training['weights']['best.pt']['path']}`，SHA-256 `{training['weights']['best.pt']['sha256']}`，{training['weights']['best.pt']['bytes']} bytes")
    lines.append(f"- last.pt：`{training['weights']['last.pt']['path']}`，SHA-256 `{training['weights']['last.pt']['sha256']}`，{training['weights']['last.pt']['bytes']} bytes")
    lines.append(f"- results.csv SHA-256：`{training['results_csv_sha256']}`")
    lines.append("")

    ap = comparison.get("ap") or {}
    keys = comparison["keys"]
    lines.append("## 2. AP 指标（原始 243 图开发 val 与 286 图 legacy benchmark）")
    lines.append("")
    lines.append("| 权重/输入 | val P | val R | val mAP50 | val mAP50-95 | legacy P | legacy R | legacy mAP50 | legacy mAP50-95 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in keys:
        val = ap.get(f"{key}:val243", {})
        legacy = ap.get(f"{key}:legacy286", {})
        lines.append(
            f"| {key} | {fmt(val.get('precision'))} | {fmt(val.get('recall'))} | "
            f"{fmt(val.get('map50'))} | {fmt(val.get('map50_95'))} | "
            f"{fmt(legacy.get('precision'))} | {fmt(legacy.get('recall'))} | "
            f"{fmt(legacy.get('map50'))} | {fmt(legacy.get('map50_95'))} |"
        )
    lines.append("")
    lines.append("## 3. 固定 conf=0.25 / NMS IoU=0.6 的 legacy 回归与视频指标")
    lines.append("")
    lines.append("| 权重/输入 | legacy TP/FP/FN | P | R | F1 | 紧框 F1@.5 | 蓝焰定位/5 | 视频7无框帧 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in keys:
        row = comparison["results"][key]
        orig = row["legacy_original"]
        lines.append(
            f"| {key} | {orig['tp']}/{orig['fp']}/{orig['fn']} | {fmt(orig.get('precision'))} | "
            f"{fmt(orig.get('recall'))} | {fmt(orig.get('micro_f1'))} | "
            f"{fmt(row['visible_flame']['0.5']['micro_f1'])} | "
            f"{row['blue_primary_localized_iou50']}/5 | {row['video7']['empty_frames']}/734 |"
        )
    lines.append("")
    lines.append("## 4. 分阶段耗时（电脑 GPU，batch=1）")
    lines.append("")
    lines.append("| 权重/输入 | 预处理中位数 ms | 推理中位数 ms | 后处理中位数 ms | 完整 wall 中位数 ms | wall p95 ms |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key in keys:
        timing = comparison["results"][key]["timing_ms"]
        lines.append(
            f"| {key} | {fmt(timing['preprocess_median'], 2)} | {fmt(timing['inference_median'], 2)} | "
            f"{fmt(timing['postprocess_median'], 2)} | {fmt(timing['wall_median'], 2)} | {fmt(timing['wall_p95'], 2)} |"
        )
    lines.append("")
    lines.append("> 以上是 RTX 5060 Laptop GPU 上 batch=1、FP32、rect=True 的电脑端测量；不是 K230 板端耗时，不能换算板端 FPS。")
    lines.append("")
    lines.append("## 5. 代表性画框结果")
    lines.append("")
    lines.append("| 序号 | 案例 | 类型 | GT | YOLO11s v18@640 框 | YOLOv8n best@640 框 | YOLOv8n best@320 框 |")
    lines.append("|---:|---|---|---:|---:|---:|---:|")
    for case in render["cases"]:
        values = list(case["boxes"].values())
        lines.append(
            f"| {case['order']} | `{case['case']}` | {case['kind']}/{case.get('provenance') or '—'} | {case['gt']} | "
            f"{values[0]} | {values[1]} | {values[2]} |"
        )
    lines.append("")
    lines.append("图片目录：`" + args.comparison.as_posix() + "/representative/`。")
    lines.append("")
    lines.append("## 6. ONNX 导出与一致性")
    lines.append("")
    lines.append("| 权重 | 尺寸 | ONNX SHA-256 | 原始输出最大差 | 框数一致 | 最大框坐标差 px | 最大置信度差 |")
    lines.append("|---|---:|---|---:|---|---:|---:|")
    for name, model in onnx["models"].items():
        for size, entry in model["sizes"].items():
            parity = entry["parity"]
            lines.append(
                f"| {name} | {size} | `{entry['onnx_sha256']}` | {parity['raw_max_abs_diff']:.3g} | "
                f"{parity['box_count_equal']} | {fmt(parity.get('max_coord_diff'), 4)} | {fmt(parity.get('max_conf_diff'), 6)} |"
            )
    lines.append("")
    lines.append(f"**全部 parity 通过：{onnx['all_parity_pass']}**。ONNX 为单类原始头 `[1,5,N]`；厂商 80 类适配另见 `YOLOV8N_DEPLOY_COMPAT_20261120.md`。")
    lines.append("")
    lines.append("## 7. 部署结论")
    lines.append("")
    lines.append("- 本机没有 nncase 2.9.0 / K230 SDK，因此 **KModel 未生成，板端未验证**；未用旧文件名伪装新模型。")
    lines.append("- 旧厂商 ELF 是 80 类 `[1,84,N]` 接口；若沿用必须使用单类 fire→slot 3 的适配 ONNX，额外 84N vs 5N 输出约 16.8 倍、后处理元素操作约 27.3 倍。")
    lines.append("- 推荐输入尺寸与依据见下方报告正文；所有板端 FPS 均未验证。")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf8")

    manifest = {
        "date": "2026-11-20",
        "role": "YOLOv8n single-class fire training/evaluation/deployment preparation",
        "training": training,
        "pretrained": read(args.training / "pretrained_identity.json"),
        "data": read(args.training / "data_identity.json"),
        "comparison_plan": read(args.comparison / "plan.json"),
        "comparison_results": comparison,
        "onnx": onnx,
        "representative_index": render,
        "limits": [
            "Computer GPU only; no board connection, firmware, board-model overwrite or boot changes.",
            "243 val and 286 legacy test are exposed same-source development data, not independent tests.",
            "KModel not generated: nncase 2.9.0/K230 SDK absent on this machine.",
            "Board FPS unverified; PC FPS is not K230 FPS.",
        ],
    }
    manifest_path = args.out.with_name(args.out.stem.replace("_REPORT", "_MANIFEST") + ".json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"wrote {args.out} and {manifest_path}")


if __name__ == "__main__":
    main()

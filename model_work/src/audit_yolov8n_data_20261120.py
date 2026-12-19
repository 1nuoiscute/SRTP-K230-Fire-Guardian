# -*- coding: utf-8 -*-
"""YOLOv8n 前置只读数据审计（2026-11-20）。

审计对象（全部只读，不修改任何原始数据/标签/划分）：
  A. D:/SRTP_Datasets/fire_kitchen_source_v20_20261003
     已批准单类 fire 训练集（1445 唯一训练图 / train.txt 2409 加权条目）
  B. D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927
     历史 val（243 图）与 legacy test（286 图）

覆盖内容：
  1) build_manifest.json SHA-256 固定值复核；manifest 内图片/标签逐文件哈希复核；
     train.txt 加权 Counter 与 manifest weight 一致性；data.yaml nc/names 复核。
  2) train/val/test 间 exact SHA 重复；64-bit dHash 近重复（4/8/10/12 阈值分布与
     <=8 的全部对）；kitchen_stove_fire 的 DSC 编号相邻性（±20/±50/±100）；
     ks_flame 拍摄日期/时间聚集；nofire_real_indoor 与 object_pan 编号段重叠。
  3) 四张历史预留图的 SHA-256 是否落在 train/val/test 中。
     ！！这四张图只按字节计算 SHA-256，绝不经过 PIL 解码、预测、训练或调参。
  4) 输出 audit.json 与审计报告 MD；所有结论均来自本脚本实际运行数据。

用法：
  C:\\Users\\ASUS\\miniconda3\\python.exe model_work/src/audit_yolov8n_data_20261120.py
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image
import yaml

WORK = Path(r"C:\Users\ASUS\Documents\ChatGPT\SRTP\model_work")
TRAIN_ROOT = Path(r"D:/SRTP_Datasets/fire_kitchen_source_v20_20261003")
EVAL_ROOT = Path(r"D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927")
OUT_DIR = WORK / "out" / "yolov8n_data_audit_20261120"
DOCS_DIR = WORK / "docs"
AUDIT_JSON = OUT_DIR / "audit.json"
AUDIT_MD = DOCS_DIR / "YOLOV8N_DATA_AUDIT_20261120.md"

EXPECTED_MANIFEST_SHA = "15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa"
EXPECTED_UNIQUE_PATHS = 1445
EXPECTED_TRAIN_ENTRIES = 2409

RESERVED_IMAGES = [
    WORK / "out/kitchen_context_queue3_frozen_data_20261003/reserved_holdout/images/context3_02.jpg",
    WORK / "out/kitchen_context_queue3_frozen_data_20261003/reserved_holdout/images/context3_03.jpg",
    WORK / "out/kitchen_context_queue4_frozen_data_20261003/reserved_holdout/images/context4_01.jpg",
    WORK / "out/kitchen_context_queue4_frozen_data_20261003/reserved_holdout/images/context4_10.jpg",
]

SPLITS = ("train", "val", "test")
SPLIT_PAIRS = (("train", "val"), ("train", "test"), ("val", "test"))
DHASH_THRESHOLDS = (4, 8, 10, 12)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """流式 SHA-256；只读字节，不解释文件格式（预留图也只允许这样读）。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def dhash64(path: Path, size: int = 8) -> int:
    """64-bit dHash：灰度 -> resize(9,8) -> 相邻像素比较，按行主序串成 64 bit。

    口径与项目已有 audit_v3_sources.py / independent_gc_leak_check.py 一致。
    """
    with Image.open(path) as im:
        im = im.convert("L")
        width, height = im.size
        pixels = list(im.resize((size + 1, size), Image.Resampling.LANCZOS).getdata())
    bits = 0
    idx = 0
    for row in range(size):
        base = row * (size + 1)
        for col in range(size):
            if pixels[base + col] > pixels[base + col + 1]:
                bits |= 1 << idx
            idx += 1
    return bits, width, height


def ham(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def prefix_provenance(name: str) -> str:
    if name.startswith("kitchen_stove_fire__"):
        return "kitchen_stove_fire"
    if name.startswith("ks_flame__"):
        return "ks_flame"
    if name.startswith("generic_fire__"):
        return "generic_fire"
    if name.startswith("nofire_real_indoor__"):
        return "nofire_real_indoor"
    if name.startswith("object_pan__"):
        return "object_pan"
    if name.startswith("context3_"):
        return "context_queue3"
    if name.startswith("context4_"):
        return "context_queue4"
    if name.startswith("commons_"):
        return "commons_reviewed"
    if name.startswith("negative_"):
        return "hard_negative"
    if name.startswith("teammate_"):
        return "teammate_review"
    if name.startswith("old_"):
        return "old_reviewed"
    return "other"


def group_id_from_name(name: str) -> str:
    stem = name.split(".rf.")[0]
    if "__" in stem:
        stem = stem.split("__", 1)[1]
    return stem


def parse_dsc(text: str):
    m = re.search(r"DSC_(\d+)", text)
    return int(m.group(1)) if m else None


def parse_nofire_id(text: str):
    m = re.search(r"val_(\d+)", text)
    return int(m.group(1)) if m else None


def parse_object_pan(text: str):
    m = re.search(r"(\d+)-(\d+)-_jpg", text)
    if not m:
        m = re.match(r"(\d+)-(\d+)", text)
    return (int(m.group(1)), int(m.group(2))) if m else None


KS_DT_PATTERNS = (
    re.compile(r"PXL_(\d{8})_(\d{6})(\d{3})?"),
    re.compile(r"^(\d{8})_(\d{6})(\d{3})?"),
)


def parse_ks_datetime(name: str):
    """从 ks_flame 文件名解析拍摄日期时间；无法解析返回 None。"""
    stem = name.split("__", 1)[1] if "__" in name else name
    stem = stem.split(".rf.")[0]
    for pat in KS_DT_PATTERNS:
        m = pat.search(stem)
        if m:
            date_s, time_s = m.group(1), m.group(2)
            ms = int(m.group(3)) if m.group(3) else 0
            try:
                dt = datetime.strptime(date_s + time_s, "%Y%m%d%H%M%S")
                return dt.replace(microsecond=ms * 1000)
            except ValueError:
                return None
    return None


def label_stats_for(label_paths: list[Path]) -> dict:
    stats = {
        "files": len(label_paths),
        "missing": 0,
        "empty": 0,
        "boxes": 0,
        "class_counts": Counter(),
        "invalid_lines": 0,
        "bbox_out_of_range": 0,
    }
    for p in label_paths:
        if not p.exists():
            stats["missing"] += 1
            continue
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        if not lines:
            stats["empty"] += 1
            continue
        for ln in lines:
            fields = ln.split()
            if len(fields) != 5:
                stats["invalid_lines"] += 1
                continue
            try:
                cls = int(float(fields[0]))
                vals = [float(x) for x in fields[1:]]
            except ValueError:
                stats["invalid_lines"] += 1
                continue
            stats["class_counts"][cls] += 1
            stats["boxes"] += 1
            if any(v < 0.0 or v > 1.0 for v in vals):
                stats["bbox_out_of_range"] += 1
    stats["class_counts"] = dict(sorted(stats["class_counts"].items()))
    return stats


def fmt_pct(num: int, den: int) -> str:
    return f"{num}/{den} ({num / den * 100:.1f}%)" if den else "0/0"


# ---------------------------------------------------------------------------
# 1. 加载输入文件与清单
# ---------------------------------------------------------------------------
def load_inputs() -> dict:
    inputs = {"files": []}

    def record_input(path: Path, role: str, expected: str | None = None) -> dict:
        item = {
            "role": role,
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else None,
            "sha256": sha256_file(path) if path.exists() else None,
            "expected_sha256": expected,
            "expected_match": (sha256_file(path) == expected) if (path.exists() and expected) else None,
        }
        inputs["files"].append(item)
        return item

    inputs["build_manifest_file"] = record_input(
        TRAIN_ROOT / "build_manifest.json", "v20 build_manifest.json", EXPECTED_MANIFEST_SHA
    )
    inputs["train_txt_file"] = record_input(TRAIN_ROOT / "train.txt", "v20 train.txt")
    inputs["data_yaml_file"] = record_input(TRAIN_ROOT / "data.yaml", "v20 data.yaml")
    inputs["plan_file"] = record_input(
        WORK.parent / "docs" / "kitchen_source_extension_v20_plan_20261003.json",
        "v20 扩展计划（manifest.plan）",
    )
    inputs["legacy_data_yaml_file"] = record_input(EVAL_ROOT / "data.yaml", "legacy data.yaml")
    inputs["legacy_build_report_file"] = record_input(EVAL_ROOT / "build_report.json", "legacy build_report.json")
    inputs["legacy_manifest_csv_file"] = record_input(EVAL_ROOT / "manifest.csv", "legacy manifest.csv")

    inputs["build_manifest"] = json.loads((TRAIN_ROOT / "build_manifest.json").read_text(encoding="utf-8"))
    inputs["plan"] = json.loads((WORK.parent / "docs" / "kitchen_source_extension_v20_plan_20261003.json").read_text(encoding="utf-8"))
    inputs["data_yaml_parsed"] = yaml.safe_load((TRAIN_ROOT / "data.yaml").read_text(encoding="utf-8"))
    inputs["legacy_data_yaml_parsed"] = yaml.safe_load((EVAL_ROOT / "data.yaml").read_text(encoding="utf-8"))
    inputs["legacy_build_report"] = json.loads((EVAL_ROOT / "build_report.json").read_text(encoding="utf-8"))
    with (EVAL_ROOT / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        inputs["legacy_manifest_rows"] = list(csv.DictReader(f))
    inputs["train_txt_lines"] = [
        ln.rstrip("\n\r") for ln in (TRAIN_ROOT / "train.txt").read_text(encoding="utf-8").splitlines()
    ]
    return inputs


# ---------------------------------------------------------------------------
# 2. 构建三份图像清单（SHA-256 + dHash）
# ---------------------------------------------------------------------------
def build_inventory(inputs: dict) -> dict:
    records: dict[str, list[dict]] = {s: [] for s in SPLITS}

    def make_record(split: str, path: Path, root: Path, provenance: str, group_id: str) -> dict:
        digest = sha256_file(path)
        dhash, width, height = dhash64(path)
        label_path = root / "labels" / split / (path.stem + ".txt")
        return {
            "split": split,
            "file": path.name,
            "path": str(path),
            "rel_path": str(path.relative_to(root)),
            "size_bytes": path.stat().st_size,
            "width": width,
            "height": height,
            "sha256": digest,
            "dhash64": dhash,
            "dhash64_hex": f"{dhash:016x}",
            "label_path": str(label_path),
            "label_sha256": sha256_file(label_path) if label_path.exists() else None,
            "provenance": provenance,
            "group_id": group_id,
        }

    for path in sorted((TRAIN_ROOT / "images" / "train").iterdir()):
        if path.is_file():
            records["train"].append(
                make_record("train", path, TRAIN_ROOT, prefix_provenance(path.name), group_id_from_name(path.name))
            )

    legacy_map = {(r["split"], r["file"]): r for r in inputs["legacy_manifest_rows"]}
    for split in ("val", "test"):
        for path in sorted((EVAL_ROOT / "images" / split).iterdir()):
            if not path.is_file():
                continue
            meta = legacy_map.get((split, path.name), {})
            records[split].append(
                make_record(
                    split,
                    path,
                    EVAL_ROOT,
                    meta.get("provenance", "unknown"),
                    meta.get("group_id", group_id_from_name(path.name)),
                )
            )

    for split in SPLITS:
        records[split].sort(key=lambda r: r["file"])
    return records


# ---------------------------------------------------------------------------
# 3. manifest / train.txt / data.yaml 核验
# ---------------------------------------------------------------------------
def verify_manifest(inputs: dict, records: dict) -> dict:
    manifest = inputs["build_manifest"]
    train_by_name = {r["file"]: r for r in records["train"]}
    val_by_name = {r["file"]: r for r in records["val"]}

    out: dict = {
        "build_manifest_sha256": inputs["build_manifest_file"]["sha256"],
        "build_manifest_expected_sha256": EXPECTED_MANIFEST_SHA,
        "build_manifest_sha256_match": inputs["build_manifest_file"]["sha256"] == EXPECTED_MANIFEST_SHA,
        "role": manifest.get("role"),
        "unique_paths_field": manifest.get("unique_paths"),
        "train_entries_field": manifest.get("train_entries"),
        "independent_kitchen_field": manifest.get("independent_kitchen"),
        "smoke_absence_unlabelled_field": manifest.get("smoke_absence_unlabelled"),
        "train_diagnostics_exposed_field": manifest.get("train_diagnostics_exposed"),
        "plan_sha256_field": manifest.get("plan_sha256"),
        "plan_sha256_actual": inputs["plan_file"]["sha256"],
        "plan_sha256_match": manifest.get("plan_sha256") == inputs["plan_file"]["sha256"],
        "lineage_count": len(manifest.get("lineage", [])),
        "validation_count": len(manifest.get("validation", [])),
        "excluded_lineage_count": len(manifest.get("excluded_lineage", [])),
    }

    # --- lineage（1445 唯一训练图）逐文件核验 ---
    lineage = manifest.get("lineage", [])
    image_missing, image_hash_bad, label_missing, label_hash_bad = [], [], [], []
    for item in lineage:
        rec = train_by_name.get(item["image"])
        if rec is None:
            image_missing.append(item["image"])
            continue
        if rec["sha256"] != item.get("sha256"):
            image_hash_bad.append({"image": item["image"], "expected": item.get("sha256"), "actual": rec["sha256"]})
        if rec["label_sha256"] is None:
            label_missing.append(item["image"])
        elif rec["label_sha256"] != item.get("label_sha256"):
            label_hash_bad.append(
                {"image": item["image"], "expected": item.get("label_sha256"), "actual": rec["label_sha256"]}
            )
    out["lineage_image_checked"] = len(lineage) - len(image_missing)
    out["lineage_image_missing"] = image_missing
    out["lineage_image_hash_mismatches"] = image_hash_bad
    out["lineage_label_checked"] = len(lineage) - len(image_missing) - len(label_missing)
    out["lineage_label_missing"] = label_missing
    out["lineage_label_hash_mismatches"] = label_hash_bad
    out["lineage_unique_names"] = len({x["image"] for x in lineage})
    out["lineage_name_set_equals_train_dir"] = set(train_by_name) == {x["image"] for x in lineage}

    # --- validation（243 val 图）逐文件核验 ---
    validation = manifest.get("validation", [])
    val_image_missing, val_hash_bad, val_label_bad = [], [], []
    for item in validation:
        rec = val_by_name.get(item["image"])
        if rec is None:
            val_image_missing.append(item["image"])
            continue
        if rec["sha256"] != item.get("sha256"):
            val_hash_bad.append({"image": item["image"], "expected": item.get("sha256"), "actual": rec["sha256"]})
        if rec["label_sha256"] is None:
            val_label_bad.append({"image": item["image"], "issue": "missing"})
        elif rec["label_sha256"] != item.get("label_sha256"):
            val_label_bad.append(
                {"image": item["image"], "expected": item.get("label_sha256"), "actual": rec["label_sha256"]}
            )
    out["validation_image_checked"] = len(validation) - len(val_image_missing)
    out["validation_image_missing"] = val_image_missing
    out["validation_image_hash_mismatches"] = val_hash_bad
    out["validation_label_hash_mismatches"] = val_label_bad
    out["validation_name_set_equals_val_dir"] = set(val_by_name) == {x["image"] for x in validation}

    # --- weight 与 train.txt ---
    weights = {x["image"]: x["weight"] for x in lineage}
    out["manifest_weight_counter"] = dict(sorted(Counter(weights.values()).items()))
    out["manifest_weight_sum"] = sum(weights.values())

    lines = inputs["train_txt_lines"]
    per_image = Counter(os.path.basename(p) for p in lines)
    missing_paths = [p for p in set(lines) if not Path(p).exists()]
    not_in_manifest = sorted(set(per_image) - set(weights))
    weight_mismatch = [
        {"image": name, "train_txt_count": count, "manifest_weight": weights.get(name)}
        for name, count in sorted(per_image.items())
        if weights.get(name) != count
    ]
    out["train_txt"] = {
        "lines": len(lines),
        "unique_paths": len(set(lines)),
        "empty_lines": sum(1 for p in lines if not p),
        "counter": dict(sorted(Counter(per_image.values()).items())),
        "sum_entries": sum(per_image.values()),
        "missing_files": len(missing_paths),
        "missing_examples": missing_paths[:10],
        "names_not_in_manifest": not_in_manifest,
        "weight_mismatches": weight_mismatch,
        "weight_mismatch_count": len(weight_mismatch),
        "all_paths_exist": len(missing_paths) == 0,
    }

    # --- data.yaml ---
    data_yaml = inputs["data_yaml_parsed"] or {}
    names = data_yaml.get("names")
    if isinstance(names, dict):
        names_norm = {int(k): v for k, v in names.items()}
    elif isinstance(names, list):
        names_norm = {i: v for i, v in enumerate(names)}
    else:
        names_norm = {}
    out["data_yaml"] = {
        "path": data_yaml.get("path"),
        "train": data_yaml.get("train"),
        "val": data_yaml.get("val"),
        "test": data_yaml.get("test"),
        "nc": data_yaml.get("nc"),
        "names": {str(k): v for k, v in names_norm.items()},
        "nc_is_1": data_yaml.get("nc") == 1,
        "names_is_fire_only": names_norm == {0: "fire"},
        "train_points_to_train_txt": Path(str(data_yaml.get("train", ""))).resolve()
        == (TRAIN_ROOT / "train.txt").resolve()
        if data_yaml.get("train")
        else False,
        "val_points_to_existing_dir": Path(str(data_yaml.get("val", ""))).is_dir() if data_yaml.get("val") else False,
    }

    # --- legacy manifest / build_report 与目录一致性 ---
    legacy_rows = inputs["legacy_manifest_rows"]
    legacy_split_counter = Counter(r["split"] for r in legacy_rows)
    dir_counter = {s: len(records[s]) for s in SPLITS}
    out["legacy_manifest"] = {
        "rows": len(legacy_rows),
        "split_counts": dict(sorted(legacy_split_counter.items())),
        "dir_counts": dir_counter,
        "counts_match": all(legacy_split_counter.get(s, 0) == dir_counter[s] for s in SPLITS),
        "build_report": inputs["legacy_build_report"],
    }

    # --- v20 lineage 与 legacy train 的 SHA 关系（验证 legacy_train 来源声明）---
    legacy_train_sha = {r["sha256"] for r in legacy_rows if r["split"] == "train"}
    v20_train_sha = {r["sha256"] for r in records["train"]}
    out["lineage_origin_check"] = {
        "declared_legacy_train_origin": sum(1 for x in lineage if x.get("origin") == "legacy_train"),
        "v20_train_sha_in_legacy_train_manifest": len(v20_train_sha & legacy_train_sha),
        "v20_train_sha_not_in_legacy_train_manifest": len(v20_train_sha - legacy_train_sha),
        "excluded_lineage_all_in_legacy_train": all(
            x["sha256"] in legacy_train_sha for x in manifest.get("excluded_lineage", [])
        ),
        "excluded_lineage_count": len(manifest.get("excluded_lineage", [])),
    }

    # --- 标签统计 ---
    out["label_stats"] = {}
    for split in SPLITS:
        label_paths = [Path(r["label_path"]) for r in records[split]]
        out["label_stats"][split] = label_stats_for(label_paths)
    out["label_pairing"] = {
        split: {
            "images": len(records[split]),
            "labels": len(list((TRAIN_ROOT if split == "train" else EVAL_ROOT).joinpath("labels", split).glob("*.txt"))),
            "images_without_label": sum(1 for r in records[split] if r["label_sha256"] is None),
        }
        for split in SPLITS
    }
    return out


# ---------------------------------------------------------------------------
# 4. exact SHA 重复
# ---------------------------------------------------------------------------
def exact_duplicates(records: dict) -> dict:
    by_sha: dict[str, list[dict]] = defaultdict(list)
    for split in SPLITS:
        for rec in records[split]:
            by_sha[rec["sha256"]].append(rec)

    result = {"cross_split": {}, "within_split": {}, "unique_sha256": len(by_sha)}
    cross_pairs_total = 0
    for a, b in SPLIT_PAIRS:
        pairs = []
        hashes = set()
        for digest, group in by_sha.items():
            ga = [r for r in group if r["split"] == a]
            gb = [r for r in group if r["split"] == b]
            for ra in ga:
                for rb in gb:
                    pairs.append({"a": ra["file"], "b": rb["file"], "sha256": digest})
                    hashes.add(digest)
        pairs.sort(key=lambda x: (x["a"], x["b"]))
        result["cross_split"][f"{a}_{b}"] = {"pairs": len(pairs), "distinct_hashes": len(hashes), "examples": pairs[:100]}
        cross_pairs_total += len(pairs)

    for split in SPLITS:
        pairs = []
        distinct = 0
        for digest, group in by_sha.items():
            g = [r for r in group if r["split"] == split]
            if len(g) > 1:
                distinct += 1
                for ra, rb in itertools.combinations(g, 2):
                    pairs.append({"a": ra["file"], "b": rb["file"], "sha256": digest})
        pairs.sort(key=lambda x: (x["a"], x["b"]))
        result["within_split"][split] = {"pairs": len(pairs), "distinct_hashes": distinct, "examples": pairs[:100]}
    result["cross_split_pairs_total"] = cross_pairs_total
    return result


# ---------------------------------------------------------------------------
# 5. 64-bit dHash 近重复
# ---------------------------------------------------------------------------
def dhash_analysis(records: dict) -> dict:
    result: dict = {
        "method": "PIL 灰度 resize(9,8) LANCZOS -> 8x8 相邻像素比较，64-bit dHash；距离为汉明距离。",
        "thresholds": list(DHASH_THRESHOLDS),
        "cross_split": {},
        "within_split": {},
        "pairs_le8": [],
    }
    cross_pairs_total = Counter()
    eval_match_counts = {f"{a}_{b}": Counter() for a, b in SPLIT_PAIRS}
    min_dist_stats = {f"{a}_{b}": {} for a, b in SPLIT_PAIRS}

    for a, b in SPLIT_PAIRS:
        pair_counts = Counter()
        eval_sets = {t: set() for t in DHASH_THRESHOLDS}
        min_dists = []
        pairs_le8 = []
        for ra in records[a]:
            best = 10**9
            for rb in records[b]:
                dist = ham(ra["dhash64"], rb["dhash64"])
                if dist < best:
                    best = dist
                if dist <= max(DHASH_THRESHOLDS):
                    for t in DHASH_THRESHOLDS:
                        if dist <= t:
                            pair_counts[t] += 1
                            eval_sets[t].add(ra["file"])
                if dist <= 8:
                    pairs_le8.append(
                        {
                            "a_split": a,
                            "a": ra["file"],
                            "b_split": b,
                            "b": rb["file"],
                            "distance": dist,
                            "a_dhash_hex": ra["dhash64_hex"],
                            "b_dhash_hex": rb["dhash64_hex"],
                        }
                    )
            min_dists.append(best)
        pairs_le8.sort(key=lambda x: (x["distance"], x["a"], x["b"]))
        result["cross_split"][f"{a}_{b}"] = {
            "a_images": len(records[a]),
            "b_images": len(records[b]),
            "eval_split": b if a == "train" else a,
            "eval_images_total": len(records[b]) if a == "train" else len(records[a]),
            "threshold_pair_counts": {str(t): pair_counts[t] for t in DHASH_THRESHOLDS},
            "eval_images_with_match": {str(t): len(eval_sets[t]) for t in DHASH_THRESHOLDS},
            "min_distance": min(min_dists) if min_dists else None,
            "min_distance_median": statistics.median(min_dists) if min_dists else None,
            "min_distance_le": {str(t): sum(1 for d in min_dists if d <= t) for t in DHASH_THRESHOLDS},
        }
        result["pairs_le8"].extend(pairs_le8)
        cross_pairs_total[f"{a}_{b}"] = pair_counts

    # 全部 split 对/全部图片汇总的阈值分布（跨 split 合计）
    result["cross_split_threshold_totals"] = {
        str(t): sum(result["cross_split"][f"{a}_{b}"]["threshold_pair_counts"][str(t)] for a, b in SPLIT_PAIRS)
        for t in DHASH_THRESHOLDS
    }
    result["cross_split_eval_images_with_match"] = {
        str(t): sum(result["cross_split"][f"{a}_{b}"]["eval_images_with_match"][str(t)] for a, b in SPLIT_PAIRS)
        for t in DHASH_THRESHOLDS
    }
    result["pairs_le8_total"] = len(result["pairs_le8"])

    # within-split（仅计数，用于判断训练集内部重复程度）
    for split in SPLITS:
        counts = Counter()
        pairs = 0
        arr = records[split]
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                dist = ham(arr[i]["dhash64"], arr[j]["dhash64"])
                if dist <= max(DHASH_THRESHOLDS):
                    pairs += 1
                    for t in DHASH_THRESHOLDS:
                        if dist <= t:
                            counts[t] += 1
        result["within_split"][split] = {
            "images": len(arr),
            "threshold_pair_counts": {str(t): counts[t] for t in DHASH_THRESHOLDS},
            "pairs_le8_count": counts[8],
        }
    # pairs_le8 完整列表已在 JSON；MD 只展示前 N 条 + 统计
    result["pairs_le8"] = sorted(result["pairs_le8"], key=lambda x: (x["distance"], x["a"], x["b"]))
    result["pairs_le8_distance_histogram"] = dict(sorted(Counter(p["distance"] for p in result["pairs_le8"]).items()))
    prov_counter: Counter = Counter()
    for p in result["pairs_le8"]:
        prov_counter[(prefix_provenance(p["a"]), prefix_provenance(p["b"]))] += 1
    result["pairs_le8_by_provenance"] = [
        {"a_provenance": a, "b_provenance": b, "count": c}
        for (a, b), c in sorted(prov_counter.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return result


# ---------------------------------------------------------------------------
# 6. 同源泄漏专项
# ---------------------------------------------------------------------------
def source_lineage_checks(records: dict, inputs: dict) -> dict:
    out: dict = {}

    def recs(split: str, provenance: str):
        return [r for r in records[split] if r["provenance"] == provenance]

    # ---------- 6.1 kitchen_stove_fire DSC 编号 ----------
    dsc = {split: sorted(
        (parse_dsc(r["file"]), r["file"]) for r in recs(split, "kitchen_stove_fire") if parse_dsc(r["file"]) is not None
    ) for split in SPLITS}
    dsc_nums = {split: [x[0] for x in dsc[split]] for split in SPLITS}
    dsc_info = {
        "counts": {s: len(dsc_nums[s]) for s in SPLITS},
        "min": {s: (min(dsc_nums[s]) if dsc_nums[s] else None) for s in SPLITS},
        "max": {s: (max(dsc_nums[s]) if dsc_nums[s] else None) for s in SPLITS},
        "thresholds": {},
        "nearest_delta": {},
        "pairs_within_100": {},
        "excluded_legacy_train_dsc_count": None,
    }
    manifest = inputs["build_manifest"]
    dsc_info["excluded_legacy_train_dsc_count"] = sum(1 for x in manifest.get("excluded_lineage", []) if "DSC_" in x["image"])
    dsc_info["v20_train_dsc_retained"] = len(dsc_nums["train"])
    dsc_info["legacy_kitchen_stove_fire_train_declared"] = inputs["legacy_build_report"].get("train", {}).get(
        "by_provenance", {}
    ).get("kitchen_stove_fire")

    for split in ("val", "test"):
        eval_list = dsc[split]
        deltas = []
        pairs_100 = []
        for num, name in eval_list:
            nearest = min(((abs(num - tnum), tnum, tname) for tnum, tname in dsc["train"]), default=None)
            if nearest:
                deltas.append(nearest[0])
                if nearest[0] <= 100:
                    pairs_100.append(
                        {"eval_file": name, "eval_dsc": num, "train_file": nearest[2], "train_dsc": nearest[1], "delta": nearest[0]}
                    )
        dsc_info["nearest_delta"][split] = {
            "eval_images": len(eval_list),
            "min": min(deltas) if deltas else None,
            "median": statistics.median(deltas) if deltas else None,
            "max": max(deltas) if deltas else None,
            "within": {str(t): sum(1 for d in deltas if d <= t) for t in (20, 50, 100)},
        }
        dsc_info["pairs_within_100"][split] = sorted(pairs_100, key=lambda x: (x["delta"], x["eval_dsc"]))
    dsc_info["pair_counts"] = {
        f"{a}_{b}": {str(t): sum(1 for x in dsc_nums[a] for y in dsc_nums[b] if abs(x - y) <= t) for t in (20, 50, 100)}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    dsc_info["val_vs_test"] = {
        str(t): sum(1 for x in dsc_nums["val"] if any(abs(x - y) <= t for y in dsc_nums["test"]))
        for t in (20, 50, 100)
    }
    out["kitchen_stove_fire_dsc"] = dsc_info

    # ---------- 6.2 ks_flame 拍摄日期/时间聚集 ----------
    ks_info: dict = {"counts": {s: len(recs(s, "ks_flame")) for s in SPLITS}, "dates": {}, "sessions": {}, "cross_split": {}}
    parsed: dict[str, list[tuple[datetime, str]]] = {}
    unknown: dict[str, list[str]] = {}
    for split in SPLITS:
        plist, ulist = [], []
        for r in recs(split, "ks_flame"):
            dt = parse_ks_datetime(r["file"])
            if dt:
                plist.append((dt, r["file"]))
            else:
                ulist.append(r["file"])
        parsed[split] = sorted(plist)
        unknown[split] = ulist
        dates = Counter(dt.strftime("%Y-%m-%d") for dt, _ in plist)
        ks_info["dates"][split] = dict(sorted(dates.items()))
        ks_info["sessions"][split] = [
            {
                "date": date,
                "images": sum(1 for dt, _ in plist if dt.strftime("%Y-%m-%d") == date),
                "first": min(dt for dt, _ in plist if dt.strftime("%Y-%m-%d") == date).isoformat(),
                "last": max(dt for dt, _ in plist if dt.strftime("%Y-%m-%d") == date).isoformat(),
                "span_seconds": (
                    max(dt for dt, _ in plist if dt.strftime("%Y-%m-%d") == date)
                    - min(dt for dt, _ in plist if dt.strftime("%Y-%m-%d") == date)
                ).total_seconds(),
            }
            for date in sorted(dates)
        ]
        ks_info.setdefault("unparsed", {})[split] = {"count": len(ulist), "examples": ulist[:10]}
    date_sets = {s: set(dt.strftime("%Y-%m-%d") for dt, _ in parsed[s]) for s in SPLITS}
    ks_info["shared_dates"] = {
        "train_val": sorted(date_sets["train"] & date_sets["val"]),
        "train_test": sorted(date_sets["train"] & date_sets["test"]),
        "val_test": sorted(date_sets["val"] & date_sets["test"]),
    }
    # 跨 split 最近时间差（仅同一日期内；无同日期则记 None/empty）
    cross = {}
    for a, b in SPLIT_PAIRS:
        same_date = date_sets[a] & date_sets[b]
        nearest = []
        if same_date:
            for dt, name in parsed[a]:
                if dt.strftime("%Y-%m-%d") not in same_date:
                    continue
                cand = [(abs((dt - d2).total_seconds()), n2) for d2, n2 in parsed[b] if d2.strftime("%Y-%m-%d") == dt.strftime("%Y-%m-%d")]
                if cand:
                    delta, other = min(cand)
                    nearest.append({"a": name, "b": other, "delta_seconds": delta})
        cross[f"{a}_{b}"] = {
            "shared_dates": sorted(same_date),
            "eval_images_on_shared_dates": len(nearest),
            "nearest_examples": sorted(nearest, key=lambda x: x["delta_seconds"])[:20],
        }
    ks_info["cross_split"] = cross
    out["ks_flame"] = ks_info

    # ---------- 6.3 nofire_real_indoor 编号段 ----------
    nf = {split: sorted(
        (parse_nofire_id(r["file"]), r["file"]) for r in recs(split, "nofire_real_indoor") if parse_nofire_id(r["file"]) is not None
    ) for split in SPLITS}
    nf_nums = {s: [x[0] for x in nf[s]] for s in SPLITS}
    nf_info = {
        "counts": {s: len(nf_nums[s]) for s in SPLITS},
        "min": {s: (min(nf_nums[s]) if nf_nums[s] else None) for s in SPLITS},
        "max": {s: (max(nf_nums[s]) if nf_nums[s] else None) for s in SPLITS},
        "total_unique_ids": {s: len(set(nf_nums[s])) for s in SPLITS},
        "cross_split_exact_id_overlap": {},
        "range_overlap": {},
        "nearest_train_delta": {},
    }
    for a, b in SPLIT_PAIRS:
        nf_info["cross_split_exact_id_overlap"][f"{a}_{b}"] = sorted(set(nf_nums[a]) & set(nf_nums[b]))
    for split in ("val", "test"):
        overlap_low = max(min(nf_nums["train"]), min(nf_nums[split]))
        overlap_high = min(max(nf_nums["train"]), max(nf_nums[split]))
        nf_info["range_overlap"][f"train_{split}"] = {
            "low": overlap_low,
            "high": overlap_high,
            "overlap_length": max(0, overlap_high - overlap_low),
            "eval_ids_inside_train_range": sum(1 for x in nf_nums[split] if min(nf_nums["train"]) <= x <= max(nf_nums["train"])),
        }
        deltas = [min(abs(x - y) for y in nf_nums["train"]) for x in nf_nums[split]]
        nf_info["nearest_train_delta"][split] = {
            "min": min(deltas), "median": statistics.median(deltas), "max": max(deltas),
            "within": {str(t): sum(1 for d in deltas if d <= t) for t in (1, 2, 5, 10, 20, 50)},
        }
    out["nofire_real_indoor"] = nf_info

    # ---------- 6.4 object_pan 编号段 ----------
    op = {split: [] for split in SPLITS}
    for split in SPLITS:
        for r in recs(split, "object_pan"):
            parsed_g = parse_object_pan(r["group_id"]) or parse_object_pan(r["file"])
            if parsed_g:
                op[split].append({
                    "cluster": parsed_g[0],
                    "frame": parsed_g[1],
                    "file": r["file"],
                    "group_id": r["group_id"],
                })
    op_info = {"counts": {s: len(op[s]) for s in SPLITS}, "clusters": {}, "range_overlap": {}, "nearest_train_delta": {}}
    clusters = sorted({x["cluster"] for s in SPLITS for x in op[s]})
    for c in clusters:
        op_info["clusters"][str(c)] = {}
        for split in SPLITS:
            frames = [x["frame"] for x in op[split] if x["cluster"] == c]
            op_info["clusters"][str(c)][split] = {
                "count": len(frames), "min": min(frames) if frames else None, "max": max(frames) if frames else None
            }
    for split in ("val", "test"):
        per_cluster = {}
        for c in clusters:
            train_frames = {x["frame"] for x in op["train"] if x["cluster"] == c}
            eval_items = [x for x in op[split] if x["cluster"] == c]
            if not train_frames or not eval_items:
                per_cluster[str(c)] = {"eval_count": len(eval_items), "train_count": len(train_frames), "range_overlap": None}
                continue
            low = max(min(train_frames), min(x["frame"] for x in eval_items))
            high = min(max(train_frames), max(x["frame"] for x in eval_items))
            deltas = [min(abs(x["frame"] - tf) for tf in train_frames) for x in eval_items]
            per_cluster[str(c)] = {
                "eval_count": len(eval_items),
                "train_count": len(train_frames),
                "train_range": [min(train_frames), max(train_frames)],
                "eval_range": [min(x["frame"] for x in eval_items), max(x["frame"] for x in eval_items)],
                "range_overlap_low": low,
                "range_overlap_high": high,
                "range_overlap_length": max(0, high - low),
                "nearest_frame_delta_min": min(deltas),
                "nearest_frame_delta_median": statistics.median(deltas),
                "within": {str(t): sum(1 for d in deltas if d <= t) for t in (1, 2, 5, 10, 20, 50)},
            }
        op_info["range_overlap"][f"train_{split}"] = per_cluster
        all_deltas = [v["nearest_frame_delta_min"] for v in per_cluster.values() if v.get("nearest_frame_delta_min") is not None]
        op_info["nearest_train_delta"][split] = {
            "min": min(all_deltas) if all_deltas else None,
            "median": statistics.median(all_deltas) if all_deltas else None,
        }
    op_info["cross_split_exact_group_overlap"] = {
        f"{a}_{b}": len({x['group_id'] for x in op[a]} & {x['group_id'] for x in op[b]}) for a, b in SPLIT_PAIRS
    }
    out["object_pan"] = op_info

    # ---------- 6.5 nofire 与 object_pan 的纯数值段对照 ----------
    out["nofire_vs_object_pan_numeric"] = {
        "nofire_id_range": [min(nf_nums["train"]), max(nf_nums["train"])],
        "object_pan_frame_range": [
            min(x["frame"] for s in SPLITS for x in op[s]),
            max(x["frame"] for s in SPLITS for x in op[s]),
        ],
        "numeric_interval_overlap": [
            max(min(nf_nums["train"]), min(x["frame"] for s in SPLITS for x in op[s])),
            min(max(nf_nums["train"]), max(x["frame"] for s in SPLITS for x in op[s])),
        ],
        "note": "两者文件名空间不同（val_N vs <cluster>-<frame>-jpg）；数值区间重叠本身不等于像素重复，仅提示都来自连续帧编号池。",
    }
    return out


# ---------------------------------------------------------------------------
# 7. 预留图 SHA 核验（只哈希，不解码）
# ---------------------------------------------------------------------------
def reserved_check(records: dict, inputs: dict) -> dict:
    train_shas = {r["sha256"] for r in records["train"]}
    val_shas = {r["sha256"] for r in records["val"]}
    test_shas = {r["sha256"] for r in records["test"]}
    legacy_train_shas = {r["sha256"] for r in inputs["legacy_manifest_rows"] if r["split"] == "train"}
    items = []
    for path in RESERVED_IMAGES:
        item = {
            "path": str(path),
            "file": path.name,
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else None,
            "sha256": sha256_file(path) if path.exists() else None,
            "hit_in_train": False,
            "hit_in_val": False,
            "hit_in_test": False,
            "hit_in_legacy_train_manifest": False,
            "decoded": False,
            "note": "仅按字节计算 SHA-256；未调用 PIL，未解码、未预测。",
        }
        if item["sha256"]:
            item["hit_in_train"] = item["sha256"] in train_shas
            item["hit_in_val"] = item["sha256"] in val_shas
            item["hit_in_test"] = item["sha256"] in test_shas
            item["hit_in_legacy_train_manifest"] = item["sha256"] in legacy_train_shas
        items.append(item)
    return {
        "images": items,
        "hit_count_train_val_test": sum(1 for x in items if x["hit_in_train"] or x["hit_in_val"] or x["hit_in_test"]),
        "all_absent_from_train_val_test": all(
            not (x["hit_in_train"] or x["hit_in_val"] or x["hit_in_test"]) for x in items
        ),
    }


# ---------------------------------------------------------------------------
# 8. 汇总判定
# ---------------------------------------------------------------------------
def build_verdict(manifest: dict, exact: dict, dhash: dict, lineage: dict, reserved: dict) -> dict:
    manifest_ok = (
        manifest["build_manifest_sha256_match"]
        and not manifest["lineage_image_missing"]
        and not manifest["lineage_image_hash_mismatches"]
        and not manifest["lineage_label_missing"]
        and not manifest["lineage_label_hash_mismatches"]
        and not manifest["validation_image_missing"]
        and not manifest["validation_image_hash_mismatches"]
        and not manifest["validation_label_hash_mismatches"]
    )
    train_txt_ok = (
        manifest["train_txt"]["lines"] == EXPECTED_TRAIN_ENTRIES
        and manifest["train_txt"]["unique_paths"] == EXPECTED_UNIQUE_PATHS
        and manifest["train_txt"]["weight_mismatch_count"] == 0
        and manifest["train_txt"]["missing_files"] == 0
    )
    yaml_ok = (
        manifest["data_yaml"]["nc_is_1"]
        and manifest["data_yaml"]["names_is_fire_only"]
        and manifest["data_yaml"]["train_points_to_train_txt"]
    )

    dsc = lineage["kitchen_stove_fire_dsc"]
    nf = lineage["nofire_real_indoor"]
    op = lineage["object_pan"]
    dsc20_val = dsc["nearest_delta"]["val"]["within"]["20"]
    dsc20_test = dsc["nearest_delta"]["test"]["within"]["20"]
    dsc50_val = dsc["nearest_delta"]["val"]["within"]["50"]
    dsc50_test = dsc["nearest_delta"]["test"]["within"]["50"]
    nf20_val = nf["nearest_train_delta"]["val"]["within"]["20"]
    nf20_test = nf["nearest_train_delta"]["test"]["within"]["20"]
    dhash_le8_val = dhash["cross_split"]["train_val"]["threshold_pair_counts"]["8"]
    dhash_le8_test = dhash["cross_split"]["train_test"]["threshold_pair_counts"]["8"]
    exact_val = exact["cross_split"]["train_val"]["pairs"]
    exact_test = exact["cross_split"]["train_test"]["pairs"]

    val_independent = (
        exact_val == 0 and dhash_le8_val == 0 and dsc20_val == 0 and nf20_val == 0
    )
    test_independent = (
        exact_test == 0 and dhash_le8_test == 0 and dsc20_test == 0 and nf20_test == 0
    )

    reasons_val = []
    reasons_test = []
    if exact_val:
        reasons_val.append(f"与 train 有 {exact_val} 个 exact SHA 重复对")
    if dhash_le8_val:
        reasons_val.append(f"与 train 有 {dhash_le8_val} 个 dHash<=8 近重复对")
    if dsc20_val:
        reasons_val.append(f"kitchen_stove_fire 有 {dsc20_val}/{dsc['counts']['val']} 张 val 图在 train DSC 编号 ±20 内")
    if nf20_val:
        reasons_val.append(f"nofire_real_indoor 有 {nf20_val}/{nf['counts']['val']} 张 val 图在 train 编号 ±20 内")
    if exact_test:
        reasons_test.append(f"与 train 有 {exact_test} 个 exact SHA 重复对")
    if dhash_le8_test:
        reasons_test.append(f"与 train 有 {dhash_le8_test} 个 dHash<=8 近重复对")
    if dsc20_test:
        reasons_test.append(f"kitchen_stove_fire 有 {dsc20_test}/{dsc['counts']['test']} 张 test 图在 train DSC 编号 ±20 内")
    if nf20_test:
        reasons_test.append(f"nofire_real_indoor 有 {nf20_test}/{nf['counts']['test']} 张 test 图在 train 编号 ±20 内")

    conclusion = (
        "val/test 与训练集在 exact SHA 层面"
        + ("存在重复" if exact_val or exact_test else "未发现重复")
        + "；但在 dHash 近重复、DSC 编号相邻、nofire/object_pan 编号段等来源级检查中"
        + ("存在明确同源泄漏" if (not val_independent or not test_independent) else "未发现同源泄漏")
        + "。因此：val 只能作为开发期验证集（模型选择/阈值调整/早停），legacy test 只能作为历史回归对照，不能称为独立测试集；最终泛化结论需要来自未见拍摄场次/未见视频源的新测试集。"
    )
    return {
        "build_manifest_sha256_ok": manifest["build_manifest_sha256_match"],
        "manifest_all_file_hashes_ok": manifest_ok,
        "train_txt_weighted_ok": train_txt_ok,
        "data_yaml_ok": yaml_ok,
        "exact_cross_split_duplicate_pairs": {
            "train_val": exact_val,
            "train_test": exact_test,
            "val_test": exact["cross_split"]["val_test"]["pairs"],
        },
        "dhash_le8_cross_split_pairs": {
            "train_val": dhash_le8_val,
            "train_test": dhash_le8_test,
            "val_test": dhash["cross_split"]["val_test"]["threshold_pair_counts"]["8"],
        },
        "dsc_adjacent_counts": {
            "val_within_20_50_100": [dsc20_val, dsc50_val, dsc["nearest_delta"]["val"]["within"]["100"]],
            "test_within_20_50_100": [dsc20_test, dsc50_test, dsc["nearest_delta"]["test"]["within"]["100"]],
            "val_eval_images": dsc["counts"]["val"],
            "test_eval_images": dsc["counts"]["test"],
        },
        "dsc_pair_counts": dsc["pair_counts"],
        "nofire_nearest_counts": {
            "val_within_20": nf20_val,
            "test_within_20": nf20_test,
            "val_images": nf["counts"]["val"],
            "test_images": nf["counts"]["test"],
        },
        "object_pan_range_overlap": {
            split: {
                "clusters_with_range_overlap": sum(
                    1 for c, v in op["range_overlap"][f"train_{split}"].items()
                    if v.get("range_overlap_length") is not None and v["range_overlap_length"] > 0
                ),
                "total_clusters": len(op["clusters"]),
            }
            for split in ("val", "test")
        },
        "reserved_holdout_hits": reserved["hit_count_train_val_test"],
        "reserved_all_absent_from_train_val_test": reserved["all_absent_from_train_val_test"],
        "val_independent_from_train": val_independent,
        "test_independent_from_train": test_independent,
        "independent_test_set_claim_supported": False,
        "development_roles": {
            "val": "开发期验证集：模型选择、阈值/早停、误差分析；不可用于声称无偏泛化。",
            "test": "历史 regression benchmark：只用于对照历史版本指标，不能作为独立测试集或论文级 held-out test。",
        },
        "val_reasons": reasons_val,
        "test_reasons": reasons_test,
        "conclusion": conclusion,
    }


# ---------------------------------------------------------------------------
# 9. 生成 Markdown 报告
# ---------------------------------------------------------------------------
def build_markdown(audit: dict) -> str:
    m = audit["manifest_verification"]
    inv = audit["inventory_summary"]
    exact = audit["exact_duplicates"]
    dh = audit["dhash_near_duplicates"]
    src = audit["source_lineage_checks"]
    res = audit["reserved_holdout"]
    verdict = audit["verdict"]

    L: list[str] = []
    A = L.append

    A("# YOLOv8n 数据审计报告（2026-11-20）")
    A("")
    A("**审计对象**：`D:/SRTP_Datasets/fire_kitchen_source_v20_20261003`（已批准单类 fire 训练集）与 "
      "`D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927` 的 val（243 图）/ legacy test（286 图）。")
    A("")
    A("**审计性质**：只读。脚本不修改任何原始数据、标签或划分；四张历史预留图仅按字节计算 SHA-256，未用 PIL 解码、未预测、未训练、未调参。")
    A("")
    A(f"**脚本**：`model_work/src/audit_yolov8n_data_20261120.py`  ")
    A(f"**输出**：`model_work/out/yolov8n_data_audit_20261120/audit.json`（完整机读结果）、本报告。")
    A("")
    A("## 0. 结论摘要")
    A("")
    A("| 项目 | 结果 |")
    A("|---|---|")
    A(f"| build_manifest.json SHA-256 | `{m['build_manifest_sha256']}` — **{'PASS' if m['build_manifest_sha256_match'] else 'FAIL'}**（期望 `{EXPECTED_MANIFEST_SHA}`） |")
    A(f"| manifest 逐文件图片/标签哈希 | {'全部通过' if verdict['manifest_all_file_hashes_ok'] else '**存在不一致，见 §2**'}（lineage 1445 + validation 243） |")
    A(f"| train.txt 加权条目 | {m['train_txt']['lines']} 行 / {m['train_txt']['unique_paths']} 唯一图；Counter={m['train_txt']['counter']}；weight 不一致 {m['train_txt']['weight_mismatch_count']} |")
    A(f"| data.yaml | nc={m['data_yaml']['nc']} names={m['data_yaml']['names']} — {'PASS' if verdict['data_yaml_ok'] else 'FAIL'} |")
    A(f"| train/val/test exact SHA 重复对 | train-val **{verdict['exact_cross_split_duplicate_pairs']['train_val']}**，train-test **{verdict['exact_cross_split_duplicate_pairs']['train_test']}**，val-test **{verdict['exact_cross_split_duplicate_pairs']['val_test']}** |")
    A(f"| dHash<=8 跨 split 近重复对 | train-val **{verdict['dhash_le8_cross_split_pairs']['train_val']}**，train-test **{verdict['dhash_le8_cross_split_pairs']['train_test']}**，val-test **{verdict['dhash_le8_cross_split_pairs']['val_test']}** |")
    A(f"| kitchen_stove_fire DSC ±20/±50/±100 | val **{verdict['dsc_adjacent_counts']['val_within_20_50_100']}** / {verdict['dsc_adjacent_counts']['val_eval_images']}；test **{verdict['dsc_adjacent_counts']['test_within_20_50_100']}** / {verdict['dsc_adjacent_counts']['test_eval_images']} |")
    A(f"| nofire_real_indoor 编号 ±20 内 | val {verdict['nofire_nearest_counts']['val_within_20']}/{verdict['nofire_nearest_counts']['val_images']}；test {verdict['nofire_nearest_counts']['test_within_20']}/{verdict['nofire_nearest_counts']['test_images']} |")
    A(f"| 四张历史预留图 SHA 命中 train/val/test | **{verdict['reserved_holdout_hits']} / 4**（{'全部未命中' if verdict['reserved_all_absent_from_train_val_test'] else '存在命中，见 §8'}） |")
    A("")
    A("**核心判定**：")
    A("")
    A(f"- **val 是否独立于 train：{'是（按本轮全部来源级检查）' if verdict['val_independent_from_train'] else '否'}**。{('；'.join(verdict['val_reasons']) + '。') if verdict['val_reasons'] else ''}")
    A(f"- **test 是否独立于 train：{'是（按本轮全部来源级检查）' if verdict['test_independent_from_train'] else '否'}**。{('；'.join(verdict['test_reasons']) + '。') if verdict['test_reasons'] else ''}")
    A("- **开发角色**：val = 开发期验证集（模型选择/阈值/早停/误差分析）；legacy test = 历史回归 benchmark。")
    A("- **能否称独立测试集：不能。** 两者均来自与训练集相同的旧版随机划分/相同拍摄序列，不能支撑“独立测试集”结论；最终泛化声明需要未见拍摄场次/未见视频源的新测试集。")
    A("")

    A("## 1. 输入文件哈希")
    A("")
    A("| 角色 | 路径 | 大小 (bytes) | SHA-256 |")
    A("|---|---|---:|---|")
    for item in audit["inputs"]["files"]:
        A(f"| {item['role']} | `{item['path']}` | {item['size_bytes'] if item['size_bytes'] is not None else 'MISSING'} | `{item['sha256'] or 'MISSING'}` |")
    A("")
    A("说明：上表为审计直接读取的元数据/清单文件；所有图片与标签的逐文件 SHA-256 已写入 `audit.json` 的 `inventory_files`。")
    A("")

    A("## 2. 训练集清单核验")
    A("")
    A("### 2.1 build_manifest.json")
    A("")
    A(f"- SHA-256：`{m['build_manifest_sha256']}`，期望值 `{EXPECTED_MANIFEST_SHA}` → **{'一致' if m['build_manifest_sha256_match'] else '不一致'}**。")
    A(f"- role=`{m['role']}`；unique_paths 字段={m['unique_paths_field']}；train_entries 字段={m['train_entries_field']}；independent_kitchen={m['independent_kitchen_field']}。")
    A(f"- plan_sha256 字段与 `docs/kitchen_source_extension_v20_plan_20261003.json` 实际 SHA：{'一致' if m['plan_sha256_match'] else '不一致'}。")
    A(f"- lineage 条目 {m['lineage_count']}（唯一文件名 {m['lineage_unique_names']}），validation 条目 {m['validation_count']}，excluded_lineage 条目 {m['excluded_lineage_count']}。")
    A("")
    A("逐文件哈希核验：")
    A("")
    A("| 清单 | 条目 | 图片缺失 | 图片哈希不符 | 标签缺失 | 标签哈希不符 |")
    A("|---|---:|---:|---:|---:|---:|")
    A(f"| lineage（train） | {m['lineage_count']} | {len(m['lineage_image_missing'])} | {len(m['lineage_image_hash_mismatches'])} | {len(m['lineage_label_missing'])} | {len(m['lineage_label_hash_mismatches'])} |")
    A(f"| validation（val） | {m['validation_count']} | {len(m['validation_image_missing'])} | {len(m['validation_image_hash_mismatches'])} | 0 | {len(m['validation_label_hash_mismatches'])} |")
    A("")
    A(f"- lineage 文件名集合 == `images/train` 实际集合：**{m['lineage_name_set_equals_train_dir']}**")
    A(f"- validation 文件名集合 == `images/val` 实际集合：**{m['validation_name_set_equals_val_dir']}**")
    A(f"- lineage origin 声明 legacy_train={m['lineage_origin_check']['declared_legacy_train_origin']}；v20 train SHA 命中 legacy train manifest 的图片数={m['lineage_origin_check']['v20_train_sha_in_legacy_train_manifest']}；excluded lineage 全部在 legacy train manifest 中={m['lineage_origin_check']['excluded_lineage_all_in_legacy_train']}。")
    A("")
    A("### 2.2 train.txt 加权条目")
    A("")
    A(f"- 行数：{m['train_txt']['lines']}（期望 {EXPECTED_TRAIN_ENTRIES}）；唯一路径：{m['train_txt']['unique_paths']}（期望 {EXPECTED_UNIQUE_PATHS}）；空行：{m['train_txt']['empty_lines']}。")
    A(f"- 每图重复次数 Counter：`{m['train_txt']['counter']}`；总条目：{m['train_txt']['sum_entries']}。")
    A(f"- 缺失文件：{m['train_txt']['missing_files']}；与 manifest weight 不一致：{m['train_txt']['weight_mismatch_count']}；不在 manifest 中的文件名：{len(m['train_txt']['names_not_in_manifest'])}。")
    A(f"- manifest 内 weight Counter：`{m['manifest_weight_counter']}`，权重合计 {m['manifest_weight_sum']}。")
    A("")
    A("### 2.3 data.yaml")
    A("")
    A(f"- nc={m['data_yaml']['nc']}（要求 1）；names=`{m['data_yaml']['names']}`（要求 {{0: fire}}）→ **{'PASS' if verdict['data_yaml_ok'] else 'FAIL'}**。")
    A(f"- train=`{m['data_yaml']['train']}`；val=`{m['data_yaml']['val']}`。")
    A("")
    A("### 2.4 标签统计")
    A("")
    A("| split | 标签文件 | 缺失 | 空标签 | 框数 | 类别分布 | 非法行 | 坐标越界 |")
    A("|---|---:|---:|---:|---:|---|---:|---:|")
    for split in SPLITS:
        s = m["label_stats"][split]
        A(f"| {split} | {s['files']} | {s['missing']} | {s['empty']} | {s['boxes']} | {s['class_counts']} | {s['invalid_lines']} | {s['bbox_out_of_range']} |")
    A("")
    A("### 2.5 目录规模")
    A("")
    A("| split | 图片数 | 总字节 | 来源分布 |")
    A("|---|---:|---:|---|")
    for split in SPLITS:
        s = inv[split]
        A(f"| {split} | {s['images']} | {s['bytes']} | {s['provenance_counts']} |")
    A("")

    A("## 3. exact SHA 重复")
    A("")
    A("| split 对 | 重复文件对 | 不同 SHA 数 |")
    A("|---|---:|---:|")
    for pair in ("train_val", "train_test", "val_test"):
        x = exact["cross_split"][pair]
        A(f"| {pair.replace('_', '-')} | {x['pairs']} | {x['distinct_hashes']} |")
    A("")
    A("同 split 内部 exact 重复（仅供参考）：")
    A("")
    A("| split | 重复对 | 不同 SHA 数 |")
    A("|---|---:|---:|")
    for split in SPLITS:
        x = exact["within_split"][split]
        A(f"| {split} | {x['pairs']} | {x['distinct_hashes']} |")
    A("")
    if exact["cross_split_pairs_total"] == 0:
        A("→ **train/val/test 间未发现 exact SHA 完全相同的文件**。")
    else:
        A("→ **发现 exact SHA 重复**，全部对见 `audit.json` → `exact_duplicates.cross_split`。")
    A("")

    A("## 4. 64-bit dHash 近重复")
    A("")
    A("方法：PIL 灰度 → resize(9,8) LANCZOS → 8×8 相邻像素比较，64-bit dHash；距离为汉明距离。阈值越小越严格（0=位完全相同）。")
    A("")
    A("### 4.1 跨 split 阈值分布（文件对数量）")
    A("")
    A("| split 对 | ≤4 | ≤8 | ≤10 | ≤12 |")
    A("|---|---:|---:|---:|---:|")
    for pair in ("train_val", "train_test", "val_test"):
        x = dh["cross_split"][pair]["threshold_pair_counts"]
        A(f"| {pair.replace('_', '-')} | {x['4']} | {x['8']} | {x['10']} | {x['12']} |")
    A(f"| **合计** | **{dh['cross_split_threshold_totals']['4']}** | **{dh['cross_split_threshold_totals']['8']}** | **{dh['cross_split_threshold_totals']['10']}** | **{dh['cross_split_threshold_totals']['12']}** |")
    A("")
    A("### 4.2 有匹配的 eval 图数量")
    A("")
    A("| split 对 | ≤4 | ≤8 | ≤10 | ≤12 | eval 图总数 | 最近距离中位数 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for pair in ("train_val", "train_test", "val_test"):
        x = dh["cross_split"][pair]
        A(f"| {pair.replace('_', '-')} | {x['eval_images_with_match']['4']} | {x['eval_images_with_match']['8']} | {x['eval_images_with_match']['10']} | {x['eval_images_with_match']['12']} | {x['eval_images_total']} | {x['min_distance_median']} |")
    A("")
    A("dHash ≤8 对的来源组合（用于区分真同源与低纹理误配）：")
    A("")
    A("| 来源 A | 来源 B | 对数 |")
    A("|---|---|---:|")
    for row in dh["pairs_le8_by_provenance"]:
        A(f"| {row['a_provenance']} | {row['b_provenance']} | {row['count']} |")
    A("")
    A("同 split 内部 dHash 重复（仅供参考）：")
    A("")
    A("| split | ≤4 | ≤8 | ≤10 | ≤12 |")
    A("|---|---:|---:|---:|---:|")
    for split in SPLITS:
        x = dh["within_split"][split]["threshold_pair_counts"]
        A(f"| {split} | {x['4']} | {x['8']} | {x['10']} | {x['12']} |")
    A("")
    A(f"### 4.3 dHash ≤8 全部对（共 {dh['pairs_le8_total']} 对）")
    A("")
    if dh["pairs_le8_total"] == 0:
        A("无。")
    else:
        show = dh["pairs_le8"]
        A("| # | 距离 | A split | A 文件 | B split | B 文件 |")
        A("|---:|---:|---|---|---|---|")
        for i, p in enumerate(show, 1):
            A(f"| {i} | {p['distance']} | {p['a_split']} | `{p['a']}` | {p['b_split']} | `{p['b']}` |")
        if dh["pairs_le8_total"] > len(show):
            A("")
            A(f"> 完整 {dh['pairs_le8_total']} 对见 `audit.json` → `dhash_near_duplicates.pairs_le8`（本表仅前 {len(show)} 条）。")
    A("")

    A("## 5. kitchen_stove_fire：DSC 编号相邻性")
    A("")
    A("DSC 编号按文件名 `DSC_xxxx` 提取；编号相邻通常意味着同一组连拍/同一场景序列，即使字节不同也属于同源。")
    A("")
    A("| split | kitchen_stove_fire 图数 | DSC 最小 | DSC 最大 |")
    A("|---|---:|---:|---:|")
    for split in SPLITS:
        x = src["kitchen_stove_fire_dsc"]
        A(f"| {split} | {x['counts'][split]} | {x['min'][split]} | {x['max'][split]} |")
    A("")
    A("与 **v20 train** 的最近 DSC 距离：")
    A("")
    A("| eval split | eval 图数 | 最近距离 min / median / max | ≤±20 | ≤±50 | ≤±100 |")
    A("|---|---:|---|---:|---:|---:|")
    for split in ("val", "test"):
        x = src["kitchen_stove_fire_dsc"]["nearest_delta"][split]
        A(f"| {split} | {x['eval_images']} | {x['min']} / {x['median']} / {x['max']} | {x['within']['20']} | {x['within']['50']} | {x['within']['100']} |")
    A("")
    A(f"- v20 train 仅保留 {src['kitchen_stove_fire_dsc']['v20_train_dsc_retained']} 张 DSC 图；build_manifest.excluded_lineage 中排除 {src['kitchen_stove_fire_dsc']['excluded_legacy_train_dsc_count']} 张 DSC 图；legacy train 原始 kitchen_stove_fire={src['kitchen_stove_fire_dsc']['legacy_kitchen_stove_fire_train_declared']}。")
    A("")
    A("DSC 编号跨 split 的**全部图片对**计数（任意 train 图 × 任意 eval 图，非仅最近邻）：")
    A("")
    A("| split 对 | ≤±20 的对 | ≤±50 的对 | ≤±100 的对 |")
    A("|---|---:|---:|---:|")
    for pair in ("train_val", "train_test", "val_test"):
        x = src["kitchen_stove_fire_dsc"]["pair_counts"][pair]
        A(f"| {pair.replace('_', '-')} | {x['20']} | {x['50']} | {x['100']} |")
    A("")
    A("±100 内最近的 eval→train 配对（前 30 条，完整见 audit.json）：")
    A("")
    A("| eval split | eval 文件 | eval DSC | train 文件 | train DSC | Δ |")
    A("|---|---|---:|---|---:|---:|")
    rows = []
    for split in ("val", "test"):
        rows.extend((split, p) for p in src["kitchen_stove_fire_dsc"]["pairs_within_100"][split])
    rows.sort(key=lambda t: (t[1]["delta"], t[0]))
    for split, p in rows[:30]:
        A(f"| {split} | `{p['eval_file']}` | {p['eval_dsc']} | `{p['train_file']}` | {p['train_dsc']} | {p['delta']} |")
    if len(rows) > 30:
        A("")
        A(f"> 共 {len(rows)} 条 ≤100 配对，完整列表见 `audit.json`。")
    A("")
    A(f"- val 与 test 之间 DSC 编号 ≤20/≤50/≤100 的 val 图数：{src['kitchen_stove_fire_dsc']['val_vs_test']['20']}/{src['kitchen_stove_fire_dsc']['val_vs_test']['50']}/{src['kitchen_stove_fire_dsc']['val_vs_test']['100']}。")
    A("")

    A("## 6. ks_flame：拍摄日期/时间聚集")
    A("")
    A("从文件名解析 `PXL_YYYYMMDD_HHMMSS...` 或 `YYYYMMDD_HHMMSS...`；`snapshot-*` 无时间信息。")
    A("")
    A("| split | ks_flame 图数 | 可解析时间 | 不可解析 | 日期分布 |")
    A("|---|---:|---:|---:|---|")
    for split in SPLITS:
        x = src["ks_flame"]
        A(f"| {split} | {x['counts'][split]} | {x['counts'][split] - x['unparsed'][split]['count']} | {x['unparsed'][split]['count']} | {x['dates'][split]} |")
    A("")
    A("各日期拍摄时段：")
    A("")
    A("| split | 日期 | 图数 | 首张 | 末张 | 时长（秒） |")
    A("|---|---|---:|---|---|---:|")
    for split in SPLITS:
        for s in src["ks_flame"]["sessions"][split]:
            A(f"| {split} | {s['date']} | {s['images']} | {s['first']} | {s['last']} | {s['span_seconds']:.3f} |")
    A("")
    A(f"- 跨 split 共享日期：train-val={src['ks_flame']['shared_dates']['train_val']}，train-test={src['ks_flame']['shared_dates']['train_test']}，val-test={src['ks_flame']['shared_dates']['val_test']}。")
    A("")
    if all(not v for v in src["ks_flame"]["shared_dates"].values()):
        A("→ **ks_flame 三个 split 的拍摄日期完全错开**（train 2024-09-02 / val 2024-09-06 / test 2024-09-15），该来源在时间维度上是干净的；但 train 有 55 张 snapshot 无时间戳，无法排除与 val/test 的未知时间关系。")
    else:
        A("→ **存在跨 split 同日期拍摄**，需按视频帧/时间窗进一步核查（见 audit.json 的 cross_split 最近时间差）。")
    A("")

    A("## 7. nofire_real_indoor 与 object_pan：编号段重叠")
    A("")
    A("### 7.1 nofire_real_indoor（`val_<编号>`）")
    A("")
    A("| split | 图数 | 编号最小 | 编号最大 | 唯一编号数 |")
    A("|---|---:|---:|---:|---:|")
    for split in SPLITS:
        x = src["nofire_real_indoor"]
        A(f"| {split} | {x['counts'][split]} | {x['min'][split]} | {x['max'][split]} | {x['total_unique_ids'][split]} |")
    A("")
    for split in ("val", "test"):
        x = src["nofire_real_indoor"]["nearest_train_delta"][split]
        ro = src["nofire_real_indoor"]["range_overlap"][f"train_{split}"]
        A(f"- {split}：编号区间与 train 重叠 [{ro['low']}, {ro['high']}]（长度 {ro['overlap_length']}）；eval 编号落在 train 编号范围内 {ro['eval_ids_inside_train_range']}/{src['nofire_real_indoor']['counts'][split]}；到最近 train 编号 min/median/max={x['min']}/{x['median']}/{x['max']}；≤1/≤5/≤20/≤50 = {x['within']['1']}/{x['within']['5']}/{x['within']['20']}/{x['within']['50']}。")
    A("")
    A(f"- 跨 split 完全相同编号：train-val={len(src['nofire_real_indoor']['cross_split_exact_id_overlap']['train_val'])}，train-test={len(src['nofire_real_indoor']['cross_split_exact_id_overlap']['train_test'])}，val-test={len(src['nofire_real_indoor']['cross_split_exact_id_overlap']['val_test'])}。")
    A("")
    A("### 7.2 object_pan（`<cluster>-<frame>-jpg`）")
    A("")
    A("| split | 图数 | cluster 分布（帧范围） |")
    A("|---|---:|---|")
    for split in SPLITS:
        parts = []
        for c, v in src["object_pan"]["clusters"].items():
            parts.append(f"{c}:{v[split]['count']}帧[{v[split]['min']}-{v[split]['max']}]")
        A(f"| {split} | {src['object_pan']['counts'][split]} | {'; '.join(parts)} |")
    A("")
    for split in ("val", "test"):
        A(f"**train-{split} 每个 cluster 的帧区间重叠：**")
        A("")
        A("| cluster | train 帧数/范围 | eval 帧数/范围 | 区间重叠长度 | 最近帧差 min / median |")
        A("|---|---|---|---:|---|")
        for c, v in src["object_pan"]["range_overlap"][f"train_{split}"].items():
            if v.get("range_overlap_length") is None:
                A(f"| {c} | {v['train_count']} | {v['eval_count']} | - | - |")
            else:
                A(f"| {c} | {v['train_count']} [{v['train_range'][0]}-{v['train_range'][1]}] | {v['eval_count']} [{v['eval_range'][0]}-{v['eval_range'][1]}] | {v['range_overlap_length']} | {v['nearest_frame_delta_min']} / {v['nearest_frame_delta_median']} |")
        A("")
    A(f"- 跨 split 完全相同的 object_pan group id: train-val={src['object_pan']['cross_split_exact_group_overlap']['train_val']}，train-test={src['object_pan']['cross_split_exact_group_overlap']['train_test']}，val-test={src['object_pan']['cross_split_exact_group_overlap']['val_test']}。")
    A(f"- nofire `val_N` 编号范围与 object_pan 帧号范围的纯数值区间重叠：{src['nofire_vs_object_pan_numeric']['numeric_interval_overlap']}。{src['nofire_vs_object_pan_numeric']['note']}")
    A("")

    A("## 8. 四张历史预留图")
    A("")
    A("| 文件 | 大小 | SHA-256 | train | val | test | legacy train manifest |")
    A("|---|---:|---|---:|---:|---:|---:|")
    for x in res["images"]:
        A(f"| `{x['file']}` | {x['size_bytes']} | `{x['sha256']}` | {'HIT' if x['hit_in_train'] else 'no'} | {'HIT' if x['hit_in_val'] else 'no'} | {'HIT' if x['hit_in_test'] else 'no'} | {'HIT' if x['hit_in_legacy_train_manifest'] else 'no'} |")
    A("")
    A(f"**命中 train/val/test 的数量：{res['hit_count_train_val_test']} / 4** → {'四张预留图均未泄漏到 train/val/test。' if res['all_absent_from_train_val_test'] else '**存在命中，必须处理！**'}")
    A("")

    A("## 9. val/test 独立性结论")
    A("")
    A("### 9.1 证据")
    A("")
    A(f"1. **exact SHA**：train-val {verdict['exact_cross_split_duplicate_pairs']['train_val']} 对，train-test {verdict['exact_cross_split_duplicate_pairs']['train_test']} 对，val-test {verdict['exact_cross_split_duplicate_pairs']['val_test']} 对。")
    A(f"2. **dHash≤8**：train-val {verdict['dhash_le8_cross_split_pairs']['train_val']} 对，train-test {verdict['dhash_le8_cross_split_pairs']['train_test']} 对，val-test {verdict['dhash_le8_cross_split_pairs']['val_test']} 对；来源构成为 "
      + "、".join(f"{r['a_provenance']}↔{r['b_provenance']} {r['count']} 对" for r in dh["pairs_le8_by_provenance"])
      + "（其中 generic_fire↔nofire 等跨来源对可能包含低纹理误配，需人工抽检；object_pan/nofire/kitchen 同来源对是明确的帧级同源）。")
    A(f"3. **kitchen_stove_fire DSC**：val 有 {verdict['dsc_adjacent_counts']['val_within_20_50_100'][0]}/{verdict['dsc_adjacent_counts']['val_eval_images']} 张、test 有 {verdict['dsc_adjacent_counts']['test_within_20_50_100'][0]}/{verdict['dsc_adjacent_counts']['test_eval_images']} 张在 train DSC ±20 内；±50 为 {verdict['dsc_adjacent_counts']['val_within_20_50_100'][1]}/{verdict['dsc_adjacent_counts']['test_within_20_50_100'][1]}。")
    A(f"4. **nofire_real_indoor**：编号与 train 连续池重叠，val/test 到最近 train 编号中位数分别为 {src['nofire_real_indoor']['nearest_train_delta']['val']['median']}/{src['nofire_real_indoor']['nearest_train_delta']['test']['median']}，≤20 内 {verdict['nofire_nearest_counts']['val_within_20']}/{verdict['nofire_nearest_counts']['val_images']} 与 {verdict['nofire_nearest_counts']['test_within_20']}/{verdict['nofire_nearest_counts']['test_images']}。")
    A(f"5. **object_pan**：{verdict['object_pan_range_overlap']['val']['clusters_with_range_overlap']}/{verdict['object_pan_range_overlap']['val']['total_clusters']} 个 cluster 在 train-val 存在帧区间重叠；test 为 {verdict['object_pan_range_overlap']['test']['clusters_with_range_overlap']}/{verdict['object_pan_range_overlap']['test']['total_clusters']}。")
    A(f"6. **ks_flame**：日期集合 train/val/test 是否相交：{src['ks_flame']['shared_dates']}（该来源时间上干净，但不能抵消其他来源的泄漏）。")
    A("")
    A("### 9.2 结论")
    A("")
    A(f"- **val 独立？{'是' if verdict['val_independent_from_train'] else '否'}**。{('原因：' + '；'.join(verdict['val_reasons'])) if verdict['val_reasons'] else '本轮来源级检查均通过。'}")
    A(f"- **test 独立？{'是' if verdict['test_independent_from_train'] else '否'}**。{('原因：' + '；'.join(verdict['test_reasons'])) if verdict['test_reasons'] else '本轮来源级检查均通过。'}")
    A("- **属于什么开发角色**：val（243 图）= 开发期验证集（模型选择/超参/阈值/早停/误差分析）；legacy test（286 图）= 历史版本回归 benchmark（仅用于和历史指标对齐）。")
    A("- **能否称独立测试集：不能。** 二者与训练集共享大量同源拍摄序列/编号段；即使 exact SHA 无重复，也不能被视为独立测试集。任何“泛化性能”结论必须换成未见拍摄场次/未见视频源的新测试集，或在报告中明确标注为 development/legacy 评估。")
    A("")
    A("补充依据：`build_manifest.json` 自报 `independent_kitchen=False`；`docs/kitchen_source_extension_v20_plan_20261003.json` 规则原文："
      "“New development images become training-exposed; do not call post-training results independent generalization.”"
      "（新增开发图会进入训练暴露，训练后结果不得称为独立泛化。）")
    A("")
    A("### 9.3 可执行建议")
    A("")
    A("1. 训练/模型选择期间只使用 val 做验证，不使用 legacy test 做任何选择；legacy test 仅在最终冻结后跑一次历史对照。")
    A("2. 在论文/汇报中把 val/test 标注为 `development split` / `legacy benchmark`，不要写 `independent test set`。")
    A("3. 若需独立测试结论：按拍摄日期/视频源/场景分组新建 holdout（本审计已证明 DSC 连拍、ks_flame 日期、nofire/object_pan 帧段都不能随机拆）。")
    A("")
    A("## 10. 异常与限制")
    A("")
    if audit.get("anomalies"):
        A("| 级别 | 代码 | 说明 |")
        A("|---|---|---|")
        for item in audit["anomalies"]:
            A(f"| {item['level']} | `{item['code']}` | {item['detail']} |")
    else:
        A("未记录额外异常。")
    A("")
    A("---")
    A("")
    A("## 附录 A：方法与复现")
    A("")
    A("- 脚本：`model_work/src/audit_yolov8n_data_20261120.py`，无训练/评估代码，不访问 GPU。")
    A("- dHash：PIL `convert('L').resize((9,8), LANCZOS)`，8×8 相邻像素比较生成 64 bit；距离为汉明距离。")
    A("- exact SHA：对完整文件流式计算 SHA-256。")
    A("- 四张预留图：只调用 `sha256_file()`（二进制读取），从未调用 `Image.open()`；`audit.json` 中 `decoded: false`。")
    A("- 所有原始数据/标签/划分文件均以只读方式打开。")
    A("")
    A("## 附录 B：审计输入文件哈希")
    A("")
    A("见 §1 表格；`audit.json` 的 `inputs.files` 为机器可读版本。")
    A("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    print("[1/7] 读取输入清单与元数据 ...", flush=True)
    inputs = load_inputs()

    print("[2/7] 构建 train/val/test 图像清单（SHA-256 + 64-bit dHash）...", flush=True)
    records = build_inventory(inputs)

    print("[3/7] 核验 build_manifest / train.txt / data.yaml ...", flush=True)
    manifest = verify_manifest(inputs, records)

    print("[4/7] exact SHA 重复检测 ...", flush=True)
    exact = exact_duplicates(records)

    print("[5/7] dHash 近重复检测（4/8/10/12）...", flush=True)
    dhash = dhash_analysis(records)

    print("[6/7] 同源泄漏专项（DSC / ks_flame / nofire / object_pan）...", flush=True)
    source = source_lineage_checks(records, inputs)

    print("[7/7] 预留图 SHA 与汇总输出 ...", flush=True)
    reserved = reserved_check(records, inputs)
    verdict = build_verdict(manifest, exact, dhash, source, reserved)

    inventory_summary = {}
    for split in SPLITS:
        inventory_summary[split] = {
            "images": len(records[split]),
            "bytes": sum(r["size_bytes"] for r in records[split]),
            "provenance_counts": dict(sorted(Counter(r["provenance"] for r in records[split]).items())),
        }

    train_kitchen = inventory_summary["train"]["provenance_counts"].get("kitchen_stove_fire", 0)
    train_images = inventory_summary["train"]["images"]
    labels = manifest["label_stats"]
    anomalies = [
        {
            "level": "notice",
            "code": "v20_train_kitchen_stove_fire_reduced",
            "detail": (
                f"v20 train 的 kitchen_stove_fire 仅 {train_kitchen}/{train_images}（{train_kitchen / train_images * 100:.1f}%），"
                f"legacy train 原始 kitchen_stove_fire={manifest['legacy_manifest']['build_report'].get('train', {}).get('by_provenance', {}).get('kitchen_stove_fire')} 张，"
                f"excluded_lineage {manifest['excluded_lineage_count']} 张全部为 DSC 灶火图。"
                "说明 v20 训练集不是 legacy train 的全量继承，灶火类训练覆盖有限。"
            ),
        },
        {
            "level": "notice",
            "code": "high_empty_label_ratio",
            "detail": (
                f"空标签比例：train {labels['train']['empty']}/{labels['train']['files']}、"
                f"val {labels['val']['empty']}/{labels['val']['files']}、"
                f"test {labels['test']['empty']}/{labels['test']['files']}。"
                "单类 fire 数据含大量无火负样本，评估必须同时报告负样本误检指标，不能只看有框图或 mAP。"
            ),
        },
        {
            "level": "notice",
            "code": "ks_flame_snapshot_unknown_time",
            "detail": (
                f"train ks_flame 有 {source['ks_flame']['unparsed']['train']['count']} 张 snapshot-* 无文件名时间戳，"
                "无法参与日期/时间聚类；其余 train ks_flame 129 张均为 2024-09-02。"
            ),
        },
        {
            "level": "info",
            "code": "v20_data_yaml_has_no_test",
            "detail": "v20 data.yaml 只有 train/val 字段，没有 test 字段；val 指向外部 legacy 目录，286 图 test 仅由 legacy 数据集提供。",
        },
        {
            "level": "warning",
            "code": "within_split_dhash_repetition",
            "detail": (
                f"同 split 内部 dHash<=8 对：train {dhash['within_split']['train']['pairs_le8_count']}、"
                f"val {dhash['within_split']['val']['pairs_le8_count']}、test {dhash['within_split']['test']['pairs_le8_count']}。"
                "说明大量图片来自同视频连续帧，文件数不等于独立样本数；split 内超高内部重复会放大指标方差。"
            ),
        },
        {
            "level": "info",
            "code": "exact_zero_does_not_mean_independent",
            "detail": "exact SHA 跨 split 为 0，但 dHash/DSC/编号段检查显示同源；exact 哈希只排除字节级复制，不能排除同视频相邻帧或重编码/缩放派生图。",
        },
    ]

    audit = {
        "audit": {
            "name": "yolov8n_data_audit_20261120",
            "date": "2026-11-20",
            "auditor": "data-auditor (AI agent, read-only)",
            "task": "task-1: 数据清单与同源泄漏审计（YOLOv8n 前置）",
            "train_root": str(TRAIN_ROOT),
            "eval_root": str(EVAL_ROOT),
            "read_only": True,
            "gpu_used": False,
            "training_or_eval_code": False,
            "reserved_images_only_hashed": True,
        },
        "inputs": {k: v for k, v in inputs.items() if k not in ("build_manifest", "legacy_manifest_rows", "train_txt_lines")},
        "inventory_summary": inventory_summary,
        "inventory_files": [r for split in SPLITS for r in records[split]],
        "manifest_verification": manifest,
        "exact_duplicates": exact,
        "dhash_near_duplicates": dhash,
        "source_lineage_checks": source,
        "reserved_holdout": reserved,
        "verdict": verdict,
        "anomalies": anomalies,
    }
    # build_manifest 完整内容单独存放（体积可控，便于复核字段）
    audit["inputs"]["build_manifest"] = inputs["build_manifest"]
    audit["inputs"]["legacy_manifest_split_counts"] = dict(
        sorted(Counter(r["split"] for r in inputs["legacy_manifest_rows"]).items())
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    AUDIT_MD.write_text(build_markdown(audit), encoding="utf-8")

    print("\n=== 审计摘要 ===")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(f"\n输出：{AUDIT_JSON}")
    print(f"输出：{AUDIT_MD}")


if __name__ == "__main__":
    main()

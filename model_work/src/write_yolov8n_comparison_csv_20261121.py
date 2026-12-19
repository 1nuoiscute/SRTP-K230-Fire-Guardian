import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
comparison = json.loads((ROOT / "model_work/out/yolov8n_comparison_20261120/comparison_complete.json").read_text(encoding="utf8"))
keys = comparison["keys"]
ap = comparison.get("ap") or {}
# model_specs order is defined in eval_yolov8n_20261120.py
labels = [
    "yolov8n_best@320", "yolov8n_best@480", "yolov8n_best@640",
    "yolov8n_last@320", "yolov8n_last@480", "yolov8n_last@640",
    "yolo11s_v16_best@640", "yolo11s_v18_last@640",
]
if len(keys) != len(labels):
    raise SystemExit(f"unexpected key count: {len(keys)} != {len(labels)}")
rows = []
for key, label in zip(keys, labels):
    result = comparison["results"][key]
    val = ap.get(f"{key}:val243", {})
    legacy = ap.get(f"{key}:legacy286", {})
    orig = result["legacy_original"]
    timing = result["timing_ms"]
    rows.append({
        "model": label,
        "val_precision": val.get("precision"), "val_recall": val.get("recall"),
        "val_mAP50": val.get("map50"), "val_mAP50_95": val.get("map50_95"),
        "legacy_precision_AP": legacy.get("precision"), "legacy_recall_AP": legacy.get("recall"),
        "legacy_mAP50": legacy.get("map50"), "legacy_mAP50_95": legacy.get("map50_95"),
        "legacy_TP": orig["tp"], "legacy_FP": orig["fp"], "legacy_FN": orig["fn"],
        "legacy_precision_fixed": orig.get("precision"), "legacy_recall_fixed": orig.get("recall"),
        "legacy_F1_fixed": orig.get("micro_f1"),
        "visible_tight_F1_at_0.5": result["visible_flame"]["0.5"]["micro_f1"],
        "blue_localized_iou50_of_5": result["blue_primary_localized_iou50"],
        "video7_empty_frames_of_734": result["video7"]["empty_frames"],
        "preprocess_median_ms": timing["preprocess_median"],
        "inference_median_ms": timing["inference_median"],
        "postprocess_median_ms": timing["postprocess_median"],
        "wall_median_ms": timing["wall_median"],
        "wall_p95_ms": timing["wall_p95"],
    })
path = ROOT / "model_work/docs/YOLOV8N_FIRE_20261120_COMPARISON.csv"
with path.open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"wrote {path}")

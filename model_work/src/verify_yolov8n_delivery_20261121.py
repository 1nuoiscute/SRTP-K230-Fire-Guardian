import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
checks = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(name, path, expected):
    actual = sha(path)
    checks.append({"name": name, "path": str(Path(path).resolve()), "expected": expected,
                   "actual": actual, "ok": actual == expected})


training = json.loads((ROOT / "model_work/runs/fire-yolov8n-baseline-r2-20261120/training_complete.json").read_text(encoding="utf8"))
for name, meta in training["weights"].items():
    check(f"weight_{name}", meta["path"], meta["sha256"])
onnx = json.loads((ROOT / "model_work/out/yolov8n_onnx_r2_20261121/onnx_export.json").read_text(encoding="utf8"))
for model in onnx["models"].values():
    for size, entry in model["sizes"].items():
        check(f"onnx_{Path(entry['onnx']).name}", entry["onnx"], entry["onnx_sha256"])
deploy = json.loads((ROOT / "model_work/deploy/yolov8n_fire_20261120/MANIFEST.json").read_text(encoding="utf8"))
for name, entry in deploy["vendor80"].items():
    check(f"vendor80_{name}", entry["path"], entry["sha256"])
for name, entry in deploy.get("kmodel", {}).items():
    check(f"kmodel_{name}", entry["path"], entry["sha256"])
manifest = json.loads((ROOT / "model_work/docs/YOLOV8N_FIRE_20261120_MANIFEST.json").read_text(encoding="utf8"))
check("report", ROOT / "model_work/docs/YOLOV8N_FIRE_20261120_REPORT.md", manifest["report"]["sha256"])
check("deploy_manifest", ROOT / "model_work/deploy/yolov8n_fire_20261120/MANIFEST.json", manifest["deploy_manifest"]["sha256"])
result = {"checks": checks, "all_ok": all(item["ok"] for item in checks), "count": len(checks)}
(ROOT / "model_work/docs/YOLOV8N_FIRE_20261120_DELIVERY_CHECK.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print(json.dumps({"all_ok": result["all_ok"], "count": len(checks), "failed": [c["name"] for c in checks if not c["ok"]]}, indent=2))

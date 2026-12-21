"""Use run_env.sh under WSL. Compile once and compare 20 development images."""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image

from rect384_tools_20261220 import (
    compile_rect384_kmodel, preprocess_board_top_rect, make_runner, sha256_file, decode_fire_boxes,
)

RUN = Path(__file__).resolve().parents[1] / "runs/smoke_yolo11n_20261221"
DATA = Path("/mnt/d/SRTP_Datasets/smoke_kitchen_v1_20261221")
ONNX = RUN / "smoke_yolo11n_384x640_native1.onnx"
KM = RUN / "smoke_yolo11n.kmodel"


if "--v2" in sys.argv:
    RUN = RUN.with_name("smoke_yolo11n_v2_20261221")
    DATA = DATA.with_name("smoke_kitchen_v2_20261221")
    ONNX = RUN / "smoke_v2_384x640_native1.onnx"
    KM = RUN / "smoke_v2.kmodel"


def main():
    if not KM.exists():
        compile_rect384_kmodel(ONNX, RUN / "calibration", KM, calib_count=200, smoke_count=1)
    receipt = json.loads(KM.with_suffix(".receipt.json").read_text())
    assert receipt["source_onnx_sha256"] == sha256_file(ONNX)
    assert receipt["kmodel_sha256"] == sha256_file(KM)
    runners = [make_runner("onnx", ONNX), make_runner("kmodel", KM)]
    rows = []
    val = DATA / ("images/val_dev" if "--v2" in sys.argv else "images/val")
    for category in ("smoke_only", "fire_and_smoke", "fire_only", "empty"):
        for p in sorted(val.glob(category + "_*.png"))[:5]:
            x, meta = preprocess_board_top_rect(Image.open(p))
            a, b = [run(x).copy() for run in runners]
            assert a.shape == b.shape == (1, 5, 5040)
            diff = np.abs(a[0, 4] - b[0, 4])
            counts = [len(decode_fire_boxes(y, meta, fire_channel=4)) for y in (a, b)]
            rows.append(dict(name=p.name, negative="smoke" not in category, boxes=counts,
                             peaks=[float(y[0, 4].max()) for y in (a, b)],
                             mean=float(diff.mean()), maximum=float(diff.max())))
            print(len(rows), rows[-1], flush=True)
    assert len(rows) == 20
    report = dict(kmodel_sha256=sha256_file(KM), onnx_sha256=sha256_file(ONNX),
                  mean=float(np.mean([r["mean"] for r in rows])),
                  maximum=max(r["maximum"] for r in rows),
                  peak_mae=float(np.mean([abs(r["peaks"][0]-r["peaks"][1]) for r in rows])),
                  same_count=sum(r["boxes"][0] == r["boxes"][1] for r in rows),
                  fp_images=[sum(r["negative"] and r["boxes"][i]>0 for r in rows) for i in range(2)],
                  rows=rows)
    (RUN / "sim20.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

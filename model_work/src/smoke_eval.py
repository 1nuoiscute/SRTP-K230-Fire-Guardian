"""Export frozen smoke model, evaluate full holdout and uncut video, build local release."""
import argparse
import random
import shutil
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from smoke_v1 import MW, BASE, DATA, RUN, SEALED, SEED, read, save, sha
from rect384_tools_20261220 import (
    make_runner, decode_fire_boxes, compute_ap50, evaluate_at_threshold,
    preprocess_board_top_rect, export_rect384_native1_onnx,
)
from eval_board_parity_20261219 import load_yolo_gt_boxes

ONNX = RUN / "smoke_yolo11n_384x640_native1.onnx"
FIRE = MW / "deploy/release_20261220_yolo11n_v25_native1_640x384/yolo11n_fire_v25_best_384_640_native1.onnx"
RELEASE = MW / "deploy/release_20261221_yolo11n_smoke_native1_640x384"


def frozen():
    record = read(RUN / "freeze.json")
    pt = Path(record["path"])
    assert sha(pt) == record["sha256"]
    return pt


def export():
    pt = frozen()
    rng = random.Random(SEED)
    calibration = RUN / "calibration"
    calibration.mkdir(exist_ok=True)
    for src, n in dict(smoke_only=60, fire_and_smoke=50, empty=35, fire_only=25,
                       kitchen=24, steam=6).items():
        for p in rng.sample(sorted((DATA / "images/train").glob(src + "_*.png")), n):
            shutil.copyfile(p, calibration / (src + "__" + p.name))
    assert len(list(calibration.glob("*.png"))) == 200
    report = export_rect384_native1_onnx(pt, RUN, "smoke_yolo11n",
                                        rng.sample(sorted((DATA / "images/val").glob("*.png")), 10))
    assert report["parity_pass"]


def check():
    receipt = read(RUN / "smoke_yolo11n_384x640_export_receipt.json")
    assert receipt["weights_pt_sha256"] == sha(frozen())
    assert receipt["onnx_sha256"] == sha(ONNX) and receipt["parity_pass"]
    assert read(DATA / "verified.json")


def holdout():
    check()
    evaluate_sealed(ONNX, RUN)


def evaluate_sealed(onnx, output):
    runner = make_runner("onnx", onnx)
    items, preds = [], {}
    for row in read(SEALED)["items"]:
        _, split, file = row["id"].split("/")
        raw = BASE / "dfire_kaggle_v1_20261002/raw/data" / split
        p = Path(row["image"])
        assert sha(p) == row["sha256"] == sha(raw / "images" / file)
        label = raw / "labels" / (Path(file).stem + ".txt")
        assert label.is_file()
        with Image.open(p) as im:
            gt = load_yolo_gt_boxes(label, *im.size)
            x, meta = preprocess_board_top_rect(im)
        assert bool(gt) == ("smoke" in row["dfire_category"])
        items.append(dict(id=row["id"], source=row["dfire_category"], gt_xyxy=gt))
        preds[row["id"]] = decode_fire_boxes(runner(x), meta, conf_thres=.01, fire_channel=4)
    assert len(preds) == 310 and sum(bool(r["gt_xyxy"]) for r in items) == 153
    metrics = dict(min_conf=.01, ap50=compute_ap50(items, preds), at025=evaluate_at_threshold(items, preds, .25),
                   onnx_sha256=sha(onnx), manifest_sha256=sha(SEALED))
    save(output / "holdout.json", metrics)
    save(output / "detections.json", preds)
    print(metrics, flush=True)


def annotate(frame, boxes, kind, color):
    sx, sy = 960/frame.shape[1], 540/frame.shape[0]
    out = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
    for b in boxes:
        x,y,u,v = [int(b[k]*s) for k,s in zip(("x1","y1","x2","y2"), (sx,sy,sx,sy))]
        cv2.rectangle(out, (x,y), (u,v), color, 2)
        cv2.putText(out, f"{kind} {b['score']:.2f}", (x,max(24,y-6)), 0, .65, color, 2, cv2.LINE_AA)
    return out


def videos():
    check()
    v = MW / "data/public_video_probe_20260930"
    paths = [MW / "data/unseen_demo_20261220/wok_sunsep_1080p.webm", MW / "out/angyalfold.webm",
             v / "gimbaled.webm", v / "rice.webm", *[MW.parent / f"viedos/{i}.mp4" for i in range(4)]]
    smoke = make_runner("onnx", ONNX)
    assert sha(FIRE) == "57a2d8ecb9d7f56b65695799f3262b13956769d92dda306880c757d87f7d7e33"
    fire = make_runner("onnx", FIRE)
    results = {}
    for idx,p in enumerate(paths):
        c = cv2.VideoCapture(str(p))
        assert c.isOpened()
        fps = c.get(cv2.CAP_PROP_FPS)
        if idx < 2:
            dst = RUN / (p.stem + ".mp4")
            writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 540))
            assert writer.isOpened()
        frames, hits, peak = 0, [], 0.
        while True:
            ok, frame = c.read()
            if not ok:
                break
            x, meta = preprocess_board_top_rect(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            raw = smoke(x)
            peak = max(peak, float(raw[0,4].max()))
            boxes = decode_fire_boxes(raw, meta, fire_channel=4)
            if boxes:
                hits.append([frames, boxes])
            if idx < 2:
                fires = decode_fire_boxes(fire(x), meta, fire_channel=4)
                left = annotate(frame, fires, "FIRE", (35,110,255))
                right = annotate(frame, boxes, "SMOKE", (30,240,245))
                for a,title in [(left,"v25 FIRE"), (right,"v1 SMOKE")]:
                    cv2.rectangle(a,(0,500),(960,540),(24,24,24),-1)
                    cv2.putText(a, f"{title}   /   ONNX 0.25   /   frame {frames}", (16,528),0,.67,(255,255,255),1,cv2.LINE_AA)
                writer.write(np.hstack([left,right]))
            frames += 1
        c.release()
        assert frames > 0
        if idx != 1:
            assert frames == [469, None, 838, 212, 931, 940, 956, 992][idx], (p, frames)
        if idx < 2:
            writer.release()
            replay = cv2.VideoCapture(str(dst))
            samples, n = [], 0
            for_sample = {frames//8, frames//2, frames*7//8}
            if hits:
                for_sample.add(hits[len(hits)//2][0])
            while True:
                ok, im = replay.read()
                if not ok:
                    break
                if n in for_sample:
                    samples.append(cv2.resize(im,(960,270)))
                n += 1
            replay.release()
            assert n == frames
            cv2.imwrite(str(MW / "out" / (p.stem+"_review.jpg")),np.vstack(samples))
        results[p.name] = dict(frames=frames, hits=len(hits), max_score=peak, sha256=sha(p), fps=fps)
        save(RUN / (p.stem+"_frames.json"),hits)
        print(p.name,results[p.name],flush=True)
    save(RUN / "videos.json", dict(smoke=sha(ONNX), fire=sha(FIRE), clips=results))


def release():
    check()
    km = RUN / "smoke_yolo11n.kmodel"
    sim = read(RUN / "sim20.json")
    assert sha(km) == sim["kmodel_sha256"] and sha(ONNX) == sim["onnx_sha256"]
    assert read(RUN / "videos.json")["smoke"] == read(RUN / "holdout.json")["onnx_sha256"] == sha(ONNX)
    RELEASE.mkdir()
    for p, name in [(km, "last640.kmodel"), (km, "smoke_yolo11n_384_640_native1.kmodel"),
                    (ONNX, "smoke_yolo11n_384_640_native1.onnx"), (frozen(), "smoke_yolo11n.pt")]:
        shutil.copyfile(p, RELEASE / name)
    for name in ["holdout.json", "videos.json", "sim20.json", "angyalfold.mp4", "wok_sunsep_1080p.mp4",
                 "smoke_yolo11n.receipt.json", "smoke_yolo11n_384x640_export_receipt.json"]:
        shutil.copyfile(RUN / name, RELEASE / name)
    def inventory():
        return [dict(path=p.name, sha256=sha(p), bytes=p.stat().st_size) for p in sorted(RELEASE.iterdir())]
    # The existing verifier calls the score offset fire_channel for every native1 model.
    contract = dict(input_shape=[1,3,384,640], input_dtype="uint8", input_layout="NCHW RGB board_top_rect384",
                    output_shape=[1,5,5040], output_dtype="float32", fire_channel=4, smoke_channel=4,
                    kmodel_sha256=sha(km), kmodel_bytes=km.stat().st_size, nms_iou=.6)
    save(RELEASE / "RELEASE_MANIFEST.json",
         dict(release_id=RELEASE.name, files=inventory(), abi_name="native1_640x384", abi_contract=contract,
              names={"0":"smoke"}, hardware_validated=False, development_only=True,
              alarm_approved=False, kitchen_gate="failed: wok_sunsep and rice false positives", companion_fire_sha256=sha(FIRE),
              warning="Smoke only. Legacy fire_channel means score offset. Never overwrite the fire slot.",
              footage="Angyalfold fire by Vauia Rex, CC0 https://commons.wikimedia.org/wiki/File:Angyalf%C3%B6ld_fire_20180613_122601807.webm"))
    (RELEASE / "SHA256SUMS.txt").write_text("".join(f"{r['sha256']}  {r['path']}\n" for r in inventory()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["export","holdout","videos","release"])
    globals()[parser.parse_args().action]()

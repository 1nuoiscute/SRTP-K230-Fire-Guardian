"""One fixed weights file. Raw M3/M6/M7 video inference and separate motion diagnostic."""
import argparse
import random
import shutil
import cv2
import numpy as np
from PIL import Image

from smoke_v2_paths import MW, DATA, PREV, RUN, RELEASE, ONNX, VIDEOS, read, save, sha
from smoke_eval import annotate, evaluate_sealed, FIRE
from dual_native_smoke import open_head, SmokeMotionGate
from rect384_tools_20261220 import (
    decode_fire_boxes, preprocess_board_top_rect, export_rect384_native1_onnx,
)
from eval_board_parity_20261219 import preprocess_image

PT = RUN / "chosen_stage2.pt"
OLD = next(PREV.glob("*.onnx"))
DUAL = next((MW/"deploy/release_20261220_yolov8n_v23_dual_prototype640").glob("*vendor80.onnx"))


def export():
    assert sha(PT) == read(RUN/"freeze.json")["sha256"]
    rng = random.Random(20261221)
    calib = RUN/"calibration"
    calib.mkdir()
    for prefix, n in dict(smoke_only=60,fire_and_smoke=50,empty=26,fire_only=20,kitchen=10,
                          steam=6,hard=14,mined=8,panel=6).items():
        for p in rng.sample(sorted((DATA/"images/train").glob(prefix+"_*.png")), n):
            shutil.copyfile(p,calib/(prefix+"__"+p.name))
    assert len(list(calib.glob("*.png")))==200
    rec = export_rect384_native1_onnx(PT,RUN,"smoke_v2",
                rng.sample(sorted((DATA/"images/val_dev").glob("*.png")),10))
    assert rec["parity_pass"]


def check():
    rec = read(RUN/"smoke_v2_384x640_export_receipt.json")
    assert rec["parity_pass"] and rec["onnx_sha256"]==sha(ONNX)
    assert sha(PT)==rec["weights_pt_sha256"]==read(RUN/"freeze.json")["sha256"]
    assert sha(OLD)==read(PREV/"holdout.json")["onnx_sha256"]


def holdout():
    check()
    evaluate_sealed(ONNX,RUN)


def review(dst, frames, samples):
    c = cv2.VideoCapture(str(dst))
    n, tiles = 0, []
    while True:
        ok, frame = c.read()
        if not ok:
            break
        if n in samples:
            tiles.append(cv2.resize(frame,(1000,281)))
        n += 1
    c.release()
    assert n==frames
    cv2.imwrite(str(MW/"out"/("m7_"+dst.stem+".jpg")),np.vstack(tiles))


def videos():
    import onnxruntime as ort
    check()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    dual = ort.InferenceSession(str(DUAL),sess_options=options,providers=["CPUExecutionProvider"])
    name = dual.get_inputs()[0].name
    v1,v2 = [open_head(p,"smoke") for p in (OLD,ONNX)]
    clips = {}
    for index,p in enumerate(VIDEOS):
        ref = read(PREV/"videos.json")["clips"][p.name]
        assert sha(p)==ref["sha256"]
        c = cv2.VideoCapture(str(p))
        fps = c.get(cv2.CAP_PROP_FPS)
        gate = SmokeMotionGate()
        rows = []
        if index<2:
            dst = RUN/(p.stem+".mp4")
            writer = cv2.VideoWriter(str(dst),cv2.VideoWriter_fourcc(*"mp4v"),fps,(1920,540))
            assert writer.isOpened()
        while True:
            ok,frame = c.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb)
            x,meta = preprocess_board_top_rect(im)
            x = x.astype(np.float32)/255.
            a,b = [decode_fire_boxes(fn(x),meta,fire_channel=4) for fn in (v1,v2)]
            g = gate.filter(rgb,b)
            z,m = preprocess_image(im,size=640,mode="board_top")
            raw = dual.run(None,{name:z.astype(np.float32)/255.})[0]
            old = decode_fire_boxes(raw,m,fire_channel=8)
            if index<2:
                left = annotate(frame,a,"v1",(40,200,255))
                right = annotate(frame,b,"v2",(160,255,80))
                for half,tag in [(left,"v1"),(right,"v2")]:
                    cv2.rectangle(half,(0,500),(960,540),(24,24,24),-1)
                    cv2.putText(half,f"SMOKE {tag}    raw ONNX @ 0.25    frame {len(rows)}",
                                (16,528),0,.68,(255,255,255),1,cv2.LINE_AA)
                writer.write(np.hstack([left,right]))
            rows.append(dict(v23=old,v1=a,v2=b,motion=g))
        c.release()
        n = len(rows)
        assert n==ref["frames"]
        counts = {k:sum(bool(r[k]) for r in rows) for k in rows[0]}
        if index<2:
            writer.release()
            samples = {n//8,n//2,7*n//8}
            for k in ["v2","motion"]:
                ids = [i for i,r in enumerate(rows) if r[k]]
                if ids:
                    samples.add(ids[len(ids)//2])
            review(dst,n,samples)
        save(RUN/(p.stem+"_frames.json"),rows)
        clips[p.name] = dict(frames=n, sha256=sha(p), **counts)
        print(p.name,counts,"of",n,flush=True)
        assert counts["v1"]==ref["hits"]
    save(RUN/"videos.json",dict(clips=clips,v23=sha(DUAL),v1=sha(OLD),v2=sha(ONNX)))


def release():
    check()
    km = RUN/"smoke_v2.kmodel"
    sim = read(RUN/"sim20.json")
    assert sha(km)==sim["kmodel_sha256"] and sha(ONNX)==sim["onnx_sha256"]
    assert read(RUN/"videos.json")["v2"]==read(RUN/"holdout.json")["onnx_sha256"]==sha(ONNX)
    RELEASE.mkdir()
    for src,dst in [(km,"last640.kmodel"),(km,"smoke_v2_384_640_native1.kmodel"),
                    (ONNX,"smoke_v2_384_640_native1.onnx"),(PT,"smoke_yolo11n_v2.pt")]:
        shutil.copyfile(src,RELEASE/dst)
    for f in ("holdout.json","videos.json","sim20.json","angyalfold.mp4","wok_sunsep_1080p.mp4",
              "smoke_v2.receipt.json","smoke_v2_384x640_export_receipt.json","selection.json"):
        shutil.copyfile(RUN/f,RELEASE/f)
    def inventory():
        return [dict(path=p.name,sha256=sha(p),bytes=p.stat().st_size) for p in sorted(RELEASE.iterdir())]
    contract = dict(input_shape=[1,3,384,640], input_dtype="uint8", input_layout="NCHW RGB board_top_rect384",
                    output_shape=[1,5,5040], output_dtype="float32", fire_channel=4, smoke_channel=4,
                    kmodel_sha256=sha(km), kmodel_bytes=km.stat().st_size, nms_iou=.6)
    save(RELEASE/"RELEASE_MANIFEST.json",
         dict(release_id=RELEASE.name, files=inventory(), abi_name="native1_640x384", abi_contract=contract,
              names={"0":"smoke"}, hardware_validated=False, development_only=True, alarm_approved=False,
              companion_fire_sha256=sha(FIRE), motion_enabled=False,
              warning="Smoke only. Legacy fire_channel means score offset. Never overwrite the fire slot.",
              footage=read(PREV/"RELEASE_MANIFEST.json")["footage"]))
    (RELEASE/"SHA256SUMS.txt").write_text("".join(f"{r['sha256']}  {r['path']}\n" for r in inventory()))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["export","holdout","videos","release"])
    globals()[parser.parse_args().action]()

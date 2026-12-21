"""Build and train smoke_yolo11n. Run from repository root."""
from pathlib import Path
import hashlib, json, random, sys
from collections import Counter
import cv2
import numpy as np
from PIL import Image
from rect384_tools_20261220 import preprocess_board_top_rect

BASE = Path("D:/SRTP_Datasets")
DATA = BASE / "smoke_kitchen_v1_20261221"
MW = Path(__file__).resolve().parents[1]
RUN = MW / "runs/smoke_yolo11n_20261221"
SEALED = BASE / "fire_independent_holdout_v1_20261219/holdout_manifest.json"
INIT = Path.home() / ".gemini/antigravity/brain/e069ec61-90b6-4ad1-a717-12abec0ce063/scratch/probe_yolo11n_384/yolo11n.pt"
SEED = 20261221


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, obj):
    p.write_text(json.dumps(obj, indent=2), encoding="utf8")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def phash(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    a = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype("float32"))[:8, :8]
    return int.from_bytes(np.packbits(a > np.median(a)), "big")


def fingerprint(p):
    im = Image.open(p).convert("RGB")
    board = preprocess_board_top_rect(im)[0][0].transpose(1, 2, 0)
    return [sha(p), phash(np.asarray(im)), phash(board)]


def overlaps(a, b):
    return a[0] == b[0] or min((a[i] ^ b[j]).bit_count() for i in (1, 2) for j in (1, 2)) <= 8


def build():
    rng = random.Random(SEED)
    DATA.mkdir()
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (DATA / kind / split).mkdir(parents=True)
    held = []
    for row in read(SEALED)["items"]:
        sig = fingerprint(Path(row["image"]))
        assert sig[0] == row["sha256"]
        held.append(sig)
    assert len(held) == 310
    counts, skipped = Counter(), Counter()
    rows, val, hashes = [], [], set()
    known = set()

    def add(path, split, source, label=None, cls=0):
        raw = sha(path)
        if raw in hashes:
            return
        im = Image.open(path).convert("RGB")
        canvas = preprocess_board_top_rect(im)[0][0].transpose(1, 2, 0)
        board = np.ascontiguousarray(canvas)
        coords = []
        if label:
            scale = min(640 / im.width, 384 / im.height)
            sx, sy = round(im.width * scale) / 640, round(im.height * scale) / 384
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                c, x, y, w, h = map(float, line.split())
                if c != cls:
                    continue
                if not (0 < w <= 1 and 0 < h <= 1 and w*h < .94 and
                        min(w*sx*640, h*sy*384) >= 5 and
                        w/2-.001 <= x <= 1-w/2+.001 and h/2-.001 <= y <= 1-h/2+.001):
                    skipped["geometry"] += 1
                    return
                coords.append(f"0 {x*sx:.8f} {y*sy:.8f} {w*sx:.8f} {h*sy:.8f}")
            if not coords:
                return
        sig = [raw, phash(np.asarray(im)), phash(board)]
        if any(overlaps(sig, b) for b in held + val):
            skipped["near"] += 1
            return
        name = f"{source}_{raw[:20]}"
        dst = DATA / "images" / split / (name + ".png")
        Image.fromarray(board).save(dst, compress_level=1)
        (DATA / "labels" / split / (name + ".txt")).write_text("\n".join(coords), encoding="ascii")
        outsha = sha(dst)
        assert outsha not in known
        known.add(outsha)
        hashes.add(raw)
        if split == "val":
            val.append(sig)
        rows.append(dict(split=split, source=source, path=str(path), name=name,
                         signature=sig, board_sha=outsha, smoke=len(coords)))
        counts[split, source] += 1

    pilot = BASE / "smoke_fire_pilot_v1_20261002"
    origins = {r["sha256"]: r["file"] for r in read(MW / "out/dfire_pilot_review_20261002/review_complete.json")["images"]}
    pool = list(map(json.loads, (MW / "out/m1_local_audit_20261219/dfire_fire_index.jsonl").read_text().splitlines()))
    rng.shuffle(pool)
    for split, targets in [("val", [150, 120, 150, 65]), ("train", [1400, 1150, 930, 540])]:
        if split == "train":
            for r in read(pilot / "build_manifest.json")["images"]:
                if r["smoke_boxes"] and origins[r["image_sha256"]].startswith(("WEB", "AoF")):
                    p = pilot / "images" / r["split"] / r["file"]
                    assert sha(p) == r["image_sha256"]
                    add(p, split, "pilot", pilot / "labels" / r["split"] / (p.stem + ".txt"), 1)
            for r in read(BASE / "kitchen_hard_negatives_pool_20261219/approved_kitchen_negatives.json")["approved_rows"]:
                if r["source"].startswith(("coco_", "local_kettle")):
                    add(Path(r["path"]), split, "kitchen")
            cap = cv2.VideoCapture(str(MW / "data/unseen_demo_20261220/wok_720p.ogv"))
            steam = DATA / "steam"
            steam.mkdir()
            for i in range(399):
                ok, frame = cap.read()
                if ok and i % 6 == 0:
                    p = steam / f"{i}.png"
                    assert cv2.imwrite(str(p), frame)
                    add(p, split, "steam")
            cap.release()
        for source, target in zip(("smoke_only", "fire_and_smoke", "empty", "fire_only"), targets):
            for r in pool:
                if counts[split, source] >= target:
                    break
                if r["split"] != split or r["category"] != source or r["prefix"] not in ("WEB", "AoF"):
                    continue
                p = Path(r["image"])
                assert "publicdataset" not in str(p).lower()
                label = Path(r["label"])
                if "smoke" not in source:
                    assert all(float(line.split()[0]) == 1 for line in label.read_text().splitlines() if line.strip())
                    label = None
                add(p, split, source, label)
            print(split, source, counts[split, source], flush=True)
    assert all(counts["train", x] for x in ("pilot", "steam", "kitchen", "empty", "fire_only"))
    ratios = {}
    for split in ("train", "val"):
        sub = [r for r in rows if r["split"] == split]
        ratios[split] = sum(not r["smoke"] for r in sub) / len(sub)
        assert .4 <= ratios[split] <= .5
        out = {r["board_sha"] for r in sub}
        assert not out.intersection({b[0] for b in held} | hashes)
    audit = dict(counts={f"{s}/{k}": v for (s,k),v in counts.items()}, negative=ratios,
                 rejected=dict(skipped), held=len(held), cross_sha=0, cross_phash_le8=0)
    save(DATA / "items.json", rows)
    save(DATA / "audit.json", audit)
    print(audit, flush=True)
    (DATA / "board_top_rect384.yaml").write_text(f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [smoke]\n")


def train():
    from ultralytics import YOLO
    import torch
    print(torch.cuda.get_device_name(0), flush=True)
    RUN.mkdir(parents=True)
    init = INIT
    for stage, epochs, lr, batch in [(1, 24, .009, 16), (2, 12, .0018, 24)]:
        model = YOLO(str(init))
        model.train(data=str(DATA / "board_top_rect384.yaml"), device=0, workers=4,
                    epochs=epochs, batch=batch, imgsz=640, rect=stage==2,
                    project=str(RUN), name=f"stage{stage}", optimizer="SGD",
                    lr0=lr, lrf=.07, cos_lr=True, warmup_epochs=2 if stage==1 else 1,
                    mosaic=1. if stage==1 else 0., multi_scale=.15 if stage==1 else 0.,
                    close_mosaic=5 if stage==1 else 0, scale=.45 if stage==1 else .25,
                    hsv_s=.4, hsv_v=.35, seed=SEED+stage, amp=True, plots=False)
        init = RUN / f"stage{stage}/weights/best.pt"
    save(RUN / "freeze.json", dict(path=str(init), sha256=sha(init), init_sha=sha(INIT),
                                  criterion="stage2 best development validation fitness"))


if __name__ == "__main__":
    if "build" in sys.argv:
        build()
    if "train" in sys.argv:
        train()

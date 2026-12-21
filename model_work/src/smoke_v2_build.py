"""M7 reviewed wall/steam negatives, exact rectangular views and final split audit."""
from pathlib import Path
from collections import Counter
import shutil
import cv2
import numpy as np
from PIL import Image
from smoke_v2_paths import DATA, V1, POOL, read, save, sha, signature, view, Block

# Reviewed contact-sheet keys, resolved against the pinned source inventory.
APPROVED = {
    "c": [0,2,6,8,10,12,14,16,17,20,25,28,32,39,40,45,49,53,54,55,56,67,70,71,74,84,87,88,92,98],
    "w": [0,1,2,3,4,6,7,8,12,13,14,15,16,17,18,19,21,22,23,24,25,27,28,29,33,34,35,36,40,42,44,46,47,48,49,50,54,55,56,57,58,62,63,65,70,71,72,75,81,82,84,86,87,89,90,92,93,94,96,98,101,102,105,107,108,109,110,111,112,113,114,116],
    "m": [0,1,2,4,5,7,8,9,10,11,12,13,14,20,21,23,24,25,26,27,28,29,30,31,32,33,34,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53],
}
DEV = set("c017 c025 c032 c054 c071 c087 c092 w003 w008 w013 w016 w022 w029 w035 w042 w044 w049 w050 w054 w063 w075 w112 w116 m000 m002 m001 m020 m021 m025 m028 m041 m042 m043 ".split())


def panel(rgb, rng):
    """Procedural brushed-steel panel on verified negative kitchen backgrounds."""
    rgb = rgb.copy()
    h,w = rgb.shape[:2]
    pw = int(w*rng.uniform(.28,1))
    ph = int(h*rng.uniform(.18,.65))
    x = int(rng.integers(w-pw+1))
    light = cv2.resize(rng.uniform(45,215,(3,6)),(pw,ph),interpolation=cv2.INTER_CUBIC)
    light += rng.normal(0,2,(ph,1)) + rng.normal(0,2,(ph,pw))
    rgb[:ph,x:x+pw] = np.clip(light[:,:,None]+rng.uniform(-10,10,(1,1,3)),0,255)
    return rgb


def build():
    rng = np.random.default_rng(71221)
    reserved = read(POOL/"block.json")
    block = Block([s for group in reserved.values() for s in group])
    DATA.mkdir()
    for split in ["train","val_dev"]:
        for kind in ["images","labels"]:
            (DATA/kind/split).mkdir(parents=True)
    rows = read(POOL/"inherited.json")
    for r in rows:
        split = r["split"]
        r["split"] = "val_dev" if split=="val" else "train"
        for kind, ext in [("images",".png"),("labels",".txt")]:
            f = r["name"]+ext
            shutil.copyfile(V1/kind/split/f, DATA/kind/r["split"]/f)
    existing = Block(rows)
    seen = set(existing.hashes)
    def put(name, src, rgb, split, parent, against, original=None):
        board = view(Image.fromarray(rgb))
        sig = signature(rgb,board)
        if original:
            sig["h"].append(sha(original))
        if block.distance(sig)<=8 or against.distance(sig)<=8 or seen.intersection(sig["h"]):
            return False
        p = DATA/"images"/split/(name+".png")
        Image.fromarray(board).save(p,compress_level=1)
        sig["h"].append(sha(p))
        seen.update(sig["h"])
        (DATA/"labels"/split/(name+".txt")).write_text("")
        rows.append(dict(name=name,source=src,split=split,parent=parent,smoke=0,**sig))
        return True

    keys = [f"{prefix}{i:03}" for prefix,ids in APPROVED.items() for i in ids]
    inventory = read(Path(__file__).with_name("smoke_v2_sources.json"))
    for key in keys:
        assert sha(POOL/(key+".jpg"))==inventory[key]["sha256"]
    for key in sorted(DEV):
        assert key in keys
        p = POOL/(key+".jpg")
        put("hard_"+key,"dev_kitchen",np.asarray(Image.open(p).convert("RGB")),"val_dev",key,existing,p)
    val = Block([r for r in rows if r["split"]=="val_dev"])
    for key in sorted(set(keys)-DEV):
        p = POOL/(key+".jpg")
        im = Image.open(p).convert("RGB")
        rgb = np.asarray(im)
        if not put("hard_"+key,"review",rgb,"train",key,val,p):
            continue
        for j in range(2):
            w = int(min(im.width,im.height*16/9)*rng.uniform(.45,.98))
            h = round(w*9/16)
            x,y = int(rng.integers(im.width-w+1)),int((im.height-h)*rng.random()**2)
            put(f"hard_{key}_{j}","review_crop",rgb[y:y+h,x:x+w],"train",key,val)
    counts = Counter()
    for i,r in enumerate(read(POOL/"crops.json")):
        if sum(counts.values())>=440:
            break
        if counts[r["parent"]] >= 2:
            continue
        x,y,w,h = r["xywh"]
        rgb = np.asarray(Image.open(r["path"]).convert("RGB").crop((x,y,x+w,y+h)))
        if put(f"mined_{i}","mined",rgb,"train",r["parent"],val):
            counts[r["parent"]] += 1
    backgrounds = [r for r in rows if r["source"]=="mined"]
    for i,r in enumerate(backgrounds[:240]):
        rgb = np.asarray(Image.open(DATA/"images/train"/(r["name"]+".png")))[:360]
        put(f"panel_{i}","panel",panel(rgb,rng),"train",r["parent"],val)
    save(DATA/"items.json",rows)
    train = [r for r in rows if r["split"]=="train"]
    dev = [r for r in rows if r["split"]=="val_dev"]
    assert len({r["name"] for r in rows}) == len(rows)
    report = dict(negative_ratio=sum(not r["smoke"] for r in train)/len(train),
                  train=len(train), val_dev=len(dev), counts=dict(Counter(r["source"] for r in rows)),
                  reserved={k:len(v) for k,v in reserved.items()})
    assert .48<=report["negative_ratio"]<=.55 and report["counts"]["dev_kitchen"]>=20
    for k,group,other in [("train_dev",train,val),("train_reserved",train,block),("dev_reserved",dev,block)]:
        report[k] = dict(sha_matches=sum(bool(other.hashes.intersection(r["h"])) for r in group),
                         min_phash=min(other.distance(r) for r in group))
        assert report[k]["min_phash"]>8 and report[k]["sha_matches"]==0
    save(DATA/"verified.json",report)
    print(report,flush=True)
    (DATA/"board_top_rect384.yaml").write_text(
        f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val_dev\nnc: 1\nnames: [smoke]\n")


if __name__=="__main__":
    build()

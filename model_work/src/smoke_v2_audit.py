"""Independent disk recheck of all 5,929 boards. No model outputs are used."""
from collections import Counter
from pathlib import Path
from PIL import Image
import numpy as np
from smoke_v2_paths import Block, DATA, POOL, V1, read, save, sha, phash


def audit():
    splits = {"train":[], "val_dev":[]}
    copies = Counter()
    sources = read(Path(__file__).with_name("smoke_v2_sources.json"))
    for k, entry in sources.items():
        assert sha(POOL/(k+".jpg")) == entry["sha256"]
    for r in read(DATA/"items.json"):
        split, name = r["split"], r["name"]
        img = DATA/"images"/split/(name+".png")
        label = DATA/"labels"/split/(name+".txt")
        assert sha(img) == r["h"][-1]
        with Image.open(img) as im:
            assert im.size == (640,384) and im.mode=="RGB"
            assert phash(np.asarray(im))==r["p"][1]
        lines = label.read_text().splitlines()
        assert len(lines)==r["smoke"]
        for line in lines:
            cls,x,y,w,h = map(float,line.split())
            assert cls==0 and min(w,h)>0 and min(x,y)>=0 and max(x,y,w,h)<=1
        if "parent" not in r:
            v1_split = "val" if split=="val_dev" else split
            assert sha(label)==sha(V1/"labels"/v1_split/label.name)
        elif r["parent"] in sources:
            copies[(split,r["parent"])] += 1
        splits[split].append(r)
    train, dev = splits.values()
    for split, group in splits.items():
        for folder, ext in (("images",".png"),("labels",".txt")):
            assert {r["name"] for r in group} == {p.stem for p in (DATA/folder/split).glob("*"+ext)}
    assert len(copies)==len(sources)
    assert all(n==(3 if k[0]=="train" else 1) for k,n in copies.items())
    assert len({r["h"][-1] for r in train+dev}) == len(train)+len(dev)
    report = dict(reviewed_sources=len(sources), verified=len(train)+len(dev),
                  sources=dict(Counter(k[0] for k in sources)))
    for name,group in read(POOL/"block.json").items():
        block = Block(group)
        dist = min(block.distance(r) for r in train+dev)
        assert dist>8
        report[name] = dist
    block = Block(dev)
    report["train_dev"] = min(block.distance(r) for r in train)
    assert report["train_dev"]>8
    print(report)
    save(DATA/"disk_audit.json",report)


if __name__ == "__main__":
    audit()

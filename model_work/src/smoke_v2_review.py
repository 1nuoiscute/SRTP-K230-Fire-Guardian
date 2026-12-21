"""COCO caption mining and numbered contact sheets for manual screening."""
import json
import re
import sys
import zipfile
from collections import defaultdict
from PIL import Image, ImageDraw
from smoke_v2_paths import POOL, BASE, read, save, MW


def mine():
    src = BASE / "coco2017_val_raw"
    prior = read(BASE/"kitchen_hard_negatives_pool_20261219/mining_manifest.json")
    used = {r["id"].split("__")[-1] for r in prior["rows"]}
    with zipfile.ZipFile(src/"annotations_trainval2017.zip") as z:
        captions = json.loads(z.read("annotations/captions_val2017.json"))["annotations"]
    grouped = defaultdict(list)
    for a in captions:
        grouped[a["image_id"]].append(a["caption"])
    rows = []
    with zipfile.ZipFile(src/"val2017.zip") as z:
        for i, lines in sorted(grouped.items()):
            name = f"{i:012}.jpg"
            text = " ".join(lines).lower()
            if name in used or re.search("candle|cigarette|smok|flame|cake|fire",text):
                continue
            if not re.search(r"kitchen|fridge|refrigerat|steel|microwave|oven|stove|countertop|sink|boiling|steam|cookware|cooking|tile|backsplash|gray wall|white wall|grey wall|chef|metal wall|pans |faucet|dishwasher",text):
                continue
            key = f"c{len(rows):03}"
            (POOL/(key+".jpg")).write_bytes(z.read("val2017/"+name))
            rows.append(dict(key=key,name=name))
    print(len(rows))
    save(POOL/"coco.json", rows)


def sheet(prefix, start):
    paths = sorted(POOL.glob(prefix+"???.jpg"))[start:start+60]
    out = Image.new("RGB",(6*172,10*120))
    draw = ImageDraw.Draw(out)
    for i,p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((170,104))
        x, y = i%6*172,i//6*120
        out.paste(im,(x,y))
        draw.text((x,y+102),p.stem,fill="white")
    if paths:
        out.crop((0,0,out.width,120*((len(paths)+5)//6))).save(MW/f"out/m7_{prefix}{start}.jpg",quality=91)


if __name__ == "__main__":
    if "mine" in sys.argv:
        mine()
    for prefix in ("c","w","m"):
        for start in range(0,len(list(POOL.glob(prefix+"???.jpg"))),60):
            sheet(prefix,start)

"""Verify inherited files. Mine difficult wide wall crops only from the v1 training fold."""
import random
from pathlib import Path
import numpy as np
from PIL import Image
from smoke_v2_paths import V1, POOL, PREV, photo, read, save, sha, view, Block
from dual_native_smoke import open_head


def inherit():
    rows = read(V1/"items.json")
    block = Block([s for group in read(POOL/"block.json").values() for s in group])
    chosen = []
    for r in rows:
        path = V1/"images"/r["split"]/(r["name"]+".png")
        assert sha(path) == r["board_sha"]
        src = Path(r["path"])
        assert "publicdataset" not in str(src).lower()
        board, sig = photo(src)
        assert sig["h"][-1] == r["signature"][0] and sig["p"] == r["signature"][1:]
        assert np.array_equal(board, np.asarray(Image.open(path)))
        sig["h"].append(r["board_sha"])
        if block.distance(sig) > 8:
            chosen.append(dict(**sig, name=r["name"], path=str(src), split=r["split"],
                               source=r["source"], smoke=r["smoke"]))
    save(POOL/"inherited.json",chosen)
    print("retained",len(chosen),flush=True)


def crops():
    rng = random.Random(71221)
    head = open_head(next(PREV.glob("*.onnx")), "smoke")
    rows = []
    for r in read(POOL/"inherited.json"):
        if r["source"] != "kitchen" or r["split"] != "train":
            continue
        im = Image.open(r["path"]).convert("RGB")
        for k in range(3):
            w = int(min(im.width,im.height*16/9)*rng.uniform(.45,.98))
            h = round(w*9/16)
            x = rng.randint(0,im.width-w)
            y = int((im.height-h)*rng.random()**2)
            crop = im.crop((x,y,x+w,y+h))
            board = view(crop)
            score = float(head(board.transpose(2,0,1)[None].astype(np.float32)/255.)[0,4].max())
            rows.append(dict(score=score, parent=r["name"], path=r["path"], xywh=[x,y,w,h]))
    rows.sort(key=lambda r:-r["score"])
    save(POOL/"crops.json",rows)
    print("crop hits",sum(r["score"]>=.25 for r in rows))


if __name__ == "__main__":
    inherit()
    crops()

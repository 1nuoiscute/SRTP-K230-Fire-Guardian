"""Independently re-hash saved views, validate labels and recompute cross-split distances."""
from pathlib import Path
from smoke_v1 import DATA, SEALED, read, save, fingerprint, sha, phash
import numpy as np
from PIL import Image


def audit():
    groups = {"test": [fingerprint(Path(r["image"])) for r in read(SEALED)["items"]],
              "train": [], "val": []}
    for r in read(DATA / "items.json"):
        split = r["split"]
        p = DATA / "images" / split / (r["name"] + ".png")
        sig = r["signature"]
        assert sha(p) == r["board_sha"]
        with Image.open(p) as im:
            assert im.size == (640, 384) and phash(np.asarray(im)) == sig[2]
        labels = (DATA / "labels" / split / (p.stem + ".txt")).read_text().splitlines()
        assert len(labels) == r["smoke"]
        for line in labels:
            c, x, y, w, h = map(float, line.split())
            assert c == 0 and min(w, h) > 0 and max(x, y, w, h) <= 1 and min(x,y) >= 0
        groups[split].append([sig[0], sig[1], sig[2], r["board_sha"]])
    report = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        def hashes(k):
            return {v for r in groups[k] for v in r[::3]}
        def perceptual(k):
            return np.array([r[1:3] for r in groups[k]], dtype=np.uint64).ravel()
        a, b = perceptual(left), perceptual(right)
        distance = min(int(np.bitwise_count(a[i:i+64, None] ^ b).min()) for i in range(0,len(a),64))
        overlap = len(hashes(left) & hashes(right))
        report[left + "-" + right] = dict(min_phash=distance, sha_overlap=overlap)
        assert distance > 8 and not overlap
    print(report)
    save(DATA / "verified.json", report)


if __name__ == "__main__":
    audit()

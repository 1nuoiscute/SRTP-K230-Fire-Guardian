"""Fixed M7 paths, paired raw and model-view signatures, evaluation-only blocklist."""
from pathlib import Path
import hashlib
import cv2
import numpy as np
from PIL import Image
from smoke_v1 import BASE, DATA as V1, MW, SEALED, read, save, sha, phash, preprocess_board_top_rect

DATA = BASE / "smoke_kitchen_v2_20261221"
POOL = BASE / "smoke_v2_sources_20261221"
RUN = MW / "runs/smoke_yolo11n_v2_20261221"
RELEASE = MW / "deploy/release_20261221_yolo11n_smoke_v2_native1_640x384"
PREV = MW / "deploy/release_20261221_yolo11n_smoke_native1_640x384"
ONNX = RUN / "smoke_v2_384x640_native1.onnx"
VIDEOS = [MW / "data/unseen_demo_20261220/wok_sunsep_1080p.webm", MW / "out/angyalfold.webm",
          *[MW / "data/public_video_probe_20260930" / f"{n}.webm" for n in ("gimbaled","rice")],
          *[MW.parent / f"viedos/{i}.mp4" for i in range(4)]]


def view(im):
    return np.ascontiguousarray(preprocess_board_top_rect(im)[0][0].transpose(1,2,0))


def signature(rgb, board):
    return dict(p=[phash(rgb), phash(board)],
                h=[hashlib.sha256(a.tobytes()).hexdigest() for a in (rgb,board)])


def photo(p):
    im = Image.open(p).convert("RGB")
    board = view(im)
    sig = signature(np.asarray(im), board)
    sig["h"].append(sha(p))
    return board, sig


class Block:
    def __init__(self, records):
        self.hashes = {v for r in records for v in r["h"]}
        self.bits = np.array([v for r in records for v in r["p"]],dtype=np.uint64)

    def distance(self, r):
        if self.hashes.intersection(r["h"]):
            return 0
        return min(int(np.bitwise_count(self.bits ^ np.uint64(v)).min()) for v in r["p"])


def blocklist():
    POOL.mkdir(exist_ok=True)
    prev = read(PREV / "videos.json")["clips"]
    records = {}
    assert sha(SEALED) == read(PREV/"holdout.json")["manifest_sha256"]
    held = []
    for r in read(SEALED)["items"]:
        _, sig = photo(Path(r["image"]))
        assert sig["h"][-1] == r["sha256"]
        held.append(sig)
    assert len(held) == 310
    records["sealed"] = held
    for p in VIDEOS:
        assert sha(p) == prev[p.name]["sha256"]
        cap = cv2.VideoCapture(str(p))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            frames.append(signature(rgb,view(Image.fromarray(rgb))))
        cap.release()
        assert len(frames) == prev[p.name]["frames"]
        records[p.name] = frames
        print(p.name, len(frames), flush=True)
    save(POOL/"block.json", records)


if __name__ == "__main__":
    blocklist()

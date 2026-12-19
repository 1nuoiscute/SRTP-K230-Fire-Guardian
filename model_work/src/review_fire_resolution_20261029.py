"""Render identity-checked saved predictions for explicit exposed sample IDs."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from eval_fire_resolution_20261029 import read, records, sha, write


def main():
    import cv2
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keys", nargs="+", required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Existing review output")
    done = read(args.comparison / "comparison_complete.json")
    plan = read(args.comparison / "plan.json")
    if sha(args.comparison / "plan.json") != done["plan_sha256"] or sha(args.comparison / "predictions.jsonl") != done["predictions_sha256"]:
        raise ValueError("Comparison changed")
    all_rows = records(args.comparison / "predictions.jsonl")
    indexed = {r["id"]: r for r in all_rows}
    if len(indexed) != len(all_rows) or len(set(args.ids)) != len(args.ids) or not set(args.ids) <= set(indexed):
        raise ValueError("Invalid review inventory")
    chosen = {key: indexed[key] for key in args.ids}
    originals = {}
    for key, row in chosen.items():
        if row["kind"] != "video":
            if sha(row["image"]) != row["image_sha256"]:
                raise ValueError("Image changed")
            originals[key] = cv2.imread(row["image"])
    for number, source in enumerate(plan["videos"], 1):
        wanted = {r["frame_index"]: key for key, r in chosen.items()
                  if r["kind"] == "video" and r["video_index"] == number}
        if not wanted:
            continue
        if sha(source["path"]) != source["sha256"]:
            raise ValueError("Video changed")
        cap = cv2.VideoCapture(source["path"])
        index = 0
        try:
            while index <= max(wanted):
                ok, im = cap.read()
                if not ok:
                    raise ValueError("Video incomplete")
                if index in wanted:
                    key = wanted[index]
                    digest = hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()
                    if digest != chosen[key]["source_pixel_sha256"]:
                        raise ValueError("Source pixels differ")
                    originals[key] = im
                index += 1
        finally:
            cap.release()
    args.out.mkdir(parents=True)
    rendered = []
    for key in args.ids:
        row = chosen[key]
        im = originals[key]
        if im is None:
            raise ValueError("Missing source")
        h, w = im.shape[:2]
        factor = min(440 / w, 360 / h)
        pw, ph = round(w * factor), round(h * factor)
        pic = cv2.resize(im, (pw, ph))
        tiles = []
        for variant in ["source"] + args.keys:
            tile = np.full((420, 460, 3), 24, dtype=np.uint8)
            left, top = (460 - pw) // 2, 54 + (360 - ph) // 2
            tile[top:top + ph, left:left + pw] = pic
            if variant != "source":
                for b in row["predictions"][variant]["boxes"]:
                    x1, y1, x2, y2 = b["xyxy"]
                    a, c = round(left + x1 * factor), round(top + y1 * factor)
                    cv2.rectangle(tile, (a, c), (round(left + x2 * factor), round(top + y2 * factor)), (0, 190, 255), 2)
                    cv2.putText(tile, f'{b["confidence"]:.3f}', (a, max(52, c - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 190, 255), 1)
            cv2.putText(tile, variant, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1)
            label = key if row["kind"] == "video" else Path(key).name
            cv2.putText(tile, label[:60], (8, 42), cv2.FONT_HERSHEY_SIMPLEX, .34, (220, 220, 220), 1)
            tiles.append(tile)
        rendered.append(np.concatenate(tiles, axis=1))
    sheets = []
    for start in range(0, len(rendered), 2):
        path = args.out / f"sheet_{start // 2 + 1:02}.jpg"
        if not cv2.imwrite(str(path), np.concatenate(rendered[start:start + 2], axis=0)):
            raise ValueError("Review encoding failed")
        sheets.append(dict(file=path.name, sha256=sha(path), ids=args.ids[start:start + 2]))
    shutil.copyfile(__file__, args.out / Path(__file__).name)
    write(args.out / "review_manifest.json", dict(
        comparison_sha256=sha(args.comparison / "comparison_complete.json"),
        script_sha256=sha(__file__), keys=args.keys, sheets=sheets,
        role="Selected diagnostic cases for visual review; no independent annotation"))
    print(json.dumps(sheets, ensure_ascii=False))


if __name__ == "__main__":
    main()


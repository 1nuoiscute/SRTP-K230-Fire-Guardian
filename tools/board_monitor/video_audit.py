"""Streaming video review helpers. Metrics describe detections, never ground truth."""
from dataclasses import asdict, replace
import hashlib
import json
import math

import numpy as np

from fusion import BoxMotion, VisualPolicy, area_ratio, outside_fraction, suppressed


def distribution(values):
    values = [v for v in values if v is not None]
    if not values:
        return dict(n=0, median=None, p95=None, maximum=None)
    median, p95 = np.percentile(values, (50, 95))
    return dict(n=len(values), median=float(median), p95=float(p95), maximum=max(values))


def at_score(frames, threshold):
    cutoff = min(threshold, float(np.float32(threshold)))
    for frame in frames:
        boxes = tuple(b for b in frame.boxes if b[4] >= cutoff)
        yield replace(frame, total=len(boxes), boxes=boxes)


def luma_grids(image, boxes):
    """Small per-box spatial luma signatures. Never use whole-box mean alone."""
    import cv2
    grids = []
    for x1, y1, x2, y2, _ in boxes:
        patch = image[int(y1):math.ceil(y2), int(x1):math.ceil(x2)]
        grid = cv2.resize(patch, (12, 12), interpolation=cv2.INTER_AREA)
        grids.append(cv2.cvtColor(grid, cv2.COLOR_BGR2GRAY).tobytes())
    return grids


def originals(video, frames, wanted=None):
    """Sequential decode, including intervening frames. No approximate keyframe seeking."""
    import cv2
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        for i, f in enumerate(frames):
            if not cap.grab():
                raise ValueError("short video during audit")
            if wanted is not None and i not in wanted:
                continue
            ok, image = cap.retrieve()
            if not ok or image.shape[1::-1] != (f.width, f.height):
                raise ValueError("audit dimensions changed")
            yield i, image
        if cap.grab():
            raise ValueError("extra frames during audit")
    finally:
        cap.release()


def motion_stats(frames, policy, roi, patches=None):
    tracker = BoxMotion(policy)
    areas, centers, sizes, pixels = [], [], [], []
    rows = []
    for i, f in enumerate(frames):
        tracks = tracker.update(f, None if patches is None else patches[i])
        boxes = []
        for box, t in zip(f.boxes, tracks):
            ratio = area_ratio(t.rect)
            areas.append(ratio)
            centers.append(t.center)
            sizes.append(t.size)
            pixels.append(t.pixels)
            boxes.append(dict(xyxy_score=box, track=t.identity, area=ratio, center_step=t.center,
                              size_step=t.size, luma_step=t.pixels, static=t.still,
                              large=ratio > policy.max_box_area_ratio, outside=outside_fraction(box, roi)))
        rows.append(dict(index=i, seq=f.seq, ms=f.ms, boxes=boxes))
    metrics = dict(frames=len(rows), detected=sum(bool(r["boxes"]) for r in rows),
                   multi=sum(len(r["boxes"]) > 1 for r in rows),
                   large=sum(any(b["large"] for b in r["boxes"]) for r in rows),
                   static=sum(any(b["static"] for b in r["boxes"]) for r in rows),
                   area=distribution(areas), center_step=distribution(centers),
                   size_step=distribution(sizes), luma_step=distribution(pixels))
    return metrics, rows


def top_frames(rows, count=4, spacing=500):
    """Rank suppressed/static candidates, then high-scoring outside evidence. Spread in time."""
    def anomaly(boxes):
        return max((b["static"] or b["large"], b["outside"] * b["xyxy_score"][4],
                    b["xyxy_score"][4]) for b in boxes)

    groups = {}
    for name, eligible, key in (
            ("anomaly", bool, anomaly),
            ("large", lambda bs: any(b["large"] for b in bs), lambda bs: max(b["area"] for b in bs)),
            ("multi", lambda bs: len(bs) > 1, lambda bs: (len(bs), sum(b["area"] for b in bs)))):
        ranked = sorted((r for r in rows if eligible(r["boxes"])),
                        key=lambda r: key(r["boxes"]), reverse=True)
        picks = []
        for r in ranked:
            if all(abs(r["ms"]-s["ms"]) >= spacing for s in picks):
                picks.append(r)
            if len(picks) == count:
                break
        groups[name] = [r["index"] for r in picks]
    return groups


def draw_boxes(image, boxes, roi=None, crop=None):
    import cv2
    out = image.copy()
    if crop:
        cv2.rectangle(out, crop[:2], crop[2:], (230, 164, 59), 2)
    if roi:
        rect = tuple(round(v) for v in roi)
        cv2.rectangle(out, rect[:2], rect[2:], (214, 224, 72), 2)
    for b in boxes:
        x1, y1, x2, y2, score = b["xyxy_score"]
        color = (34, 103, 255) if b["large"] or b["static"] else (55, 232, 137)
        cv2.rectangle(out, (round(x1), round(y1)), (round(x2), round(y2)), color, 3)
        text = f"{score:.2f} / {b['area']:.1%}" + (" S" if b["static"] else "")
        cv2.putText(out, text, (max(0, min(round(x1), out.shape[1]-150)), max(21, round(y1)-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
    return out


def tile(image, title, width=512, height=288):
    import cv2
    cell = np.full((height+34, width, 3), (27, 30, 35), np.uint8)
    if image is not None:
        h, w = image.shape[:2]
        scale = min(width/w, height/h)
        tw, th = max(1, round(w*scale)), max(1, round(h*scale))
        x, y = (width-tw)//2, (height-th)//2
        cell[y:y+th, x:x+tw] = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.putText(cell, title, (9, height+22), 0, .52, (231, 241, 255), 1, cv2.LINE_AA)
    return cell


def jpeg(path, cells, cols=2):
    import cv2
    if not cells:
        cells = [tile(None, "No detections at this threshold")]
        cols = 1
    cols = min(cols, len(cells))
    cells = cells + [np.zeros_like(cells[0])] * (-len(cells) % cols)
    mosaic = np.vstack([np.hstack(cells[i:i+cols]) for i in range(0, len(cells), cols)])
    ok, encoded = cv2.imencode(".jpg", mosaic, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("JPEG encoding failed")
    path.write_bytes(encoded.tobytes())
    return hashlib.sha256(encoded.tobytes()).hexdigest()


def export_sheet(base, video, frames, rows, roi, info, threshold, model_sha256):
    groups = top_frames(rows)
    selected = list(dict.fromkeys(i for indices in groups.values() for i in indices))
    tiles = {}
    crop = info["crop_pixels"] if info.get("stove_crop") else None
    for i, image in originals(video, frames, set(selected)):
        r = rows[i]
        names = "+".join(k for k, ids in groups.items() if i in ids)
        annotated = draw_boxes(image, r["boxes"], roi, crop)
        tiles[i] = tile(annotated, f"#{i}  {r['ms']}ms  {names}  boxes={len(r['boxes'])}")
    jpg = base.with_suffix(".jpg")
    record = dict(video=info["video"], sha256=info["sha256"], model_sha256=model_sha256,
                  threshold=threshold, roi_pixels=roi, crop_pixels=crop, groups=groups,
                  jpg=jpg.name, jpg_sha256=jpeg(jpg, [tiles[i] for i in selected]),
                  tiles=[rows[i] for i in selected])
    path = base.with_suffix(".json")
    path.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return path.name


def ablation(frames, policy, rows, patches=None):
    """Independent counterfactuals only. The original fusion timeline is never rewritten."""
    choices = {"area": "area", "geometry": "static", "combined_geometry": "combined"}
    if patches is not None:
        choices.update(pixels="static", combined_pixels="combined")
    modes = {name: replace(policy, reflection=mode, require_pixels="pixels" in name)
             for name, mode in choices.items()}
    totals = {name: dict(kept_frames=0, lost_frames=0, removed_boxes=0) for name in modes}
    motion = BoxMotion(policy)
    pixels = BoxMotion(replace(policy, require_pixels=True)) if patches is not None else None
    for i, (frame, r) in enumerate(zip(frames, rows)):
        tracks = motion.update(frame)
        checked = pixels.update(frame, patches[i]) if pixels else None
        for j, box in enumerate(r["boxes"]):
            if checked is not None:
                box["static_pixels"] = checked[j].still
                box["luma_step"] = checked[j].pixels
            box["removed_by"] = [name for name, mode in modes.items()
                                 if suppressed(checked[j] if mode.require_pixels else tracks[j], mode)]
        for name, summary in totals.items():
            dropped = sum(name in box["removed_by"] for box in r["boxes"])
            summary["removed_boxes"] += dropped
            summary["kept_frames"] += dropped < frame.total
            summary["lost_frames"] += bool(frame.total and dropped == frame.total)
    return totals


def audit(frames, profile, thresholds, ref, max_area, base, info, model_sha256,
          *, video=None, sheets=False, pixels=False):
    policy = VisualPolicy(max_box_area_ratio=max_area, reflection="flag")
    roi = tuple(x*profile.frame[i % 2] for i, x in enumerate(profile.roi))
    result = dict(policy=asdict(policy), reference_threshold=ref, scan={})
    if ref not in thresholds:
        raise ValueError("audit threshold must belong to the sweep")
    if (sheets or pixels) and video is None:
        raise ValueError("provide original videos for sheets/pixel analysis")
    for threshold in thresholds:
        filtered = list(at_score(frames, threshold))
        metrics, rows = motion_stats(filtered, policy, roi)
        result["scan"][f"{threshold:.2f}"] = metrics
        if threshold != ref:
            continue
        patches = None
        if pixels:
            patches = [luma_grids(img, filtered[i].boxes) for i, img in originals(video, frames)]
        result["ablation"] = ablation(filtered, policy, rows, patches)
        if pixels:
            metrics["luma_step"] = distribution([b["luma_step"] for r in rows for b in r["boxes"]])
        path = base.with_suffix(".jsonl")
        sha = hashlib.sha256()
        with path.open("xb") as f:
            for r in rows:
                line = (json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n").encode("ascii")
                sha.update(line)
                f.write(line)
        result.update(trace=path.name, trace_sha256=sha.hexdigest())
        if sheets:
            result["sheet"] = export_sheet(base, video, frames, rows, roi, info, ref, model_sha256)
    return result


def markdown_audit(videos):
    def fmt(value):
        return "—" if value is None else f"{value:.3%}"

    lines = ["", "## 框审计", "",
             "面积按每个保留框占原图的比例统计。大框帧仅计一次。相邻帧以 IoU ≥ 0.5 做一对一匹配，"
             "中心与宽高变化均为归一化二维向量的 L2 距离。无样本显示 —。静止指几何候选。"
             "拼图和抑制实验均不改变上表主轨迹。", "",
             "|片源|阈值|框数|面积中位|P95|最大|大框帧|多框帧|静止帧|匹配数|中心步长中位|宽高步长中位|拼图索引|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for v in videos:
        a = v["audit"]
        ref = a["reference_threshold"]
        m = a["scan"][f"{ref:.2f}"]
        ar = m["area"]
        sheet = f"[JSON]({a['sheet']})" if a.get("sheet") else "—"
        lines.append(f"|{v['video']}|{ref:.2f}|{ar['n']}|{fmt(ar['median'])}|{fmt(ar['p95'])}|"
                     f"{fmt(ar['maximum'])}|{m['large']}|{m['multi']}|{m['static']}|"
                     f"{m['center_step']['n']}|{fmt(m['center_step']['median'])}|"
                     f"{fmt(m['size_step']['median'])}|{sheet}|")
    lines += ["", f"大框条件为面积比严格大于 {videos[0]['audit']['policy']['max_box_area_ratio']}。"
              "下表列出各实验使原有有框帧变成无框帧的数量。可能误伤真火，不等于消除误报。", "",
              "|片源|有框|面积|几何静止|几何与亮度稳定|面积或几何与亮度稳定|", "|---|---:|---:|---:|---:|---:|"]
    for v in videos:
        a = v["audit"]
        m = a["scan"][f"{a['reference_threshold']:.2f}"]
        lost = "|".join(str(a["ablation"].get(k, {}).get("lost_frames", "—"))
                        for k in ("area", "geometry", "pixels", "combined_pixels"))
        lines.append(f"|{v['video']}|{m['detected']}|{lost}|")
    return lines

"""Pair checked audit traces in original pixels. Sparse fire regions are diagnostic only."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2

from fusion import Frame, Profile, VisualPolicy, box_iou
from offline_roi_player import Replay
from offline_video_fusion_bench import cached_frames, crop_pixels, digest, offline_profile
from video_audit import at_score, draw_boxes, jpeg, originals, tile

WOK = "wok_sunsep_1080p.webm"
BOAT = "gimbaled.webm"
SAMPLES = Path(__file__).with_name("wok_visible_samples.json")
GROUPS = ("weak", "tongue", "bright")
MODES = ("area", "geometry", "pixels", "combined_pixels")


class Run:
    def __init__(self, path):
        self.path = path
        self.report = json.loads(path.read_text(encoding="utf-8"))
        r = self.report
        if (r["schema"] != "srtp.offline.v1" or r["layout"] != "vendor80" or r["nms_iou"] != .6
                or r["provider"] != "CPUExecutionProvider" or r["sensor_mode"] != "normal"):
            raise ValueError("expected CPU vendor80 reports")
        self.videos = {}
        for i, v in enumerate(r["videos"]):
            name = v["video"]
            if any(len(events) != 1 or events[0]["frames"] != v["frames"]
                   for events in v["events"].values()):
                raise ValueError("comparison requires one whole-clip event per threshold")
            if name in self.videos:
                raise ValueError("duplicate video")
            audit = v["audit"]
            source = path.parent / f"audit_{i:03}.jsonl"
            if (audit["reference_threshold"] != .25 or audit["trace"] != source.name
                    or source.is_symlink() or digest(source) != audit["trace_sha256"]):
                raise ValueError("expected checked 0.25 audit traces")
            with source.open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            if (len(rows) != v["frames"] or any(r["index"] != i or r["seq"] != i+1
                                               for i, r in enumerate(rows))):
                raise ValueError("audit discontinuity")
            self.videos[name] = v, rows

    def verify_pair(self, other, name, *, crop=False):
        a, left = self.videos[name]
        b, right = other.videos[name]
        for key in ("resize", "n", "m", "sensor_mode", "thresholds"):
            if self.report[key] != other.report[key]:
                raise ValueError(f"incompatible {key}")
        if any(a[k] != b[k] for k in ("sha256", "frames", "width", "height", "profile")):
            raise ValueError("different video or ROI")
        if a.get("stove_crop") or bool(b.get("stove_crop")) != crop:
            raise ValueError("expected full source and matching comparison mode")
        if crop and self.report["model_sha256"] != other.report["model_sha256"]:
            raise ValueError("a crop must use the same model")
        if a["audit"]["policy"] != b["audit"]["policy"] or any(
                l["ms"] != r["ms"] for l, r in zip(left, right)):
            raise ValueError("different clocks or guard configuration")


def sample_rect(sample, labels, size):
    """Reference tiles are always mapped using the annotation crop, never the candidate crop."""
    l, t, r, b = crop_pixels(size, labels["crop"])
    return tuple(o + v*s/d for v, o, s, d in
                 zip(sample[1:], (l, t)*2, (r-l, b-t)*2, labels["tile_wh"]*2))


def sample_hits(labels, size, full, zoom):
    result = {}
    for group in GROUPS:
        pairs = []
        for sample in labels[group]:
            i = sample[0]
            truth = sample_rect(sample, labels, size)
            values = [max((box_iou(truth, b["xyxy_score"][:4]) for b in rows[i]["boxes"]),
                          default=0.) for rows in (full, zoom)]
            pairs.append(dict(index=i, xyxy=truth, full_iou=values[0], crop_iou=values[1]))
        metrics = {}
        for threshold in (.10, .20, .50):
            left = {r["index"] for r in pairs if r["full_iou"] >= threshold}
            right = {r["index"] for r in pairs if r["crop_iou"] >= threshold}
            metrics[f"{threshold:.2f}"] = dict(samples=len(pairs), full=len(left), crop=len(right),
                                             either=len(left | right), gained=sorted(right-left),
                                             lost=sorted(left-right))
        result[group] = dict(metrics=metrics, samples=pairs)
    return result


def sweep_pairs(left, right, labels):
    """Use checked raw post-NMS detections to separate gains and losses at each score floor."""
    sources = []
    for run in (left, right):
        entries = run.report["videos"]
        index = next(i for i, v in enumerate(entries) if v["video"] == WOK)
        frames, meta = cached_frames(run.path.parent, entries[index], index, min(run.report["thresholds"]))
        if any(f.ms != r["ms"] for f, r in zip(frames, run.videos[WOK][1], strict=True)):
            raise ValueError("raw and audit clocks differ")
        sources.append(frames)
    results = {}
    for t in left.report["thresholds"]:
        views = [[dict(boxes=[dict(xyxy_score=b) for b in frame.boxes])
                  for frame in at_score(frames, t)] for frames in sources]
        a, b = [{i for i, r in enumerate(rows) if r["boxes"]} for rows in views]
        sparse = sample_hits(labels, (meta["width"], meta["height"]), *views)
        results[f"{t:.2f}"] = dict(full_only=len(a-b), crop_only=len(b-a), both=len(a & b),
                                    neither=len(sources[0])-len(a | b),
                                    sparse_at_iou20={k: v["metrics"]["0.20"] for k, v in sparse.items()})
    return results


def zone(name, rect):
    x1, y1, x2, y2 = rect
    x, y = (x1+x2)/2, (y1+y2)/2
    if name == WOK:
        if .61 <= x <= .78 and .42 <= y <= .68:
            return "soup_region"
        if .35 <= x < .61 and .28 <= y <= .92:
            return "wok_region"
    elif name == BOAT:
        if .19 <= x < .52 and .03 <= y < .61:
            return "kettle_region"
        if .52 <= x <= .99 and .08 <= y < .60:
            return "pot_region"
    elif name == "heater_ignition.ogv" and 0 <= x <= .9 and .35 <= y <= .7:
        return "burner_region"
    return "other"


def regional(v, rows, exclude=None):
    w, h = v["width"], v["height"]
    counts = Counter()
    for r in rows:
        zones = {zone(v["video"], [x/s for x, s in zip(b["xyxy_score"], (w, h, w, h))])
                 for b in r["boxes"] if exclude is None or exclude not in b["removed_by"]}
        counts.update(zones)
    return dict(counts)


def frames_for(v, rows):
    return [Frame(r["seq"], r["ms"], v["width"], v["height"], len(r["boxes"]),
                  tuple(tuple(b["xyxy_score"]) for b in r["boxes"])) for r in rows]


def guard_stats(run, v, rows):
    report = run.report
    policy = VisualPolicy(n=report["n"], m=report["m"], reflection="flag",
                          max_box_area_ratio=v["audit"]["policy"]["max_box_area_ratio"])
    p = Profile.parse({**v["profile"], "min_score": .25})
    engine = Replay(p, report["model_sha256"], policy)
    counts = Counter()
    for f in frames_for(v, rows):
        d = engine.feed(f)
        counts.update([f"S{d.level}"])
    return {k: counts[k] for k in ("S0", "S1", "S2", "S3")}


def summarize(run):
    data = {}
    for name, (v, rows) in run.videos.items():
        a = v["audit"]
        if not set(MODES) <= a["ablation"].keys():
            raise ValueError("run with --audit-pixels")
        data[name] = dict(sha256=v["sha256"], frames=v["frames"], crop=v.get("stove_crop"),
                          roi=v["profile"]["roi"], metrics=a["scan"]["0.25"],
                          regions=regional(v, rows), guard=guard_stats(run, v, rows),
                          ablation={mode: {**a["ablation"][mode], "regions": regional(v, rows, mode)}
                                    for mode in MODES},
                          scan={k: dict(detected=e[0]["any_frames"], outside=e[0]["outside_frames"],
                                        confirmed=e[0]["confirmed_frames"], states=e[0]["states"])
                                for k, e in v["events"].items()})
    return dict(model=run.report["model"], model_sha256=run.report["model_sha256"],
                resize=run.report["resize"], videos=data)


def synthetic_costs():
    """Five Hz visual source and one Hz synthetic sensors. No video or model scores."""
    p = offline_profile((100, 100), (.3, .3, .8, .85), .35)
    small, big = (2., 2., 18., 20., .8), (1., 1., 75., 85., .8)
    result = {}
    for case, box, sensor, flicker in (
            ("static_reflection", small, "normal", False),
            ("stationary_fire", small, "rise", False),
            ("flicker_fire", small, "rise", True),
            ("large_fire", big, "rise", True),
            ("gas_with_giant", big, "gas", False)):
        result[case] = {}
        for mode in ("off", *MODES):
            guard_mode = {"geometry": "static", "pixels": "static",
                          "combined_pixels": "combined"}.get(mode, mode)
            policy = VisualPolicy(n=3, m=5, reflection=guard_mode, require_pixels="pixels" in mode)
            replay = Replay(p, "a"*64, policy, sensor, onset=1)
            levels = []
            removed = 0
            for i in range(81):
                f = Frame(i+1, i*200, 100, 100, 1, (box,))
                patch = bytes([220 if flicker and i % 2 else 35])*144
                d = replay.feed(f, patches=[patch])
                removed += d.visual["filtered"]
                levels.append(d.level)
            result[case][mode] = dict(frames=len(levels), removed=removed, peak=max(levels),
                                      first_high_ms=levels.index(3)*200 if 3 in levels else None)
    return result


def pair_sheets(out, video, v, full, others, samples=None):
    """Decode evidence from the verified source, keep only a few tiles resident."""
    if digest(video) != v["sha256"]:
        raise ValueError("comparison footage does not match model input")
    targets = {}
    if samples:
        for group, results in samples.items():
            for s in results["samples"]:
                targets.setdefault(s["index"], []).append((group, s["xyxy"]))
    else:
        for rows in [full, *others.values()]:
            for row in rows:
                if row["boxes"]:
                    targets[row["index"]] = []
    cells, pages, indices = [], [], []

    def flush():
        if not indices:
            return
        path = out / f"{'wok' if samples else 'boat'}_{len(pages)+1:02}.jpg"
        pages.append(dict(file=path.name, frames=indices.copy(), sha256=jpeg(path, cells, len(others)+1)))
        cells.clear()
        indices.clear()

    for i, image in originals(video, frames_for(v, full), set(targets)):
        indices.append(i)
        for name, rows in {"full": full, **others}.items():
            boxes = rows[i]["boxes"]
            annotated = draw_boxes(image, boxes)
            for group, rect in targets[i]:
                x, y, x2, y2 = map(round, rect)
                cv2.rectangle(annotated, (x, y), (x2, y2), (255, 190, 40), 2)
                cv2.putText(annotated, group, (x, y-5), 0, .65, (255, 190, 40), 2, cv2.LINE_AA)
            if samples:
                # Identical display magnification in both columns, including context at crop edges.
                annotated = annotated[300:1020, 360:1640]
            cells.append(tile(annotated, f"#{i}    {name}    detections {len(boxes)}", 576, 324))
        if len(indices) == 4:
            flush()
    flush()
    if digest(video) != v["sha256"]:
        raise ValueError("video changed during comparison")
    return pages


def markdown(result):
    lines = ["# 开发视频放大与误报审计", "",
             "CPU ONNX，board_top，vendor80 通道 7，NMS IoU 0.6，阈值 0.25。"
             "只报告开发视频和合成流结果。左侧计数按帧，同一帧可包含多处目标。", "",
             "|模型或视图|视频|帧数|有框|大框|多框|面积过滤丢帧|几何静止丢帧|加亮度检查丢帧|S2|S3|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, run in result["runs"].items():
        for name, v in run["videos"].items():
            m = v["metrics"]
            lost = "|".join(str(v["ablation"][k]["lost_frames"]) for k in MODES[:3])
            lines.append(f"|{key}|{name}|{v['frames']}|{m['detected']}|{m['large']}|{m['multi']}|"
                         f"{lost}|{v['guard']['S2']}|{v['guard']['S3']}|")
    lines += ["", "S2/S3 来自独立 Guard 回放，模拟正常环境，使用原始预测。"
              "实验丢帧指删除候选后整帧无框，未给这些帧作真假火标注。", "",
              "## 炒锅稀疏可见区", "",
              "每 10 帧看一次原画，可辨认的局部目标按粗框配对。任一框达到 IoU 门限即记一次。"
              "同帧不同区域可能命中同一个大框。仅供诊断，不能替代逐帧独立真值。", "",
              "|可见区|IoU|样本|全图|放大|任一版本命中|新增|损失|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for kind, data in result["wok"].items():
        for t, e in data["metrics"].items():
            lines.append(f"|{kind}|{t}|{e['samples']}|{e['full']}|{e['crop']}|{e['either']}|"
                         f"{len(e['gained'])}|{len(e['lost'])}|")
    lines += ["", "## 炒锅同帧变化", "",
              "按实际有框与否配对。可见区取 IoU ≥ 0.20，斜线两侧依次为全幅和裁剪命中数。"
              "备选裁剪用于检查弱焰对窗口位置的敏感性，靠上目标可能移出视野。", "",
              "|视图|置信度|仅全图|仅裁剪|都有|都无|弱焰|贴锅火舌|亮焰|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for view, scan in result["pair_sweep"].items():
        for t, e in scan.items():
            values = "|".join(f"{x['full']}/{x['crop']}" for x in e["sparse_at_iou20"].values())
            lines.append(f"|{view}|{t}|{e['full_only']}|{e['crop_only']}|{e['both']}|{e['neither']}|{values}|")
    lines += ["", "## 人工框及合成传感器", "",
              "|用例|模式|帧数|删除框数|最高级别|首次 S3 ms|","|---|---|---:|---:|---:|---:|"]
    for case, modes in result["synthetic"].items():
        for name, mode in modes.items():
            ms = mode["first_high_ms"]
            lines.append(f"|{case}|{name}|{mode['frames']}|{mode['removed']}|S{mode['peak']}|"
                         f"{ms if ms is not None else '—'}|")
    if result["sheets"]:
        lines += ["", "## 同帧复核", "", "蓝色为粗标可见区。绿色为普通预测，橙色为大框或静止候选。", ""]
        for page in result["sheets"]:
            lines.append(f"- [{page['file']}]({page['file']})，零基帧号 {page['frames']}")
    return "\n".join(lines)+"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("full", "wok", "kettle", "pot", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--baseline", type=Path, action="append", default=[])
    parser.add_argument("--wok-video", type=Path)
    parser.add_argument("--wok-secondary", type=Path, help="optional alternate crop for sensitivity checks")
    parser.add_argument("--boat-video", type=Path)
    args = parser.parse_args(argv)
    runs = {k: Run(getattr(args, k)) for k in ("full", "wok", "kettle", "pot")}
    full = runs["full"]
    for key, name in (("wok", WOK), ("kettle", BOAT), ("pot", BOAT)):
        full.verify_pair(runs[key], name, crop=True)
    if args.wok_secondary:
        runs["alternate"] = Run(args.wok_secondary)
        full.verify_pair(runs["alternate"], WOK, crop=True)
    for i, path in enumerate(args.baseline):
        other = Run(path)
        for name in other.videos:
            full.verify_pair(other, name)
        runs[f"baseline{i+1}"] = other
    labels = json.loads(SAMPLES.read_text(encoding="utf-8"))
    v, rows = full.videos[WOK]
    if v["sha256"] != labels["sha256"]:
        raise ValueError("sample identity mismatch")
    zoom = runs["wok"].videos[WOK][1]
    pairs = sample_hits(labels, (v["width"], v["height"]), rows, zoom)
    result = dict(schema="srtp.audit-comparison.v1", samples_sha256=digest(SAMPLES),
                  provider=full.report["provider"], versions=full.report["versions"],
                  nms_iou=full.report["nms_iou"], ref_threshold=.25,
                  model_layout=full.report["layout"], sensor_mode=full.report["sensor_mode"],
                  pair_sweep={k: sweep_pairs(full, runs[k], labels) for k in ("wok", "alternate") if k in runs},
                  thresholds=full.report["thresholds"], n=full.report["n"], m=full.report["m"],
                  policy=v["audit"]["policy"],
                  hardware_validated=False, synthetic=synthetic_costs(),
                  runs={key: summarize(run) for key, run in runs.items()}, wok=pairs, sheets=[])
    if result["pair_sweep"]["wok"]["0.25"]["sparse_at_iou20"] != {
            k: d["metrics"]["0.20"] for k, d in pairs.items()}:
        raise ValueError("raw and audit sparse matches differ")
    args.out.mkdir(exist_ok=False, parents=True)
    if args.wok_video:
        result["sheets"] += pair_sheets(args.out, args.wok_video, v, rows, {"wok crop": zoom}, pairs)
    if args.boat_video:
        v, rows = full.videos[BOAT]
        other = {k: runs[k].videos[BOAT][1] for k in ("kettle", "pot")}
        result["sheets"] += pair_sheets(args.out, args.boat_video, v, rows, other)
    (args.out/"comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                                       allow_nan=False)+"\n", encoding="utf-8")
    (args.out/"comparison.md").write_text(markdown(result), encoding="utf-8")
    print(f"Compared {len(runs)} reports, {len(result['sheets'])} review pages in {args.out}")


if __name__ == "__main__":
    main()

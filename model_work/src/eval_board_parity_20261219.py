#!/usr/bin/env python3
"""Board-exact parity evaluator for ONNX and K230 nncase 2.9.0 KModel Simulator.

Reproduces the exact preprocessing and decoding contract used by
`src/recording_demo/single_owner_vision.cc` on K230:
  - Input: uint8 NCHW [1, 3, S, S] RGB
  - `board_top` letterbox: aspect-preserving resize placed at top-left (0, 0)
    with gray 114 padding on bottom/right (for 1280x720 -> 640x360 at y=0..359
    and 114 padding at y=360..639, matching single_owner_vision.cc 2x2 box average).
  - Output: float32 [1, 84, N] (vendor80: fire=channel 7, COCO slot 3) or
    [1, 5, N] (native single-class: fire=channel 4).
  - Decode: filter score >= conf, top-300 pre-NMS, greedy NMS IoU=0.6, top-100.

Works in both Windows Python (ONNX Runtime) and WSL nncase 2.9.0 Python
(ONNX Runtime + nncase.Simulator) without requiring PyTorch or Ultralytics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from data_integrity import iou, matches

DEFAULT_THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
PREPROCESS_MODES = ("board_top", "center", "stretch")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preprocess_image(
    image: Image.Image,
    size: int = 640,
    mode: str = "board_top",
    pad_value: int = 114,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Preprocess an RGB PIL image to uint8 NCHW [1, 3, size, size] + inverse meta."""
    if mode not in PREPROCESS_MODES:
        raise ValueError(f"Unsupported preprocess mode: {mode!r}")
    if size <= 0 or size % 32 != 0:
        raise ValueError(f"Model side must be a positive multiple of 32, got {size}")

    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid image dimensions: {(orig_w, orig_h)}")

    if mode == "stretch":
        new_w, new_h = size, size
        scale_x = size / orig_w
        scale_y = size / orig_h
        pad_x, pad_y = 0, 0
        resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = np.asarray(resized, dtype=np.uint8)
    else:
        scale = min(size / orig_w, size / orig_h)
        new_w = max(1, min(size, int(round(orig_w * scale))))
        new_h = max(1, min(size, int(round(orig_h * scale))))
        scale_x = new_w / orig_w
        scale_y = new_h / orig_h
        # Match single_owner_vision.cc 2x2 integer average when downscaling by 2x,
        # and use BOX downsampling for general downscale / BILINEAR for upscale.
        if orig_w == new_w * 2 and orig_h == new_h * 2:
            arr = np.asarray(rgb, dtype=np.uint32)
            down = (
                arr[0::2, 0::2, :]
                + arr[0::2, 1::2, :]
                + arr[1::2, 0::2, :]
                + arr[1::2, 1::2, :]
                + 2
            ) // 4
            resized_arr = down.astype(np.uint8)
        else:
            resample = (
                Image.Resampling.BOX
                if (new_w < orig_w or new_h < orig_h)
                else Image.Resampling.BILINEAR
            )
            resized_arr = np.asarray(rgb.resize((new_w, new_h), resample), dtype=np.uint8)

        canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
        if mode == "board_top":
            pad_x, pad_y = 0, 0
        else:
            pad_x = (size - new_w) // 2
            pad_y = (size - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w, :] = resized_arr

    nchw = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...], dtype=np.uint8)
    meta = {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "new_w": new_w,
        "new_h": new_h,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "size": size,
        "mode": mode,
        "pad_value": pad_value,
    }
    return nchw, meta


def infer_fire_channel(output_shape: tuple[int, ...], fire_channel: int | None = None) -> int:
    if len(output_shape) != 3 or output_shape[0] != 1:
        raise ValueError(f"Expected output shape [1, C, N], got {output_shape}")
    channels = output_shape[1]
    if fire_channel is not None:
        if not (4 <= fire_channel < channels):
            raise ValueError(f"Invalid fire_channel={fire_channel} for C={channels}")
        return fire_channel
    if channels == 84:
        return 7
    if channels == 5:
        return 4
    raise ValueError(f"Cannot auto-detect fire channel for C={channels}; pass fire_channel explicitly")


def decode_fire_boxes(
    raw_output: np.ndarray,
    meta: dict[str, Any],
    conf_thres: float = 0.25,
    iou_thres: float = 0.6,
    max_pre_nms: int = 300,
    max_det: int = 100,
    fire_channel: int | None = None,
) -> list[dict[str, float]]:
    """Decode [1, C, N] YOLOv8 detection output identically to single_owner_vision.cc."""
    arr = np.asarray(raw_output, dtype=np.float32)
    ch = infer_fire_channel(arr.shape, fire_channel)
    scores = arr[0, ch, :]
    valid = np.isfinite(scores) & (scores >= conf_thres)
    idxs = np.nonzero(valid)[0]
    if idxs.size == 0:
        return []

    cx = arr[0, 0, idxs]
    cy = arr[0, 1, idxs]
    bw = arr[0, 2, idxs]
    bh = arr[0, 3, idxs]
    sc = scores[idxs]

    geom_ok = (
        np.isfinite(cx)
        & np.isfinite(cy)
        & np.isfinite(bw)
        & np.isfinite(bh)
        & (bw > 0.0)
        & (bh > 0.0)
    )
    if not np.any(geom_ok):
        return []

    cx, cy, bw, bh, sc = cx[geom_ok], cy[geom_ok], bw[geom_ok], bh[geom_ok], sc[geom_ok]
    pad_x = float(meta["pad_x"])
    pad_y = float(meta["pad_y"])
    scale_x = float(meta["scale_x"])
    scale_y = float(meta["scale_y"])
    orig_w = float(meta["orig_w"])
    orig_h = float(meta["orig_h"])

    x1 = np.clip((cx - bw * 0.5 - pad_x) / scale_x, 0.0, orig_w)
    y1 = np.clip((cy - bh * 0.5 - pad_y) / scale_y, 0.0, orig_h)
    x2 = np.clip((cx + bw * 0.5 - pad_x) / scale_x, 0.0, orig_w)
    y2 = np.clip((cy + bh * 0.5 - pad_y) / scale_y, 0.0, orig_h)

    pos_area = (x2 > x1) & (y2 > y1)
    if not np.any(pos_area):
        return []

    x1, y1, x2, y2, sc = x1[pos_area], y1[pos_area], x2[pos_area], y2[pos_area], sc[pos_area]
    order = np.argsort(-sc, kind="stable")[:max_pre_nms]

    kept: list[dict[str, float]] = []
    for idx in order:
        cand = [float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])]
        suppressed = False
        for prev in kept:
            if iou(cand, [prev["x1"], prev["y1"], prev["x2"], prev["y2"]]) > iou_thres:
                suppressed = True
                break
        if not suppressed:
            kept.append(
                {
                    "x1": cand[0],
                    "y1": cand[1],
                    "x2": cand[2],
                    "y2": cand[3],
                    "score": float(sc[idx]),
                }
            )
            if len(kept) >= max_det:
                break
    return kept


def zero_channel_max_abs(raw_output: np.ndarray, fire_channel: int | None = None) -> float:
    """Return max abs value across non-fire class channels (0.0 for clean vendor80)."""
    arr = np.asarray(raw_output, dtype=np.float32)
    ch = infer_fire_channel(arr.shape, fire_channel)
    channels = arr.shape[1]
    if channels <= 5:
        return 0.0
    other_indices = [c for c in range(4, channels) if c != ch]
    return float(np.max(np.abs(arr[0, other_indices, :])))


def load_yolo_gt_boxes(label_path: Path, orig_w: int, orig_h: int) -> list[list[float]]:
    if not label_path.is_file():
        return []
    boxes: list[list[float]] = []
    for line in label_path.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id != 0:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, (xc - bw * 0.5) * orig_w)
        y1 = max(0.0, (yc - bh * 0.5) * orig_h)
        x2 = min(float(orig_w), (xc + bw * 0.5) * orig_w)
        y2 = min(float(orig_h), (yc + bh * 0.5) * orig_h)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return boxes


def infer_source_prefix(filename: str) -> str:
    if "__" in filename:
        return filename.split("__", 1)[0]
    if filename.startswith("commons_"):
        return "commons"
    if filename.startswith("blue_"):
        return "blue_diag"
    if filename.startswith("context"):
        return filename.split("_", 1)[0]
    return "other"


def load_dataset_items(dataset_spec: str, repo_root: Path) -> list[dict[str, Any]]:
    """Load evaluation items as [{id, image, source, gt_xyxy}]."""
    items: list[dict[str, Any]] = []
    if dataset_spec in ("val243", "legacy286"):
        # Support both Windows and WSL mount paths transparently.
        win_base = Path("D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927")
        wsl_base = Path("/mnt/d/SRTP_Datasets/kitchen_fire_binary_codex_20260927")
        base = win_base if win_base.is_dir() else wsl_base
        split = "val" if dataset_spec == "val243" else "test"
        img_dir = base / "images" / split
        lbl_dir = base / "labels" / split
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {img_dir}")
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            with Image.open(img_path) as im:
                w, h = im.size
            gt = load_yolo_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)
            items.append(
                {
                    "id": img_path.name,
                    "image": str(img_path),
                    "source": infer_source_prefix(img_path.name),
                    "gt_xyxy": gt,
                }
            )
        return items

    if dataset_spec == "blue5":
        blue_json = repo_root / "docs/blue_diagnostic_primary_boxes_20260930.json"
        blue_dir = repo_root / "model_work/data/commons_blue_review_20260927"
        rows = json.loads(blue_json.read_text(encoding="utf8"))
        for row in rows:
            img_path = blue_dir / f"{row['slug']}.jpg"
            items.append(
                {
                    "id": row["slug"],
                    "image": str(img_path),
                    "source": "blue_diag",
                    "gt_xyxy": [list(map(float, row["primary_flame_xyxy"]))],
                }
            )
        return items

    if dataset_spec.startswith("manifest:"):
        manifest_path = Path(dataset_spec.split(":", 1)[1])
        data = json.loads(manifest_path.read_text(encoding="utf8"))
        rows = data["items"] if isinstance(data, dict) and "items" in data else data
        for row in rows:
            img_path = Path(row["image"])
            if not img_path.is_file() and str(img_path).startswith(("C:", "D:", "c:", "d:")):
                drive = str(img_path)[0].lower()
                rest = str(img_path)[2:].replace("\\", "/").lstrip("/")
                img_path = Path(f"/mnt/{drive}/{rest}")
            gt = row.get("gt_xyxy")
            if gt is None and row.get("label"):
                lbl_path = Path(row["label"])
                if not lbl_path.is_file() and str(lbl_path).startswith(("C:", "D:", "c:", "d:")):
                    drive = str(lbl_path)[0].lower()
                    rest = str(lbl_path)[2:].replace("\\", "/").lstrip("/")
                    lbl_path = Path(f"/mnt/{drive}/{rest}")
                with Image.open(img_path) as im:
                    w, h = im.size
                gt = load_yolo_gt_boxes(lbl_path, w, h)
            items.append(
                {
                    "id": row["id"],
                    "image": str(img_path),
                    "source": row.get("source", infer_source_prefix(img_path.name)),
                    "gt_xyxy": gt or [],
                }
            )
        return items

    raise ValueError(f"Unsupported dataset spec: {dataset_spec!r}")


def compute_ap50(
    items: list[dict[str, Any]],
    preds_by_id: dict[str, list[dict[str, float]]],
    iou_thres: float = 0.5,
) -> float:
    """Compute standard continuous-interpolation AP@0.50 across all detections."""
    total_gt = sum(len(item["gt_xyxy"]) for item in items)
    if total_gt == 0:
        return 0.0

    gt_map = {item["id"]: item["gt_xyxy"] for item in items}
    used = {item["id"]: [False] * len(item["gt_xyxy"]) for item in items}

    flat_preds: list[tuple[float, str, list[float]]] = []
    for item in items:
        item_id = item["id"]
        for box in preds_by_id.get(item_id, []):
            flat_preds.append(
                (
                    float(box["score"]),
                    item_id,
                    [float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])],
                )
            )
    if not flat_preds:
        return 0.0

    flat_preds.sort(key=lambda x: -x[0])
    tp = np.zeros(len(flat_preds), dtype=np.float64)
    fp = np.zeros(len(flat_preds), dtype=np.float64)

    for idx, (_score, item_id, pbox) in enumerate(flat_preds):
        gts = gt_map[item_id]
        best_iou = 0.0
        best_j = -1
        for j, gbox in enumerate(gts):
            if used[item_id][j]:
                continue
            ov = iou(pbox, gbox)
            if ov > best_iou:
                best_iou = ov
                best_j = j
        if best_j >= 0 and best_iou >= iou_thres:
            used[item_id][best_j] = True
            tp[idx] = 1.0
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / float(total_gt)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    change = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))


def evaluate_at_threshold(
    items: list[dict[str, Any]],
    preds_by_id: dict[str, list[dict[str, float]]],
    conf_thres: float,
    iou_thres: float = 0.5,
) -> dict[str, Any]:
    total_tp = total_fp = total_fn = 0
    empty_images = empty_fp_images = empty_fp_boxes = 0
    pos_images = pos_hit_images = 0
    by_source: dict[str, dict[str, int]] = defaultdict(
        lambda: {"images": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0, "empty_fp_images": 0}
    )

    for item in items:
        item_id = item["id"]
        src = item["source"]
        gt = item["gt_xyxy"]
        preds = [
            [b["x1"], b["y1"], b["x2"], b["y2"]]
            for b in preds_by_id.get(item_id, [])
            if b["score"] >= conf_thres
        ]
        m = matches(gt, preds, threshold=iou_thres)
        total_tp += m["tp"]
        total_fp += m["fp"]
        total_fn += m["fn"]

        st = by_source[src]
        st["images"] += 1
        st["gt"] += len(gt)
        st["tp"] += m["tp"]
        st["fp"] += m["fp"]
        st["fn"] += m["fn"]

        if not gt:
            empty_images += 1
            if preds:
                empty_fp_images += 1
                empty_fp_boxes += len(preds)
                st["empty_fp_images"] += 1
        else:
            pos_images += 1
            if m["tp"] > 0:
                pos_hit_images += 1

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    source_summary = {}
    for src, st in sorted(by_source.items()):
        p = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) else 0.0
        r = st["tp"] / (st["tp"] + st["fn"]) if (st["tp"] + st["fn"]) else 0.0
        sf1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        source_summary[src] = {
            **st,
            "precision": round(p, 6),
            "recall": round(r, 6),
            "f1": round(sf1, 6),
        }

    return {
        "conf": conf_thres,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "pos_images": pos_images,
        "pos_hit_images": pos_hit_images,
        "empty_images": empty_images,
        "empty_fp_images": empty_fp_images,
        "empty_fp_boxes": empty_fp_boxes,
        "by_source": source_summary,
    }


def make_runner(backend: str, model_path: Path):
    if backend == "onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        input_name = inp.name
        expects_uint8 = inp.type == "tensor(uint8)"

        def run_onnx(nchw_uint8: np.ndarray) -> np.ndarray:
            feed = nchw_uint8 if expects_uint8 else (nchw_uint8.astype(np.float32) / 255.0)
            return np.asarray(sess.run(None, {input_name: feed})[0], dtype=np.float32)

        return run_onnx

    if backend == "kmodel":
        import nncase

        sim = nncase.Simulator()
        sim.load_model(model_path.read_bytes())

        def run_kmodel(nchw_uint8: np.ndarray) -> np.ndarray:
            sim.set_input_tensor(0, nncase.RuntimeTensor.from_numpy(nchw_uint8))
            sim.run()
            return np.asarray(sim.get_output_tensor(0).to_numpy(), dtype=np.float32)

        return run_kmodel

    raise ValueError(f"Unsupported backend: {backend!r}")


def stratified_subset(items: list[dict[str, Any]], max_images: int) -> list[dict[str, Any]]:
    if max_images <= 0 or max_images >= len(items):
        return items
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        groups[item["source"]].append(item)
    total = len(items)
    selected: list[dict[str, Any]] = []
    remainders: list[tuple[float, str]] = []
    alloc: dict[str, int] = {}
    for src, rows in sorted(groups.items()):
        exact = len(rows) * max_images / total
        base = min(len(rows), max(1, int(math.floor(exact))))
        alloc[src] = base
        remainders.append((exact - base, src))
    while sum(alloc.values()) > max_images:
        # Trim largest groups first
        largest = max((k for k, v in alloc.items() if v > 1), key=lambda k: alloc[k])
        alloc[largest] -= 1
    for _rem, src in sorted(remainders, reverse=True):
        if sum(alloc.values()) >= max_images:
            break
        if alloc[src] < len(groups[src]):
            alloc[src] += 1
    for src, rows in sorted(groups.items()):
        k = alloc[src]
        if k >= len(rows):
            selected.extend(rows)
        else:
            step = len(rows) / k
            selected.extend(rows[int(i * step)] for i in range(k))
    return selected


def run_evaluation(
    model_path: Path,
    backend: str,
    dataset_spec: str,
    size: int = 640,
    preprocess_mode: str = "board_top",
    iou_nms: float = 0.6,
    ap_conf: float = 0.001,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    max_images: int = 0,
    fire_channel: int | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    root = repo_root or Path(__file__).resolve().parents[2]
    items = load_dataset_items(dataset_spec, root)
    full_count = len(items)
    items = stratified_subset(items, max_images)
    runner = make_runner(backend, model_path)

    preds_for_ap: dict[str, list[dict[str, float]]] = {}
    per_image_stats: dict[str, dict[str, Any]] = {}
    max_zero_abs = 0.0
    t_start = time.monotonic()

    for idx, item in enumerate(items, 1):
        with Image.open(item["image"]) as im:
            nchw, meta = preprocess_image(im, size=size, mode=preprocess_mode)
        t0 = time.monotonic()
        raw = runner(nchw)
        dt_ms = (time.monotonic() - t0) * 1000.0
        ch = infer_fire_channel(raw.shape, fire_channel)
        z_abs = zero_channel_max_abs(raw, ch)
        if z_abs > max_zero_abs:
            max_zero_abs = z_abs
        boxes = decode_fire_boxes(
            raw,
            meta,
            conf_thres=ap_conf,
            iou_thres=iou_nms,
            max_pre_nms=300,
            max_det=100,
            fire_channel=ch,
        )
        preds_for_ap[item["id"]] = boxes
        fire_scores = raw[0, ch, :]
        per_image_stats[item["id"]] = {
            "source": item["source"],
            "gt_count": len(item["gt_xyxy"]),
            "max_fire_score": float(np.max(fire_scores)),
            "boxes_025": [b for b in boxes if b["score"] >= 0.25],
            "infer_ms": round(dt_ms, 2),
        }
        if idx % 25 == 0 or idx == len(items):
            print(
                f"[{backend}:{dataset_spec}:{preprocess_mode}] {idx}/{len(items)} "
                f"elapsed={time.monotonic() - t_start:.1f}s last={dt_ms:.1f}ms",
                flush=True,
            )

    ap50 = compute_ap50(items, preds_for_ap, iou_thres=0.5)
    sweep = [evaluate_at_threshold(items, preds_for_ap, th) for th in thresholds]
    best_f1_row = max(sweep, key=lambda r: (r["f1"], -r["empty_fp_images"], r["conf"]))
    row_025 = next((r for r in sweep if abs(r["conf"] - 0.25) < 1e-9), sweep[0])

    return {
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "backend": backend,
        "dataset": dataset_spec,
        "dataset_total_images": full_count,
        "evaluated_images": len(items),
        "source_counts": dict(Counter(item["source"] for item in items)),
        "size": size,
        "preprocess": preprocess_mode,
        "nms_iou": iou_nms,
        "ap50": round(ap50, 6),
        "at_025": row_025,
        "best_f1": best_f1_row,
        "threshold_sweep": sweep,
        "zero_channels_max_abs": max_zero_abs,
        "total_seconds": round(time.monotonic() - t_start, 2),
        "per_image": per_image_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Board-exact ONNX / KModel Simulator evaluator")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", required=True, choices=("onnx", "kmodel"))
    parser.add_argument("--dataset", required=True, help="val243 | legacy286 | blue5 | manifest:<json>")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--preprocess", choices=PREPROCESS_MODES, default="board_top")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--fire-channel", type=int, default=None)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    result = run_evaluation(
        model_path=args.model,
        backend=args.backend,
        dataset_spec=args.dataset,
        size=args.size,
        preprocess_mode=args.preprocess,
        max_images=args.max_images,
        fire_channel=args.fire_channel,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        f"DONE {args.backend} {args.dataset} ({args.preprocess}): "
        f"AP50={result['ap50']:.4f} F1@0.25={result['at_025']['f1']:.4f} "
        f"bestF1={result['best_f1']['f1']:.4f}@{result['best_f1']['conf']} "
        f"emptyFP_imgs={result['at_025']['empty_fp_images']}/{result['at_025']['empty_images']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

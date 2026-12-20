"""Interactive, CPU-only local playback. Synthetic sensor values. No device or broker API."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from offline_video_fusion_bench import Detector, detect_view, digest, offline_profile
from fusion import Frame, MAX_BOXES, VisualPolicy, outside_fraction

KEYS = Path(__file__).resolve().parents[2] / "src" / "key_controls"
if str(KEYS) not in sys.path:
    sys.path.insert(0, str(KEYS))
from fusion_guard import Guard
from fusion_io import Limits

LIMITS = Limits.read(KEYS / "srtp_fireguard.conf")
ORIGIN = 100000
MODES = ("normal", "rise", "gas", "unattended")
WINDOW = "SRTP | Offline kitchen replay"
STAGE = (20, 106, 902, 528)
WHITE = (249, 244, 238)
GREY = (184, 168, 149)
TEAL = (184, 216, 61)
AMBER = (74, 187, 255)
COLORS = {"SAFE": (150, 218, 93), "STOVE_ON": TEAL, "WATCH": AMBER,
          "WARNING": (59, 142, 255), "HIGH": (98, 86, 255)}
BG = (29, 22, 17)
PANEL = (47, 37, 29)


def vis2(frame, prefix):
    """Use the same millionth-pixel wire rounding as the C producer."""
    boxes = []
    for b in sorted(frame.boxes, key=lambda b: -b[4]):
        x1, y1, x2, y2, score = (math.floor(v*1e6/d+.5) for v, d in zip(
            b, (frame.width, frame.height, frame.width, frame.height, 1)))
        if x2 > x1 and y2 > y1 and score >= 250000:
            boxes.append((x1, y1, x2, y2, score))
    header = ("SRTP_VIS2", 1, frame.seq, frame.ms, frame.width, frame.height, len(boxes),
              boxes[0][4] if boxes else 0, prefix)
    return " ".join(map(str, (*header, *(x for box in boxes[:MAX_BOXES] for x in box))))


def sensor_rows(ms, mode, onset):
    i = ms // 1000
    temp = 25 + min(20, 2*max(0, i-onset)) if mode == "rise" else 25
    gas = 730 if mode == "gas" and i >= onset else 420
    seq, stamp = 1000+i, ORIGIN+i*1000
    return (f"v1 1 {seq} {stamp} 1 {temp} {seq} {stamp} 1 {gas}",
            f"v2 {seq} 1 {temp} 55 1 970 0 {gas} 800", temp, gas)


def label(d):
    if d.level:
        return ("SAFE", "WATCH", "WARNING", "HIGH")[d.level]
    return "STOVE_ON" if d.visual and d.visual["inside"] else "SAFE"


class Replay:
    """Per-video guard with a synthetic, separately clocked 1 Hz environment."""
    def __init__(self, profile, sha, policy, mode="normal", onset=5):
        self.mode, self.onset = mode, onset
        self.guard = Guard(replace(profile, model_sha256=sha), LIMITS, policy=policy)
        self.events = []
        self.ms = -1
        self.last = None
        self.crop = None
        self.decision = None
        self.temp, self.gas = 25, 420
        for t in range(-LIMITS.window*1000, 0, 1000):
            env, status, _, _ = sensor_rows(t, "normal", 0)
            self.guard.step(ORIGIN+t, None, env, status)

    def note(self, message):
        self.events.append(dict(ms=max(0, self.ms), text=message))

    def configure(self, roi, threshold):
        # Changes invalidate old spatial votes, never clear an independent S3 latch.
        old = self.guard.profile
        self.guard.profile = self.guard.fusion.profile = replace(old, roi=roi, min_score=threshold)
        self.guard.last_vision = None
        self.guard.fusion.reset_visual("ROI or threshold changed")
        self.last = None
        self.note("ROI / score updated")
        self.events[-1].update(roi=roi, threshold=threshold)

    def feed(self, frame, *, patches=None):
        if frame.ms <= self.ms:
            raise ValueError("playback requires new frames in increasing media time")
        if self.ms//1000 != frame.ms//1000:
            self.sample = sensor_rows(frame.ms, self.mode, self.onset)
        self.ms = frame.ms
        return self.recheck(frame, patches=patches)

    def recheck(self, frame, *, patches=None):
        env, status, self.temp, self.gas = self.sample
        line = vis2(frame, self.guard.profile.model_sha256[:16])
        self.decision = self.guard.step(ORIGIN+self.ms, line, env, status,
                                        present=self.mode != "unattended", patches=patches)
        d = self.decision
        key = label(d), tuple(r for r in d.reasons if r.isascii()), d.faults
        if self.last != key:
            self.note("  ".join([key[0], *key[1], *d.faults]))
            self.last = key
        return d


def fit(size):
    w, h = size
    x, y, width, height = STAGE
    scale = min(width/w, height/h)
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    return x+(width-rw)//2, y+(height-rh)//2, rw, rh


def selection(start, end, viewport):
    """Use the video viewport only, including portrait letterbox and reverse drags."""
    x, y, w, h = viewport
    if not x <= start[0] <= x+w or not y <= start[1] <= y+h:
        return None
    u = sorted(max(0., min(1., (p[0]-x)/w)) for p in (start, end))
    v = sorted(max(0., min(1., (p[1]-y)/h)) for p in (start, end))
    if (u[1]-u[0])*w < 8 or (v[1]-v[0])*h < 8:
        return None
    return u[0], v[0], u[1], v[1]


class Drag:
    def __init__(self, viewport):
        self.viewport = viewport
        self.start = self.end = self.ready = None

    def __call__(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = self.end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.start:
            self.end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.start:
            self.ready = selection(self.start, (x, y), self.viewport)
            self.start = self.end = None


def timestamp(ms):
    return f"{ms//60000:02d}:{ms//1000%60:02d}.{ms%1000:03d}"


def text(out, s, x, y, size=.5, color=WHITE, thickness=1):
    cv2.putText(out, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


def render(bgr, f, engine, progress, paused, drag=None):
    out = np.full((784, 1280, 3), BG, np.uint8)
    p, d = engine.guard.profile, engine.decision
    state = label(d)
    accent = COLORS[state]
    x, y, w, h = fit(p.frame)
    text(out, "SRTP   /   Kitchen replay", 22, 42, .86, WHITE, 2)
    text(out, "OFFLINE    /    ONNX CPU    /    SIMULATED SENSORS    /    NO ACTUATOR", 24, 74, .47, GREY)
    text(out, ("PAUSE   " if paused else "PLAY   ")+timestamp(f.ms), 685, 61, .6, TEAL, 2)
    cv2.rectangle(out, (20, 106), (922, 634), (16, 14, 12), -1)
    out[y:y+h, x:x+w] = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)

    def rectangle(rect, color, title):
        a, b, c, e = [round(m+k*z) for m, z, k in zip((x, y, x, y), (w, h, w, h), rect)]
        cv2.rectangle(out, (a, b), (c-1, e-1), color, 2, cv2.LINE_AA)
        width = cv2.getTextSize(title, 0, .46, 1)[0][0]+14
        left, top = min(a, x+w-width), b-22 if b-y >= 22 else b
        cv2.rectangle(out, (left, top), (left+width, top+21), color, -1)
        text(out, title, left+6, top+15, .46, BG)

    if engine.crop:
        rectangle(engine.crop, (242, 172, 114), "MODEL VIEW")
    rectangle(p.roi, TEAL, "STOVE ROI")
    if drag and drag.start:
        box = selection(drag.start, drag.end, drag.viewport)
        if box:
            rectangle(box, WHITE, "NEW ROI")
    for box in f.boxes:
        if box[4] < p.min_score:
            continue
        norm = tuple(z/s for z, s in zip(box, p.frame*2))
        outside = outside_fraction((*norm, box[4]), p.roi) >= p.min_outside
        rectangle(norm, AMBER if outside else COLORS["SAFE"],
                  f"{'OUT' if outside else 'IN'} {box[4]:.2f}")
    cv2.rectangle(out, (942, 20), (1260, 634), PANEL, -1)
    policy = engine.guard.policy
    text(out, f"FUSION  /  S{d.level}      {policy.n} of {policy.m}", 962, 57, .53, GREY)
    text(out, state, 959, 104, 1.07, accent, 2)
    ev = d.visual or {}
    for k, (a, b) in enumerate((
            ("Inside / outside", f"{ev.get('inside', 0)} / {ev.get('outside', 0)}"),
            ("Stove time", f"{ev.get('stove_ms', 0)/1000:.1f} s"),
            ("Score floor", f"{p.min_score:.2f}"),
            ("Temp / MQ-2", f"{engine.temp} C  {engine.gas} mV"),
            ("Scenario", engine.mode.upper()))):
        text(out, a, 962, 146+32*k, .46, GREY)
        text(out, b, 1100, 146+32*k, .48)
    cv2.line(out, (962, 302), (1240, 302), GREY, 1)
    text(out, "EVENTS  /  MEDIA TIME", 962, 336, .5, GREY)
    for i, e in enumerate(engine.events[-6:]):
        text(out, timestamp(e["ms"]), 962, 369+45*i, .42, TEAL)
        text(out, e["text"][:33], 962, 388+45*i, .42)
    cv2.line(out, (22, 662), (1257, 662), PANEL, 5)
    cv2.line(out, (22, 662), (22+round(1235*min(1., progress)), 662), TEAL, 5)
    text(out, "Drag stove ROI    /    SPACE pause    /    N step    /    +/- score    /    R restore ROI"
         "    /    Q exit", 23, 707, .55)
    text(out, "1 normal    2 heat rise    3 gas trip    4 unattended     |     HIGH is latched until replay restarts",
         23, 750, .51, GREY)
    return out


def controls(engine, f, key, drag, default_roi):
    current = engine.guard.profile
    threshold, roi = current.min_score, current.roi
    if key in (ord("+"), ord("="), ord("-")):
        threshold = max(.25, min(1., round(threshold+(-.05 if key == ord("-") else .05), 2)))
    if key == ord("r"):
        roi = default_roi
    if drag.ready:
        roi, drag.ready = drag.ready, None
    if (roi, threshold) != (current.roi, current.min_score):
        engine.configure(roi, threshold)
        engine.recheck(f)
    if ord("1") <= key <= ord("4"):
        engine.mode = MODES[key-ord("1")]
        engine.onset = engine.ms//1000 + 1
        engine.note("Next sample: "+engine.mode)


def run(args):
    if not args.model.is_file() or not args.video.is_file():
        raise ValueError("provide a local video and model")
    if not 1 <= args.threads <= 32 or args.onset < 0 or args.frames is not None and args.frames < 1:
        raise ValueError("invalid thread count, onset or frame limit")
    if not .25 <= args.threshold <= 1:
        raise ValueError("VIS2 requires score >= .25")
    for path in (args.timeline, args.snapshot):
        if path and path.exists():
            raise ValueError("output must be a new file")
    if args.timeline and args.snapshot and args.timeline.resolve() == args.snapshot.resolve():
        raise ValueError("timeline and snapshot must be different")
    policy = VisualPolicy(n=args.n, m=args.m, stove_long_ms=args.stove_long_ms,
                          reflection="flag", max_box_area_ratio=args.max_box_area_ratio)
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    sha = digest(args.model)
    detector = Detector(args.model, args.threads, args.resize, args.abi)
    cap = cv2.VideoCapture(str(args.video), cv2.CAP_FFMPEG)
    engine, drag, f = None, None, None
    paused, stop = args.paused, False
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not 0 < fps <= 1000:
            raise ValueError("unreadable local video or invalid frame rate")
        index = 0
        while not stop and (args.frames is None or index < args.frames):
            start = time.monotonic()
            ok, bgr = cap.read()
            if not ok:
                break
            size = bgr.shape[1::-1]
            stamp = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not engine:
                first = stamp
                profile = replace(offline_profile(size, args.roi, args.min_outside),
                                  min_score=args.threshold)
                engine = Replay(profile, sha, policy, args.mode, args.onset)
                engine.crop = args.stove_crop
                drag = Drag(fit(size))
                if not args.headless:
                    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
                    cv2.setMouseCallback(WINDOW, drag)
            if engine.guard.profile.frame != size:
                raise ValueError("changing video size")
            ms = round(stamp-first) if math.isfinite(stamp-first) else -1
            if ms <= engine.ms:
                ms = max(round(index*1000/fps), engine.ms + max(1, round(1000/fps)))
            boxes = detect_view(detector, bgr, .25, args.stove_crop)
            index += 1
            f = Frame(index, ms, *size, len(boxes), boxes)
            engine.feed(f)
            if args.snapshot:
                last_image = bgr
            if args.headless:
                continue
            while True:
                cv2.imshow(WINDOW, render(bgr, f, engine, index/max(1, count), paused, drag))
                delay = max(1, round(1000/fps - 1000*(time.monotonic()-start)))
                key = cv2.waitKey(25 if paused or drag.start else min(delay, 50)) & 255
                if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    stop = True
                    break
                controls(engine, f, key, drag, profile.roi)
                if key == ord(" "):
                    paused = not paused
                    if not paused and not drag.start:
                        break
                if key == ord("n"):
                    paused = True
                    break
                if not paused and not drag.start and time.monotonic()-start >= 1/fps - .001:
                    break
        if not engine:
            raise ValueError("video contains no readable frames")
        if digest(args.model) != sha:
            raise ValueError("model changed during playback")
        report = dict(video=args.video.name, model_sha256=sha, frames=index, resize=args.resize,
                      stove_crop=args.stove_crop, synthetic=True, hardware_validated=False,
                      n=args.n, m=args.m, stove_long_ms=args.stove_long_ms, initial_mode=args.mode,
                      max_box_area_ratio=args.max_box_area_ratio, min_outside=args.min_outside,
                      roi=engine.guard.profile.roi, threshold=engine.guard.profile.min_score,
                      state=label(engine.decision), events=engine.events, last=engine.decision.record())
        if args.timeline:
            with args.timeline.open("x", encoding="utf-8") as out:
                json.dump(report, out, indent=2, ensure_ascii=False)
        if args.snapshot:
            image = render(last_image, f, engine, index/max(1, count), paused)
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError("could not encode snapshot")
            with args.snapshot.open("xb") as out:
                out.write(encoded.tobytes())
        return report
    finally:
        cap.release()
        if not args.headless and engine:
            cv2.destroyAllWindows()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--abi", choices=("vendor80_640", "native1_640x384"), default="vendor80_640")
    p.add_argument("--resize", choices=("opencv", "release"), default="release")
    p.add_argument("--roi", nargs=4, type=float, help="normalized stove ROI, drag to adjust")
    p.add_argument("--stove-crop", nargs=4, type=float, help="optional normalized model input crop")
    p.add_argument("--threshold", default=.25, type=float)
    p.add_argument("--min-outside", default=.35, type=float)
    p.add_argument("--max-box-area-ratio", default=.12, type=float)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--m", type=int, default=5)
    p.add_argument("--stove-long-ms", type=int, default=10000, help="short demo interval only")
    p.add_argument("--mode", choices=MODES, default="normal")
    p.add_argument("--onset", type=int, default=5, help="synthetic gas/rise onset seconds")
    p.add_argument("--headless", action="store_true", help="no GUI, run the same guard at CPU speed")
    p.add_argument("--paused", action="store_true")
    p.add_argument("--frames", type=int, help="optional positive frame limit")
    p.add_argument("--timeline", type=Path, help="new local JSON event log")
    p.add_argument("--snapshot", type=Path, help="new local JPEG of last displayed frame")
    report = run(p.parse_args(argv))
    print(f"{report['video']}  {report['frames']} frames  {report['state']}  "
          f"{len(report['events'])} events  CPU simulation only")
    return report


if __name__ == "__main__":
    main()

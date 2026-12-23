"""Linux guard tests. Run directly with the v25 audit directory for replay."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
OUT = "0 0 200000 200000 900000"
IN = "300000 300000 400000 400000 900000"


def vis(i, t, box=OUT):
    return (f"SRTP_VIS2 1 {i} {t} 720 1280 {int(bool(box))} {900000 if box else 0} "
            f"aaaaaaaaaaaaaaaa {box}")


def sensor(i, gas=420, flame=800, temp=26):
    return f"v2 {i} 1 {temp} 50 1 950 0 {gas} {flame}"


def setup(d, roi):
    (d/"stub_valve.sh").write_text('echo "$1" >> commands\n')
    env = dict(PATH=os.defpath, CONF=str(HERE/"srtp_fireguard.conf"), VIS_ENABLE="1",
               VIS_ROI=roi, VIS_FILE=str(d/"vision"), STATUS=str(d/"sensor"),
               STATE=str(d/"state"), LOG=str(d/"events"), EVENT_QUEUE=str(d/"queue"),
               VALVE=str(d/"stub_valve.sh"))
    if shutil.which("busybox"):
        for app in ("awk", "sh", "timeout", "sleep"):
            (d/app).symlink_to(shutil.which("busybox"))
        env["PATH"] = str(d)+":"+os.defpath
    return env


def play(rows, roi="0.25,0.25,0.75,0.75", **settings):
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        env = setup(d, roi)
        env.update(settings)
        ticks = []
        for i, (t, status, frame) in enumerate(rows):
            (d/f"s{i}").write_text(status+"\n")
            (d/f"v{i}").write_text(frame+"\n")
            ticks.append(f"{t} s{i} v{i}\n")
        result = subprocess.run(["sh", HERE/"fire_guard.sh", "replay"], env=env, cwd=d,
                                input="".join(ticks), text=True, capture_output=True, timeout=15)
        assert result.returncode == 0, result.stderr
        states = [s.split() for s in result.stdout.splitlines()]
        assert len(states) == len(ticks), (result.stderr, result.stdout[:100])
        events = list(map(json.loads, (d/"events").read_text().splitlines()))
        assert events == [json.loads(f.read_text()) for f in sorted((d/"queue").glob("*.json"))]
        return states, events, (d/"commands").read_text().splitlines()


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux daemon")
class BoardGuard(unittest.TestCase):
    def test_stove_flash(self):
        frames = [IN]*7 + ["0 0 999999 999999 900000"] + [""]*8
        states, _, _ = play((i*167, sensor(i), vis(i, i*167, b)) for i, b in enumerate(frames, 1))
        self.assertTrue(all(s[:2] == ["NORMAL", "open"] for s in states))

    def test_overlap(self):
        states, events, _ = play((i*167, sensor(i, 650 if i>=12 else 420), vis(i, i*167))
                                 for i in range(1, 35))
        self.assertEqual(states[2][:2], ["WATCH", "open"])
        self.assertEqual(states[7][:2], ["WARNING", "closed"])
        self.assertEqual(events[-1]["level"], "HIGH")

    def test_fault_freeze_stale(self):
        rows = [(i*167, sensor(i), vis(i, i*167)) for i in range(1, 5)]
        rows += [(900, sensor(5, -1), rows[-1][2]), (2400, sensor(6), rows[-1][2]),
                 (8500, sensor(6), rows[-1][2]), (8700, sensor(7), vis(5, 8700))]
        states, _, _ = play(rows)
        self.assertEqual(states[4][1:3], ["open", "FAULT"])
        self.assertEqual(states[5], ["NORMAL", "open", "-", "VIS_STALE"])
        self.assertEqual(states[6][1:3], ["closed", "BRIDGE_FREEZE"])
        self.assertEqual(states[7][:2], ["NORMAL", "open"])

    def test_gap_duplicate(self):
        rows = [(i*167, sensor(i), vis(i, i*167)) for i in range(1, 8)]
        rows += [(1200+i*20, sensor(8), rows[-1][2]) for i in range(10)]
        rows += [(1700, sensor(9), vis(8, 1700))]
        states, _, _ = play(rows)
        self.assertEqual(states[-1][:2], ["NORMAL", "open"])
        self.assertTrue(all(s[1]=="open" for s in states))

    def test_sensor_only(self):
        rows = [(i*1000, sensor(i+1, temp=34 if i==30 else 26), "") for i in range(31)]
        rows += [(31000, sensor(32, -1, 1200), ""), (32000, sensor(33, temp=60), "")]
        _, events, _ = play(rows)
        self.assertEqual([e["reason"] for e in events], ["NORMAL", "rise", "flame", "heat"])

    def test_visual_recovery(self):
        rows = [(i*167, sensor(i), vis(i, i*167, OUT if i<=10 else IN)) for i in range(1, 26)]
        states, _, commands = play(rows)
        self.assertEqual(states[10][:2], ["NORMAL", "closed"])
        self.assertEqual(states[-1][:2], ["NORMAL", "open"])
        self.assertEqual(commands, ["open", "close", "open", "close"])

    def test_hook_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            env = setup(d, "0.25,0.25,0.75,0.75")
            hook = d/"hook"
            hook.write_text('#!/bin/sh\n[ -f retry ] || { touch retry; exit 1; }\ncat "$1" >> sent\n')
            hook.chmod(0o700)
            env.update(MQTT_HOOK=str(hook))
            (d/"sensor").write_text(sensor(1)+"\n")
            proc = subprocess.Popen(["sh", HERE/"fire_guard.sh", "run"], cwd=d, env=env)
            try:
                for _ in range(110):
                    if (d/"sent").exists() and not list((d/"queue").glob("*.json")):
                        break
                    time.sleep(.05)
                self.assertEqual((d/"sent").read_text(), (d/"events").read_text())
                self.assertFalse(list((d/"queue").glob("*.json")))
            finally:
                proc.terminate()
                proc.wait(timeout=5)

    def test_live_atomic_vis2(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            env = setup(d, "0.25,0.25,0.75,0.75")
            (d/"sensor").write_text(sensor(1)+"\n")
            proc = subprocess.Popen(["sh", HERE/"fire_guard.sh", "run"], cwd=d, env=env)
            try:
                for i in range(1, 14):
                    (d/"new").write_text(vis(i, i*167)+"\n")
                    (d/"new").replace(d/"vision")
                    time.sleep(.167)
                self.assertEqual((d/"commands").read_text().splitlines(), ["open", "close"])
                time.sleep(1.9)
                self.assertIn("VIS_STALE", (d/"state").read_text())
                self.assertEqual((d/"commands").read_text().splitlines(), ["open", "close"])
            finally:
                proc.terminate()
                proc.wait(timeout=5)

    def test_blocked_hook(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            env = setup(d, "0.25,0.25,0.75,0.75")
            hook = d/"hook"
            hook.write_text('#!/bin/sh\ntouch waiting\nexec sleep 10\n')
            hook.chmod(0o700)
            env.update(MQTT_HOOK=str(hook), MQTT_TIMEOUT="3")
            (d/"sensor").write_text(sensor(1)+"\n")
            proc = subprocess.Popen(["sh", HERE/"fire_guard.sh", "run"], cwd=d, env=env)
            try:
                def wait(check, seconds):
                    end = time.monotonic()+seconds
                    while not check():
                        self.assertIsNone(proc.poll())
                        self.assertLess(time.monotonic(), end)
                        time.sleep(.02)
                wait((d/"waiting").exists, 5)
                (d/"new").write_text(sensor(2, 650)+"\n")
                (d/"new").replace(d/"sensor")
                wait(lambda: "close" in (d/"commands").read_text(), 1)
                wait(lambda: len(list((d/"queue").glob("*.json"))) >= 2, 1)
            finally:
                proc.terminate()
                proc.wait(timeout=5)


def audit(root):
    report = json.loads((root/"summary.json").read_text())
    assert report["model_sha256"].startswith("57a2d8ecb9d7f56b")
    for i in (0, 1, 2, 3, 7):
        video = report["videos"][i]
        w, h = video["width"], video["height"]
        rows = []
        for line in (root/f"audit_{i:03d}.jsonl").read_text().splitlines():
            frame = json.loads(line)
            boxes = sorted((b["xyxy_score"] for b in frame["boxes"] if b["xyxy_score"][4]>=.25),
                           key=lambda b: -b[4])
            data = [round(x*1e6/scale) for b in boxes[:12] for x, scale in zip(b, (w,h,w,h,1))]
            t, seq = frame["ms"], frame["seq"]
            fields = ["SRTP_VIS2", 1, seq, t, w, h, len(boxes), data[4] if data else 0,
                      report["model_sha256"][:16], *data]
            rows.append((t, sensor(1+t//500), " ".join(map(str, fields))))
        states, events, commands = play(rows, ",".join(map(str, video["profile"]["roi"])))
        print(video["video"], dict(Counter(s[0] for s in states)), "commands", commands)
        for e in events:
            print(json.dumps(e, separators=(",", ":")))
        reference = [json.loads(line)["scan"]["0.25"]
                     for line in (root/f"trace_{i:03d}.jsonl").read_text().splitlines()]
        assert [(row[0], state[0]) for row, state in zip(rows, states)] == [
            (r["ms"], r["state"]) for r in reference if "seq" in r]
        assert len(states)==video["frames"]
        assert all(s[2:]==["-", "-"] for s in states)
        if i==7:
            assert next(e["ms"] for e in events if e["level"]=="WARNING")==3670
            assert commands[:-1] == ["open", "close", "open"]
        else:
            assert all(s[:2]==["NORMAL", "open"] for s in states)


if __name__ == "__main__":
    if len(sys.argv)==2 and Path(sys.argv[1]).is_dir():
        audit(Path(sys.argv[1]))
    else:
        unittest.main()

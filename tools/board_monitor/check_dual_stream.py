"""WSL/Linux validation. Acknowledge each BusyBox tick before C++ replaces vision.v2."""
import argparse
import gzip
import json
from pathlib import Path
import random
import select
import struct
import subprocess
import sys
import tempfile
from contextlib import ExitStack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"src/key_controls"))
from test_board_guard import setup, sensor, play
from field_session import packet, preview


def receive(proc):
    if not select.select([proc.stdout], [], [], 10)[0]:
        raise TimeoutError(proc.args)
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError((proc.args, proc.poll()))
    return line.split()


def stress(lines, roi):
    for mode in ("jitter", "drop", "freeze", "gas_pts", "gas", "fault", "bridge"):
        rng = random.Random(200)
        rows = []
        now = 0
        for i, line in enumerate(lines):
            fields = line.split()
            if mode == "gas":
                now = i*250
            elif mode == "jitter":
                now += rng.randint(150, 450)
            else:
                now = int(fields[3]) + (433 if mode == "drop" and i >= 24 else 0)
            fields[3] = str(now)
            frame = rows[-1][2] if mode == "freeze" and 24 <= i < 39 else " ".join(fields)
            gas = 650 if (mode.startswith("gas") and i >= 17) or (mode == "fault" and i == 21) else 420
            flame = "-" if mode == "fault" and 22 <= i < 57 else 800
            rows.append((now, sensor(1 if mode == "bridge" else i+1, gas, flame), frame))
        states, events, _ = play(rows, roi)
        if mode == "jitter":
            assert any(s[1] == "closed" for s in states) and states[-1][1] == "open"
        if mode == "freeze":
            assert states[37][3] == "VIS_STALE" and states[39][3] == "-"
        if mode == "drop":
            assert rows[24][0]-rows[23][0] == 600 and states[24][0] == "NORMAL"
        if mode == "fault":
            assert all(s[1:3] == ["closed","FAULT"] for s in states[22:57])
            assert states[-1][1:3] == ["open","-"]
        if mode == "bridge":
            assert states[-1][1:3] == ["closed","BRIDGE_FREEZE"]
        if mode.startswith("gas"):
            assert all(s[1]=="closed" for s in states[17:])
        if mode == "gas":
            assert any(s[0]=="HIGH" for s in states), events
        print(mode, [(e["ms"],e["level"],e["valve"],e["fault"] or e["vision"]) for e in events], flush=True)


def run(meta, exe, d, baseline):
    m = json.loads(meta.read_text())
    dims = m["input"] + m["output"] + m["size"] + m["resized"]
    count = 4*m["output"][1]*m["output"][2]
    idx = int(meta.stem.split("_")[-1])
    ref = json.loads((baseline.parent/"v22_roi_cases.json").read_text())[m["video"]]
    native = m["output"][1] == 5
    if not native:
        baseline = baseline.parent/"m4_v24_vendor80_roi6"
    reference = json.loads((baseline/"summary.json").read_text())
    assert reference["model_sha256"] == m["sha"]
    case = reference["videos"][idx]
    scans = [json.loads(s)["scan"]["0.25"] for s in (baseline/f"trace_{idx:03}.jsonl").read_text().splitlines()]
    refs = [r for r in scans if "seq" in r]
    assert len(refs) == len(m["records"])
    assert m["roi"] == ref["roi"] and case["sha256"] == ref["sha256"]
    lines = []
    roi = ",".join(map(str, m["roi"]))
    peak = [0., 0., 0., 0.]
    total = 0
    with ExitStack() as stack:
        def start(args, env=None):
            return stack.enter_context(subprocess.Popen(args, cwd=d, env=env, stdin=subprocess.PIPE,
                                                        stdout=subprocess.PIPE))
        env = setup(d, roi)
        assert (d/"awk").is_symlink()
        guard = start(["sh", HERE.parents[1]/"src/key_controls/fire_guard.sh", "replay"], env)
        decoder = start([exe, *map(str,dims), m["sha"][:16]])
        stream = stack.enter_context(gzip.open(meta.with_suffix(".f32.gz"), "rb"))
        for i, record in enumerate(m["records"]):
            ms, expected = record["ms"], record["boxes"]
            raw = stream.read(count)
            assert len(raw)==count
            decoder.stdin.write(struct.pack("<Q", ms)+raw)
            decoder.stdin.flush()
            line = receive(decoder)
            assert int(line[0])==len(expected) and len(line)==1+5*len(expected)
            # Round-trip the driver's nine significant digits to the source float32.
            actual = [struct.unpack("f", struct.pack("f", float(s)))[0] for s in line[1:]]
            fields = (d/"vision.v2").read_text().split()
            assert fields[:7]==["SRTP_VIS2","1",str(i+1),str(ms),*map(str,m["size"]),str(len(expected))]
            assert fields[8]==m["sha"][:16] and len(fields)==9+5*min(12,len(expected))
            total += len(expected)
            for j, box in enumerate(expected):
                for k, value in enumerate(box):
                    error = abs(value-actual[5*j+k])
                    assert error < (1e-5 if k==4 else .01)
                    peak[int(k==4)] = max(peak[int(k==4)], error)
                    if j<12:
                        scale = 1 if k==4 else m["size"][k%2]
                        wire = int(fields[9+5*j+k])*scale/1e6
                        peak[2+int(k==4)] = max(peak[2+int(k==4)], abs(value-wire))
            lines.append(" ".join(fields))
            (d/"sensor").write_text(sensor(1+ms//500)+"\n")
            guard.stdin.write(f"{ms} sensor vision.v2\n".encode())
            guard.stdin.flush()
            state = [s.decode() for s in receive(guard)]
            start_ms, end_ms = (3670,8509) if native else (4505,9009)
            want = "closed" if idx == 7 and start_ms <= ms < end_ms else "open"
            assert refs[i]["ms"] == ms and state == [refs[i]["state"],want,"-","-"], (ms,state,refs[i])
        assert not stream.read(1)
        decoder.stdin.close()
        assert decoder.wait(timeout=5)==0
        guard.stdin.close()
        assert guard.wait(timeout=5)==0
        events = [json.loads(s) for s in (d/"events").read_text().splitlines()]
        commands = (d/"commands").read_text().splitlines()[:-1]
        print([(e["ms"],e["reason"],e["valve"]) for e in events], commands, flush=True)
        assert commands==(["open","close","open"] if idx==7 else ["open"])
        out = meta.with_suffix("")
        out.mkdir(exist_ok=True)
        (out/"vision.v2").write_text("\n".join(lines)+"\n")
        (out/"fire_guard.log").write_bytes((d/"events").read_bytes())
        frames = list(map(packet, lines))
        for frame, (_, _, visual), ref_state in zip(frames, preview(frames, m["roi"]), refs):
            latest = next(e for e in reversed(events) if e["ms"] <= frame.ms)
            assert visual == latest["reason"] and latest["level"] == ref_state["state"]
        if idx == 7:
            stress(lines, roi)
    assert peak[2]<.01 and peak[3]<1e-5
    print(meta.stem, m["video"], len(m["records"]), total, peak, flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for arg in ("exe", "directory", "baseline"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    subprocess.run([args.exe.resolve()], check=True)
    for abi in ("native1_640x384", "vendor80_640"):
        for i in range(9):
            with tempfile.TemporaryDirectory() as folder:
                run(args.directory/f"{abi}_{i}.json", args.exe.resolve(), Path(folder), args.baseline)

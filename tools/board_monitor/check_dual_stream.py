"""WSL/Linux validation. Acknowledge each BusyBox tick before C++ replaces vision.v2."""
import argparse
import gzip
import json
from pathlib import Path
import select
import struct
import subprocess
import sys
import tempfile
from contextlib import ExitStack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"src/key_controls"))
from test_board_guard import setup, sensor


def receive(proc):
    if not select.select([proc.stdout], [], [], 10)[0]:
        raise TimeoutError(proc.args)
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError((proc.args, proc.poll()))
    return line.split()


def run(meta, exe, d, baseline):
    m = json.loads(meta.read_text())
    dims = m["input"] + m["output"] + m["size"] + m["resized"]
    count = 4*m["output"][1]*m["output"][2]
    use_guard = m["output"][1] == 5 and m["video"] in ("0.mp4", "1.mp4", "teppanyaki_1080p.webm")
    peak = [0., 0., 0., 0.]
    total = 0
    with ExitStack() as stack:
        def start(args, env=None):
            return stack.enter_context(subprocess.Popen(args, cwd=d, env=env, stdin=subprocess.PIPE,
                                                        stdout=subprocess.PIPE))
        if use_guard:
            env = setup(d, ",".join(map(str, m["roi"])))
            assert (d/"awk").is_symlink()
            guard = start(["sh", HERE.parents[1]/"src/key_controls/fire_guard.sh", "replay"], env)
            idx = int(meta.stem.split("_")[-1])
            refs = [json.loads(s)["scan"]["0.25"] for s in
                    (baseline/f"trace_{idx:03}.jsonl").read_text().splitlines()]
            refs = [r for r in refs if "seq" in r]
            assert len(refs) == len(m["records"])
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
            if use_guard:
                (d/"sensor").write_text(sensor(1+ms//500)+"\n")
                guard.stdin.write(f"{ms} sensor vision.v2\n".encode())
                guard.stdin.flush()
                state = [s.decode() for s in receive(guard)]
                want = "closed" if idx==7 and 3670<=ms<8509 else "open"
                assert refs[i]["ms"]==ms and state==[refs[i]["state"],want,"-","-"], (ms,state)
        assert not stream.read(1)
        decoder.stdin.close()
        assert decoder.wait(timeout=5)==0
        if use_guard:
            guard.stdin.close()
            assert guard.wait(timeout=5)==0
            events = [json.loads(s) for s in (d/"events").read_text().splitlines()]
            commands = (d/"commands").read_text().splitlines()[:-1]  # EXIT trap closes valve
            assert commands==(["open","close","open"] if idx==7 else ["open"])
            print([(e["ms"],e["reason"],e["valve"]) for e in events], commands)
    assert peak[2]<.01 and peak[3]<1e-5
    print(meta.stem, m["video"], len(m["records"]), total, peak, flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for arg in ("exe", "directory", "baseline"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    subprocess.run([args.exe.resolve()], check=True)
    for abi in ("native1_640x384", "vendor80_640"):
        for i in (7,0,1,4,5,6):
            with tempfile.TemporaryDirectory() as folder:
                run(args.directory/f"{abi}_{i}.json", args.exe.resolve(), Path(folder), args.baseline)

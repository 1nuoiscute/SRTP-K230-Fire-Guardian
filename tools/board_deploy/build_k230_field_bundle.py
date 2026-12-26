"""Build a local, pinned, LF-only transfer directory. Never download releases."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ROOT/"src/key_controls"
PINS = {
    "single_owner_vision.elf": "e46ad0197bc5ebbdd9f9f5a105c0a4cbfae570d39258d778d87f7440b916ab3a",
    "v25.kmodel": "baf99b06a9cf978a9c48464c7baaf97338530fb01b3b43d5c7bb4820d1719d75",
    "v24.kmodel": "04b9ba7a8bf3568abe39cab4bba50c355457428efa50bfc4d9ff467d05ea22b4",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(deploy):
    out = ROOT/"artifacts/m9_k230_field_bundle"
    out.parent.mkdir(exist_ok=True)
    sources = {"single_owner_vision.elf": ROOT/"artifacts/m8/elf/single_owner_vision.elf"}
    for key, suffix in (("v25", "yolo11n_v25_native1_640x384"), ("v24", "v24_dropin640")):
        model, = deploy.glob(f"*_{suffix}/last640.kmodel")
        sources[key+".kmodel"] = model
    files = {k: v.read_bytes() for k, v in sources.items()}
    for name, expected in PINS.items():
        if digest(files[name]) != expected:
            raise ValueError(f"unapproved {name}")
    for name in ("fire_guard.sh fire_guard.awk srtp_fireguard.conf S96srtp_fire_guard "
                 "srtp_fire_guard_launch valve_ctl.sh relay_gpio.sh").split():
        files[name] = (KEY/name).read_text(encoding="utf8").encode()
    for name in ("k230_stage_and_rollback.sh", "mqtt_hook.sh", "stub_valve.sh", "GUIDE.md"):
        files[name] = (HERE/name).read_text(encoding="utf8").encode()
    files["BUNDLE_MANIFEST.json"] = json.dumps({
        "format": 1, "hardware_validated": False,
        "models": {"v25": "native1_640x384", "v24": "vendor80_640"},
        "files": {k: dict(bytes=len(v), sha256=digest(v)) for k, v in files.items()}
    }, indent=2).encode()+b"\n"
    files["BYTES.txt"] = "".join(f"{len(v)} {k}\n" for k, v in files.items()).encode()
    files["SHA256SUMS.txt"] = "".join(f"{digest(v)}  {k}\n" for k, v in files.items()).encode()
    if out.exists() and set(p.name for p in out.iterdir()) - files.keys():
        raise ValueError("unexpected files in output")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        out.mkdir(exist_ok=True)
        for k, data in files.items():
            p = Path(tmp)/k
            p.write_bytes(data)
            p.replace(out/k)
            if (out/k).read_bytes() != data:
                raise IOError(k)
    print(out, len(files), sum(map(len, files.values())), digest(files["SHA256SUMS.txt"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", type=Path, default=ROOT/"model_work/deploy")
    build(parser.parse_args().deploy)

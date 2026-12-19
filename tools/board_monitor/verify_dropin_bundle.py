"""Read-only SHA-256, size and ABI cross-check for SRTP Drop-in releases."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

MANIFEST = "RELEASE_MANIFEST.json"
CHECKSUMS = "SHA256SUMS.txt"
DROPIN = "last640.kmodel"
ABI = {"input_shape": [1, 3, 640, 640], "input_dtype": "uint8",
       "output_shape": [1, 84, 8400], "output_dtype": "float32", "fire_channel": 7}


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def distinct(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"duplicate JSON field {key}")
        obj[key] = value
    return obj


def safe_name(name):
    if (not isinstance(name, str) or any(c in name for c in "\\:\x00\r\n")
            or any(p in ("", ".", "..") or p.endswith((".", " ")) for p in name.split("/"))):
        raise ValueError(f"unsafe relative path {name!r}")
    return name


def inventory(root):
    """Walk regular files only. Never follow an alias inside a supplied bundle."""
    files = {}
    seen = set()
    todo = [root]
    while todo:
        item = todo.pop()
        if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
            raise ValueError(f"linked bundle entry {item.name}")
        if item.is_dir():
            todo.extend(item.iterdir())
        elif item.is_file():
            name = safe_name(item.relative_to(root).as_posix())
            if name.casefold() in seen:
                raise ValueError(f"ambiguous case {name}")
            seen.add(name.casefold())
            files[name] = item
        else:
            raise ValueError(f"non-regular entry {item.name}")
    return files


def read_sums(path):
    sums = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if not match:
            raise ValueError("malformed SHA256SUMS.txt")
        key = safe_name(match[2])
        if key in sums or key == CHECKSUMS:
            raise ValueError(f"duplicate or recursive checksum {key}")
        sums[key] = match[1].lower()
    return sums


def verify(root, *, expected_kmodel=None, expected_onnx=None):
    root = Path(root)
    if not root.is_dir():
        raise ValueError("release directory required")
    files = inventory(root)
    for key in (MANIFEST, CHECKSUMS, DROPIN):
        if key not in files:
            raise ValueError(f"missing {key}")
    sums = read_sums(files[CHECKSUMS])
    manifest = json.loads(files[MANIFEST].read_text(encoding="utf-8-sig"), object_pairs_hook=distinct)
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("release_id"), str)
            or not manifest["release_id"].strip()):
        raise ValueError("missing release_id")
    modern = "abi_contract" in manifest
    contract = manifest.get("abi_contract" if modern else "abi")
    if (not isinstance(contract, dict) or any(contract.get(k) != v for k, v in ABI.items())
            or contract.get("dropin_filename", DROPIN) != DROPIN
            or contract.get("nms_iou", .6) != .6
            or contract.get("zero_channels_max_abs", 0) != 0):
        raise ValueError("incompatible 640 vendor80 ABI")
    layout = contract.get("input_layout", contract.get("preprocess", ""))
    if (not isinstance(layout, str) or "board_top" not in layout
            or "input_layout" in contract and ("NCHW" not in layout or "RGB" not in layout)):
        raise ValueError("expected board_top preprocessing")
    # Legacy v21 writes a payload inventory before the manifest. v22 hashes the manifest too.
    required = files.keys() - {CHECKSUMS}
    if not modern and MANIFEST not in sums:
        required.discard(MANIFEST)
    if sums.keys() != required:
        raise ValueError(f"checksum inventory mismatch {sorted(sums.keys() ^ required)}")
    for name, expected in sums.items():
        if sha(files[name]) != expected:
            raise ValueError(f"SHA-256 mismatch {name}")
    size = files[DROPIN].stat().st_size
    actual = sums[DROPIN]
    entries = {}
    if "files" in manifest or not modern:
        if not isinstance(manifest.get("files"), list):
            raise ValueError("invalid file metadata")
        for entry in manifest["files"]:
            if not isinstance(entry, dict):
                raise ValueError("invalid file row")
            name = safe_name(entry.get("path"))
            if (name in entries or name not in sums or entry.get("sha256") != sums[name]
                    or type(entry.get("bytes")) is not int or entry["bytes"] != files[name].stat().st_size):
                raise ValueError(f"manifest file mismatch {name}")
            entries[name] = entry
        if entries.keys() != sums.keys() - {MANIFEST}:
            raise ValueError("incomplete manifest file list")
    declared_size = contract.get("kmodel_bytes") if modern else entries[DROPIN]["bytes"]
    declared_sha = contract.get("kmodel_sha256") if modern else manifest.get("dropin_kmodel_sha256")
    if type(declared_size) is not int or declared_size != size or not size:
        raise ValueError(f"{DROPIN} byte count mismatch")
    if declared_sha != actual or (expected_kmodel and actual != expected_kmodel.lower()):
        raise ValueError("unexpected KModel digest")
    if any(s != actual for f, s in sums.items() if f.endswith("_640_vendor80.kmodel")):
        raise ValueError("KModel alias differs from last640.kmodel")
    models = {name: s for name, s in sums.items() if name.endswith("_640_vendor80.onnx")}
    if expected_onnx and expected_onnx.lower() not in models.values():
        raise ValueError("unexpected vendor80 ONNX digest")
    return dict(release_id=manifest["release_id"], checked_files=len(sums), kmodel_bytes=size,
                kmodel_sha256=actual, vendor80_onnx=models, manifest_in_sums=MANIFEST in sums,
                hardware_validated=False)


def commands(result):
    """Plain text only. No shell, subprocess, transfer or file writes."""
    expected = result["kmodel_sha256"]
    tag = expected[:16]
    return f"""# 队友手动执行，工具只打印。主机 POSIX shell 位于发布目录。
set -eu
printf '%s  last640.kmodel\\n' '{expected}' | sha256sum -c -
stage=$(mktemp -d)
xz -T1 -c -- last640.kmodel > "$stage/dropin-{tag}.xz"
adb push "$stage/dropin-{tag}.xz" /tmp/dropin-{tag}.xz

# 板端 shell，仅生成候选文件，保留现有运行包。
set -euC
cd /tmp
test ! -e dropin.candidate.kmodel
xz -dc dropin-{tag}.xz > dropin.candidate.kmodel
test "$(wc -c < dropin.candidate.kmodel)" -eq {result["kmodel_bytes"]}
printf '%s  dropin.candidate.kmodel\\n' '{expected}' | sha256sum -c -"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--expected-kmodel-sha256")
    parser.add_argument("--expected-onnx-sha256")
    args = parser.parse_args(argv)
    try:
        result = verify(args.release, expected_kmodel=args.expected_kmodel_sha256,
                        expected_onnx=args.expected_onnx_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1
    print("PASS", json.dumps(result, ensure_ascii=False))
    print(commands(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Check a single K230 trial. This does not certify physical display quality."""
import argparse
import re
from pathlib import Path
from uuid import UUID

PROFILE = {200: 2, 400: 1, 800: 0}
DURATION = {"inference": 0, "camera-only": 600, "control": 1800, "soak": 7200, "panel-check": 60, "gray": 70}
FINGERPRINT = "6ccf4a675a6482c6"  # last640.kmodel, fixed probe input


def clean(text):
    # The host timestamps each serial chunk, including chunks inside a line.
    return re.sub(r"\d\d:\d\d:\d\d\.\d{3} ", "", text).replace("\r", "")


def verify(linux, rt, before, after, mode, mhz):
    linux, rt = clean(linux), clean(rt)
    if before != after or re.search(r"U-Boot SPL|OpenSBI", linux + "\n" + rt):
        raise ValueError("board reboot")
    if not before or before.int == 0:
        raise ValueError("missing boot ID")
    if re.search(r"Kernel panic|SINGLE_EXCEPTION|SINGLE_CAPTURE_ERROR|SINGLE_ERROR |"
                 r"SINGLE_RELEASE_FRAME|PREVIEW_FAILED|FREQ_EXCEPTION|K1SESSION_RESTART|"
                 r"SINGLE_END status=[1-9]", linux + "\n" + rt):
        raise ValueError("runtime failure or retry")

    def one(pattern):
        matches = list(re.finditer(pattern + r"$", rt, re.M))
        if len(matches) != 1:
            raise ValueError(f"expected one record matching {pattern}")
        return matches[0]

    profile = PROFILE[mhz]
    if len(re.findall(r"FREQ_BEGIN |KPU_SET ", rt)) != 1:
        raise ValueError("need one isolated run")
    if mode == "gray":
        if mhz not in (200, 400) or "PREVIEW_" in rt:
            raise ValueError("unexpected gray configuration")
        on = one(r"GRAY_PHASE active elapsed=(\d+\.\d+) load=1")
        off = one(r"GRAY_PHASE after elapsed=(\d+\.\d+) load=0 count=([1-9]\d*)")
        end = one(r"GRAY_COMPLETE elapsed=(\d+\.\d+) count=([1-9]\d*)")
        records = [
            one(f"FREQ_PROFILE requested={profile} actual={profile} ret=0/0"),
            one(f"FREQ_BEGIN profile={profile} gray=1 no_camera=1"),
            one("GRAY_FRAME rgb=128 osd=1 no_camera=1"),
            one("GRAY_PHASE before elapsed=0 load=0"), on, off, end,
            one("GRAY_REFS count=1"), one("GRAY_CLOSE ret=0"),
            one("FREQ_PROFILE requested=0 actual=0 ret=0/0"), one("FREQ_END result=0"),
        ]
        t1, t2, t3 = (float(m[1]) for m in (on, off, end))
        if records != sorted(records, key=lambda m: m.start()) or (
                t1 < 19.99 or t2-t1 < 29.99 or t3-t2 < 19.99):
            raise ValueError("gray phases incomplete or out of order")
        rows = re.findall(r"FREQ_DONE iter=(\d+) hash=(\w+)", rt[on.end():off.start()])
        if (off[2] != end[2] or len(rows) != int(end[2]) or rt.count("FREQ_DONE") != len(rows)
                or any(row != (str(i), FINGERPRINT) for i, row in enumerate(rows, 1))):
            raise ValueError("gray inference mismatch")
        return len(rows)

    if mode == "inference":
        begin = one(f"FREQ_BEGIN profile={profile} count=256 pace=0 no_camera=1 no_vo=1")
        complete = one(f"FREQ_COMPLETE profile={profile} count=256 hash={FINGERPRINT}")
        rows = re.findall(r"FREQ_DONE iter=(\d+) hash=(\w+)", rt[begin.end():complete.start()])
        if rows != [(str(i), FINGERPRINT) for i in range(1, 257)]:
            raise ValueError("missing or inconsistent inference result")
        profiles = re.findall(r"FREQ_PROFILE requested=(\d+) actual=(\d+) ret=0/0", rt)
        if profiles != [(str(profile), str(profile)), ("0", "0")]:
            raise ValueError("profile set or restore missing")
        if one("FREQ_END result=0").start() < complete.end():
            raise ValueError("unexpected probe exit order")
        return 256

    seconds = DURATION[mode]
    display = int(mode != "camera-only")
    records = [
        one(f"KPU_SET profile={profile} ret=0 errno=-?\\d+ requested_hz={mhz}000000 voltage_uv=800000"),
        one(f"KPU_AFTER profile={profile} ret=0"),
        one(f"SINGLE_PROFILE expected={profile} actual={profile} ret=0 seconds={seconds} display={display}"),
        one(r"SINGLE_READY VI0_submit_.*" if display else "SINGLE_READY camera-only VI1_RGB1280x720"),
    ]
    runtime = one(r"SINGLE_RUNTIME elapsed=(\d+\.\d+) frames=(\d+) osd=(\d+)")
    elapsed, frames, osd = runtime.groups()
    if float(elapsed) < seconds or int(frames) == 0 or bool(int(osd)) != bool(display):
        raise ValueError("incomplete duration, inference or OSD")
    progress = re.findall(r"SINGLE_PROGRESS frames=(\d+) elapsed=(\d+\.\d+)", rt)
    if not progress or float(progress[-1][1]) < seconds - 10 or int(progress[-1][0]) > int(frames):
        raise ValueError("missing recent inference progress")
    records.append(runtime)
    if display:
        preview = re.findall(r"PREVIEW_PROGRESS frames=(\d+) elapsed=(\d+\.\d+)", rt)
        if not preview or float(preview[-1][1]) < seconds - 10:
            raise ValueError("missing recent preview progress")
        records.append(one(r"PREVIEW_END frames=[1-9]\d* status=0"))
    elif re.search(r"PREVIEW_|SINGLE_CONNECTOR|SINGLE_PREVIOUS_VO", rt):
        raise ValueError("unexpected display activity")
    records.extend([
        one(f"SINGLE_END status=0 frames={frames}"),
        one(r"K1SESSION_CHILD_END waited=[1-9]\d* status=0"),
        one("K1SESSION_RESTORE ret=0 verify_ret=0 profile=0"),
        one("K1SESSION_END"),
    ])
    if records != sorted(records, key=lambda m: m.start()):
        raise ValueError("out-of-order session records")
    if mode == "panel-check":
        if re.search(r"boxes=[1-9]|SINGLE_KEY[12]", rt):
            raise ValueError("scene or page changed during static panel comparison")
        print(f"Static panel sample: {frames} inferences, {osd} OSD submissions, "
              f"{int(osd)*536*960*4} bytes copied to VO buffers")
    return int(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=DURATION)
    parser.add_argument("mhz", type=int, choices=PROFILE)
    parser.add_argument("before", type=UUID)
    parser.add_argument("after", type=UUID)
    parser.add_argument("com5", type=Path)
    parser.add_argument("com6", type=Path)
    args = parser.parse_args()
    try:
        count = verify(args.com5.read_text(encoding="utf-8", errors="replace"), args.com6.read_text(encoding="utf-8", errors="replace"),
                       args.before, args.after, args.mode, args.mhz)
    except ValueError as exc:
        parser.exit(1, f"FAIL: {exc}\n")
    print(f"Log checks passed: {args.mode} {args.mhz} MHz, {count} results")

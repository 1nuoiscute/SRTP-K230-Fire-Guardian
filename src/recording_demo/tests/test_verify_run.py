import sys
import unittest
from pathlib import Path
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_run import verify, DURATION, FINGERPRINT, PROFILE

BOOT = UUID(int=1)


def trial(mode, mhz=200):
    profile, seconds = PROFILE[mhz], DURATION[mode]
    display = int(mode != "camera-only")
    ready = "VI0_submit_VO1_960x540 VI1_RGB1280x720 one_OSD two_buffers" if display else "camera-only VI1_RGB1280x720"
    preview = f"PREVIEW_PROGRESS frames=17700 elapsed={seconds-3}.00" if display else ""
    end = "PREVIEW_END frames=17800 status=0" if display else ""
    return f"""KPU_SET profile={profile} ret=0 errno=0 requested_hz={mhz}000000 voltage_uv=800000
KPU_AFTER profile={profile} ret=0
SINGLE_PROFILE expected={profile} actual={profile} ret=0 seconds={seconds} display={display}
SINGLE_READY {ready}
{preview}
SINGLE_PROGRESS frames=3670 elapsed={seconds-1}.54
SINGLE_RUNTIME elapsed={seconds}.100 frames=3674 osd={display*42}
{end}
SINGLE_END status=0 frames=3674
K1SESSION_CHILD_END waited=3 status=0
K1SESSION_RESTORE ret=0 verify_ret=0 profile=0
K1SESSION_END
"""


class RunTests(unittest.TestCase):
    def test_matrix(self):
        for mode in ("camera-only", "control", "soak"):
            for mhz in PROFILE:
                log = trial(mode, mhz).replace("SINGLE_RUNTIME", "SINGLE_RU11:10:13.123 NTIME")
                self.assertEqual(verify("", log, BOOT, BOOT, mode, mhz), 3674)

    def test_panel_check(self):
        log = trial("panel-check").replace("osd=42", "osd=1")
        self.assertEqual(verify("", log, BOOT, BOOT, "panel-check", 200), 3674)
        for event in ("boxes=1", "SINGLE_KEY2 data"):
            with self.assertRaisesRegex(ValueError, "scene or page"):
                verify("", log + event, BOOT, BOOT, "panel-check", 200)
        with self.assertRaises(ValueError):
            verify("", log, BOOT, BOOT, "control", 200)

    def test_gray(self):
        log = f"""FREQ_PROFILE requested=2 actual=2 ret=0/0
FREQ_BEGIN profile=2 gray=1 no_camera=1
GRAY_FRAME rgb=128 osd=1 no_camera=1
GRAY_PHASE before elapsed=0 load=0
GRAY_PHASE active elapsed=20.007 load=1
FREQ_DONE iter=1 hash={FINGERPRINT}
GRAY_PHASE after elapsed=50.080 load=0 count=1
GRAY_COMPLETE elapsed=70.088 count=1
GRAY_REFS count=1
GRAY_CLOSE ret=0
FREQ_PROFILE requested=0 actual=0 ret=0/0
FREQ_END result=0
"""
        self.assertEqual(verify("", log, BOOT, BOOT, "gray", 200), 1)
        for bad in (log.replace("20.007", "1.000"), log.replace("50.080", "49.000"),
                    log.replace("70.088", "65.111"), log.replace(FINGERPRINT, "wrong"),
                    log.replace("GRAY_CLOSE ret=0", "GRAY_CLOSE ret=1"),
                    log + "PREVIEW_PROGRESS", log + "FREQ_DONE"):
            with self.assertRaises(ValueError):
                verify("", bad, BOOT, BOOT, "gray", 200)

    def test_negative(self):
        log = trial("camera-only")
        for damaged in (log.replace("600.100", "599.990"), log.replace("actual=2", "actual=1"),
                        log.replace("599.54", "2.10"), log.replace("osd=0", "osd=12"),
                        log + "PREVIEW_FIRST_SUBMIT", log + log, log.replace("K1SESSION_END", ""),
                        log.replace("status=0", "status=2"), log.replace("verify_ret=0", "verify_ret=1")):
            with self.assertRaises(ValueError):
                verify("", damaged, BOOT, BOOT, "camera-only", 200)
        for linux, after in (("U-Boot SPL", BOOT), ("", UUID(int=2))):
            with self.assertRaisesRegex(ValueError, "reboot"):
                verify(linux, log, BOOT, after, "camera-only", 200)
        with self.assertRaises(ValueError):
            verify("", trial("control").replace("1797.00", "1.00"), BOOT, BOOT, "control", 200)

    def test_fingerprint(self):
        rows = "".join(f"FREQ_DONE iter={i} hash={FINGERPRINT}\n" for i in range(1, 257))
        log = f"""FREQ_PROFILE requested=2 actual=2 ret=0/0
FREQ_BEGIN profile=2 count=256 pace=0 no_camera=1 no_vo=1
{rows}FREQ_COMPLETE profile=2 count=256 hash={FINGERPRINT}
FREQ_PROFILE requested=0 actual=0 ret=0/0
FREQ_END result=0
"""
        self.assertEqual(verify("", log, BOOT, BOOT, "inference", 200), 256)
        for bad in (log.replace(FINGERPRINT, "bad", 1), log.replace("iter=89 ", "iter=88 ")):
            with self.assertRaises(ValueError):
                verify("", bad, BOOT, BOOT, "inference", 200)


if __name__ == "__main__":
    unittest.main()

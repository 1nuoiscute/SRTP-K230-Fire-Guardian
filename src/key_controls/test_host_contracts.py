"""Build both ways on the host. Run original guard fixtures with private paths only."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from fusion_io import Limits, Profile, parse_vision, read_record

HERE = Path(__file__).resolve().parent


class HostContracts(unittest.TestCase):
    def build_and_check(self, compiler, standard):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            exe = root / ("fixture.exe" if os.name == "nt" else "fixture")
            subprocess.run([compiler, "-x", "c++" if "++" in standard else "c", "-std="+standard,
                            "-O2", "-Wall", "-Wextra", "-Werror", str(HERE/"test_fusion_contract.c"),
                            "-o", str(exe)], check=True, cwd=root)
            for i, alarm in enumerate((650, 815)):
                case = root / str(i)
                case.mkdir()
                config = case / "fixture.conf"
                config.write_text((HERE/"srtp_fireguard.conf").read_text().replace(
                    "MQ2_ALARM_MV=650", f"MQ2_ALARM_MV={alarm}"), newline="\n")
                subprocess.run([str(exe), str(config)], check=True, cwd=case)
                self.assertEqual(parse_vision(read_record(case/"empty.v2")).frame.total, 0)
                msg = parse_vision(read_record(case/"snapshot.v2"))
                self.assertEqual((msg.session, msg.frame.seq, msg.frame.ms), (199, 1000, 12345678901234))
                self.assertEqual((msg.frame.total, len(msg.frame.boxes)), (15, 12))
                self.assertEqual(msg.frame.boxes[0], (12.8, 14.4, 384., 252., .92))
                self.assertIn(f"MQ2_ALARM_MV={alarm}", (case/"status.txt.mq2").read_text())
                self.assertFalse(list(case.glob("*.next")))

    def test_pc_profile_and_board_config_agree(self):
        limits = Limits.read(HERE/"srtp_fireguard.conf")
        p = Profile.read(HERE.parents[1]/"tools/board_monitor/fusion.profile.example.json")
        self.assertEqual(limits.apply(p), p)
        self.assertFalse(p.calibrated)

    def test_c11_writer_and_display(self):
        self.build_and_check("gcc", "c11")

    def test_cpp17_producer_integration(self):
        self.build_and_check("g++", "c++17")

    def shell_fixture(self, filename, expected):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            script = (HERE/filename).read_text()
            script = script.replace("/sharefs/srtp_clean/key_controls/fire_guard.sh", "./fire_guard.sh")
            script = script.replace("/tmp/", "./")
            self.assertNotIn("/sharefs/", script)
            (root/filename).write_text(script, newline="\n")
            shutil.copyfile(HERE/"fire_guard.sh", root/"fire_guard.sh")
            shell = shutil.which("sh")
            if os.name == "nt" and not shell:
                self.fail("Git Bash sh.exe required")
            result = subprocess.run([shell or "/bin/sh", filename], cwd=root, capture_output=True,
                                    text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(f"pass={expected} fail=0", result.stdout)

    def test_legacy_fire_guard_19_stubbed(self):
        self.shell_fixture("test_fire_guard.sh", 19)

    def test_legacy_rise_5_synthetic(self):
        self.shell_fixture("test_temp_rise.sh", 5)


if __name__ == "__main__":
    unittest.main()

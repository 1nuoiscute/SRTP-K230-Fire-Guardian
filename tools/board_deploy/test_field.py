"""Linux only. Exercise the actual field bundle inside a disposable root."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

BUNDLE = Path(__file__).resolve().parents[2]/"artifacts/m9_k230_field_bundle"


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("busybox"), "BusyBox")
class Field(unittest.TestCase):
    def test_lifecycle(self):
        with tempfile.TemporaryDirectory(prefix="m9-test-", dir="/tmp") as folder:
            root = Path(folder)
            bundle = root/"bundle"
            shutil.copytree(BUNDLE, bundle)
            apps = subprocess.check_output(["busybox", "--list"], text=True).splitlines()
            for app in apps:
                if "/" not in app:
                    (root/app).symlink_to(shutil.which("busybox"))
            share = root/"sharefs/srtp_clean"
            demo = share/"demo_last640_20261124"
            key = share/"key_controls"
            ram = share/"ui_overlay/status_ram"
            for d in (demo, key, ram, root/"etc/init.d", root/"usr/bin", root/"tmp"):
                d.mkdir(parents=True, exist_ok=True)
            old = [demo/"last640.kmodel", demo/"single_owner_vision.elf", key/"fire_guard.sh",
                   root/"etc/srtp_fireguard.conf", key/"valve_ctl.sh"]
            for f in old:
                f.write_text("original "+f.name)

            def run(*args, fail=False):
                result = subprocess.run(["busybox", "sh", "k230_stage_and_rollback.sh", *args],
                                        cwd=bundle, env=dict(FIELD_TEST_ROOT=folder, PATH=folder+":"+os.defpath),
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=40)
                self.assertEqual(result.returncode == 0, not fail, result.stdout)
                print(result.stdout.strip().splitlines()[-1])
                return result.stdout

            roi = root/"tmp/roi.conf"
            roi.write_text("VIS_ENABLE=1\nVIS_ROI=0,0,1,1;bad\n")
            self.assertIn("ROI", run(fail=True))
            roi.write_text("VIS_ENABLE=1\nVIS_ROI=0,0,1,1\n")
            model = bundle/"v25.kmodel"
            data = model.read_bytes()
            model.write_bytes(b"X"+data[1:])
            self.assertIn("sha256", run(fail=True))
            self.assertFalse((root/"tmp/m9-field/latest").exists())
            model.write_bytes(data)
            run()
            self.assertEqual((demo/"last640.kmodel").read_bytes(), data)
            run("live", "CONFIRM", fail=True)
            backup, = (root/"tmp/m9-field").glob("*/last640.kmodel")
            original = backup.read_bytes()
            backup.write_text("corrupt")
            run("rollback", fail=True)
            self.assertEqual((demo/"last640.kmodel").read_bytes(), data)
            backup.write_bytes(original)
            done = threading.Event()

            def producer():
                i = 0
                while not done.is_set():
                    i += 1
                    for name, value in (("status.txt", f"v2 {i} 1 26 50 1 950 0 420 800"),
                                        ("vision.v2", f"SRTP_VIS2 1 {i} {i*167} 1280 720 0 0 baf99b06a9cf978a")):
                        (ram/"temp").write_text(value+"\n")
                        (ram/"temp").replace(ram/name)
                    done.wait(.167)
            thread = threading.Thread(target=producer)
            thread.start()
            try:
                output = run("check")
                self.assertIn("STUB PASS", output)
                print(output.splitlines()[-2])
            finally:
                done.set()
                thread.join()
            commands, = (root/"tmp/m9-field").glob("*/commands")
            self.assertEqual([s.split()[1] for s in commands.read_text().splitlines()], ["open", "close"])
            for action in [(), ("--dry-run", "v24")]:
                if action:
                    run(*action)
                    self.assertEqual((demo/"last640.kmodel").read_bytes(), (bundle/"v24.kmodel").read_bytes())
                self.assertIn("RESTORED", run("rollback"))
                for f in old:
                    self.assertEqual(f.read_text(), "original "+f.name)
                self.assertFalse((key/"stub_valve.sh").exists())
                self.assertFalse((demo/"last640.kmodel.sha256").exists())


if __name__ == "__main__":
    unittest.main()

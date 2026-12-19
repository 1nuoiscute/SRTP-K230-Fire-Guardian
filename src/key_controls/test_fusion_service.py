"""End-to-end file, adapter and alarm tests with no hardware or remote address."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

from fusion_guard import Guard
from fusion_io import read_record
from fusion_service import CloseOnly, Service, bound_profile, load_profile, restore_latch, serve
from mqtt_alerts import Alerts
from test_fusion_guard import HERE, LIMITS, PROFILE, START, vision, environment, bridge, warm
from test_mqtt_alerts import MockBroker, until


class TestService(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "state.json"

    def test_real_adapter_subprocess_is_only_a_local_close_stub(self):
        log = self.root / "calls"
        stub = ("from pathlib import Path; import sys; "
                "Path(sys.argv[1]).open('a').write(sys.argv[2]+'\\n')")
        actuator = CloseOnly([sys.executable, "-B", "-c", stub, log])
        service = Service(warm(), self.file, actuator=actuator)
        for i in range(46, 55):
            r = service.step(START+i*1000, vision(i), environment(i, gas=700 if i == 46 else 420),
                             bridge(i), reset=i == 54)
            if i == 46:
                self.assertEqual(r["actuator"], "requested")
                self.assertEqual(actuator.child.wait(timeout=5), 0)
        self.assertEqual(log.read_text(), "close\n")
        self.assertEqual(r["position"], "unknown")
        self.assertEqual(r["request"], "HOLD")
        self.assertEqual(restore_latch(self.file), ())

    def test_failed_close_retries_but_never_requests_open(self):
        a = CloseOnly(["absent-adapter"])
        s = Service(Guard(PROFILE, LIMITS), self.file, actuator=a)
        with patch("fusion_service.subprocess.Popen", side_effect=OSError("absent")) as popen:
            for t in (0, 100, 999, 1000):
                r = s.step(START+t, vision(0), environment(0, gas=750), bridge(0))
            self.assertEqual(popen.call_count, 2)
            self.assertEqual(popen.call_args.args[0], ["absent-adapter", "close"])
            self.assertEqual(r["actuator"], "failed")
            self.assertEqual(r["level"], 3)

    def test_persistent_frozen_trip_restores(self):
        s = Service(warm(), self.file)
        for i in range(46, 53):
            s.step(START+i*1000, vision(i), environment(i), bridge(45))
        new = Guard(PROFILE, LIMITS, restored=restore_latch(self.file))
        self.assertIn("bridge_frozen", new.latched)
        self.assertEqual(new.step(START+54000, vision(54), environment(54), bridge(54)).level, 3)

    def test_corrupt_saved_record_inhibits(self):
        self.assertEqual(restore_latch(self.file), ())
        for bad in ("no", "{}", '{"schema":"srtp.guard.v1","level":3,"latched":[]}'):
            self.file.write_text(bad+"\n")
            self.assertEqual(restore_latch(self.file), ("state_corrupt",))

    def test_local_storage_failure_does_not_skip_control(self):
        s = Service(Guard(PROFILE, LIMITS), self.root / "absent" / "state")
        self.assertEqual(s.step(START, None, environment(0, gas=690), bridge(0))["level"], 3)
        self.assertEqual(s.storage_errors, 1)
        self.assertEqual(s.step(START+1000, None, environment(1), bridge(1))["request"], "CLOSE")

    def test_full_model_sha_required_even_if_prefix_matches(self):
        path = self.root / "fixture"
        path.write_bytes(b"synthetic content only")
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        profile = replace(PROFILE, model_sha256=h)
        self.assertEqual(bound_profile(profile, path), profile)
        mismatch = replace(profile, model_sha256=h[:16]+"0"*48)
        self.assertFalse(bound_profile(mismatch, path).calibrated)
        self.assertFalse(bound_profile(profile, None).calibrated)

    def test_missing_camera_profile_retains_both_hard_paths(self):
        invalid = self.root / "invalid.json"
        invalid.write_text("malformed")
        for path in (None, invalid, self.root / "missing.json"):
            profile = load_profile(path, LIMITS)
            self.assertFalse(profile.calibrated)
            g = Guard(profile, LIMITS)
            record = g.step(START, None, environment(0, temp=62, gas=700), bridge(0))
            self.assertEqual(set(record.latched), {"mq2_hard", "temp_hard"})

    def test_file_loop_rejects_startup_visual_then_accepts_advance(self):
        args = SimpleNamespace(vision=self.root/"vision", sensors=self.root/"sensors",
                               bridge=self.root/"bridge")
        args.vision.write_text(vision(0)+"\n")
        args.sensors.write_text(environment(0)+"\n")
        args.bridge.write_text(bridge(0)+"\n")
        svc = Service(Guard(PROFILE, LIMITS), self.file)
        results = []
        with patch("fusion_service.signal") as sig, patch("fusion_service.time") as clock:
            def advance(_):
                results.append(json.loads(read_record(self.file)))
                if len(results) == 1:
                    args.vision.write_text(vision(1)+"\n")
                    args.sensors.write_text(environment(1, gas=660)+"\n")
                    args.bridge.write_text(bridge(1)+"\n")
                else:
                    sig.signal.call_args_list[0].args[1]()
            clock.sleep.side_effect = advance
            clock.clock_gettime_ns.side_effect = [START * 1000000, (START+1000)*1000000]
            serve(svc, args)
        self.assertIn("vision", results[0]["faults"])
        self.assertNotIn("vision", results[1]["faults"])
        self.assertEqual(results[1]["request"], "CLOSE")

    def test_close_hook_does_not_wait_for_hanging_child(self):
        s = Service(Guard(PROFILE, LIMITS), self.file, actuator=CloseOnly(["stub"]))
        with patch("fusion_service.subprocess.Popen") as spawn:
            spawn.return_value.poll.return_value = None
            s.step(START, None, environment(0, gas=660), bridge(0))
            d = s.step(START+2100, None, environment(2, temp=68), bridge(2))
            spawn.return_value.kill.assert_called_once()
            self.assertEqual(d["actuator"], "timeout")
            self.assertIn("temp_hard", d["latched"])

    def test_duplicate_state_not_spammed_but_extra_trip_sent(self):
        alerts = Mock()
        alerts.stats.return_value = {}
        s = Service(Guard(PROFILE, LIMITS), self.file, alerts=alerts)
        for i in range(8):
            s.step(START+i*1000, vision(i), environment(i, 62 if i >= 5 else 25, 850), bridge(i))
        self.assertEqual(alerts.offer.call_count, 2)
        self.assertIn("temp_hard", alerts.offer.call_args.args[0].latched)

    def test_local_close_precedes_stalled_broker(self):
        broker = MockBroker()
        self.addCleanup(broker.close)
        broker.permit_ack.clear()
        a = Alerts("127.0.0.1", broker.port, "test", self.root / "queue", timeout=1.5).start()
        self.addCleanup(a.close)
        s = Service(warm(), self.file, alerts=a)
        s.step(START+46000, vision(46), environment(46), bridge(46))
        self.assertTrue(broker.published.wait(2))
        try:
            s.step(START+47000, vision(47), environment(47, gas=760), bridge(47))
            data = json.loads(read_record(self.file))
            self.assertEqual((data["request"], data["actuator"]), ("CLOSE", "simulated_close"))
            self.assertFalse(broker.permit_ack.is_set())
            self.assertEqual(a.acks, 0)
        finally:
            broker.permit_ack.set()
        until(lambda: a.critical_acks == 1)
        self.assertEqual(broker.events[-1]["latched"], ["mq2_hard"])

    def test_offline_cli_has_no_optional_dependencies_or_live_outputs(self):
        profile = self.root / "profile.json"
        profile.write_text(json.dumps(asdict(PROFILE)))
        rows = self.root / "fixture.jsonl"
        with rows.open("w") as stream:
            for i in range(36):
                event = dict(ms=START+i*1000, visual=vision(i),
                             sensors=environment(i, gas=800 if i == 35 else 420), status=bridge(i))
                stream.write(json.dumps(event)+"\n")
        cmd = [sys.executable, "-B", "-S", str(HERE / "fusion_service.py"), "--profile", str(profile),
               "--conf", str(HERE / "srtp_fireguard.conf"), "--replay", str(rows),
               "--state", str(self.file)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
        decisions = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([decisions[i]["level"] for i in (0, 30, 35)], [1, 0, 3])
        for option in (["--broker", "127.0.0.1"], ["--close-hook", "dummy"]):
            r = subprocess.run(cmd + option, capture_output=True, text=True, timeout=10)
            self.assertEqual(r.returncode, 2)
            self.assertIn("offline replay has no live outputs", r.stderr)


if __name__ == "__main__":
    unittest.main()

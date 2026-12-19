"""Loopback only. A deliberately small independent MQTT 3.1.1 broker for fault injection."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import socket
import struct
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch

from fusion_guard import Decision
from mqtt_alerts import Alerts, length_bytes


def until(predicate, timeout=5):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= end:
            raise AssertionError(f"timeout waiting for {predicate}")
        time.sleep(.005)


def decision(i, level=3):
    return Decision(i, level, "WATCH", ("fixture",), (), ("mq2_hard",) if level == 3 else (),
                    False, level == 3, {})


def read_exact(sock, n):
    result = bytearray()
    while len(result) < n:
        piece = sock.recv(n - len(result))
        if not piece:
            raise EOFError
        result += piece
    return bytes(result)


def receive(sock):
    header = read_exact(sock, 1)[0]
    size = 0
    for i in range(4):
        digit = read_exact(sock, 1)[0]
        size += (digit & 127) << (7*i)
        if digit < 128:
            return header, read_exact(sock, size)
    raise AssertionError("malformed remaining length")


class MockBroker:
    def __init__(self):
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.listener.listen(8)
        self.listener.settimeout(.1)
        self.stop = Event()
        self.connected, self.published = Event(), Event()
        self.permit_connect, self.permit_ack = Event(), Event()
        self.permit_connect.set()
        self.permit_ack.set()
        self.refuse = self.fail_once = None
        self.events, self.errors = [], []
        self.sessions = 0
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.permit_connect.set()
        self.permit_ack.set()
        self.listener.close()
        self.thread.join(2)
        if self.thread.is_alive() or self.errors:
            raise AssertionError(f"broker failure {self.errors}")

    def run(self):
        while not self.stop.is_set():
            try:
                client, _ = self.listener.accept()
                with client:
                    client.settimeout(.5)
                    self.session(client)
            except (OSError, EOFError):
                pass
            except Exception as exc:
                self.errors.append(str(exc))

    def session(self, sock):
        header, body = receive(sock)
        if header != 0x10 or body[:10] != b"\0\x04MQTT\x04\x02\0\0":
            raise AssertionError("invalid CONNECT")
        if struct.unpack("!H", body[10:12])[0] != len(body[12:]) or not body[12:]:
            raise AssertionError("invalid client id")
        self.sessions += 1
        self.connected.set()
        self.permit_connect.wait(4)
        if self.refuse == "close":
            return
        if self.refuse == "reject":
            sock.sendall(b"\x20\x02\x00\x05")
            return
        sock.sendall(b"\x20\x02\x00\x00")
        while not self.stop.is_set():
            header, body = receive(sock)
            end = 2 + int.from_bytes(body[:2], "big")
            if header != 0x32 or body[2:end] != b"srtp/v1/test/alarm":
                raise AssertionError("expected QoS1 PUBLISH on test topic")
            packet = body[end:end+2]
            if packet == b"\0\0":
                raise AssertionError("zero packet id")
            self.events.append(json.loads(body[end+2:]))
            self.published.set()
            self.permit_ack.wait(4)
            fail, self.fail_once = self.fail_once, None
            if fail == "disconnect":
                return
            if fail == "wrong_id":
                sock.sendall(b"\x40\x02\x00\x00")
                return
            sock.sendall(b"\x40\x02")
            sock.sendall(packet)


class TestAlerts(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.b = MockBroker()
        self.addCleanup(self.b.close)

    def start(self, **options):
        settings = dict(timeout=.15, retry_s=.015, max_retry_s=.05, rate_s=0, capacity=8)
        settings.update(options)
        a = Alerts("127.0.0.1", self.b.port, "test", self.root, **settings).start()
        self.addCleanup(self.shutdown, a)
        return a

    def shutdown(self, a):
        if not a.stop.is_set():
            self.assertTrue(a.close())

    def test_remaining_length(self):
        for number, encoded in [(0, b"\0"), (127, b"\x7f"), (128, b"\x80\x01"),
                                (16384, b"\x80\x80\x01"), (268435455, b"\xff\xff\xff\x7f")]:
            self.assertEqual(length_bytes(number), encoded)
        with self.assertRaises(ValueError):
            length_bytes(268435456)

    def test_parameters_cannot_escape_device_topic(self):
        for device in ("#", "+", "a/b", ""):
            with self.assertRaises(ValueError):
                Alerts("127.0.0.1", self.b.port, device, self.root)

    def test_qos1_json_schema(self):
        a = self.start()
        for i in range(4):
            a.offer(decision(i, i))
        until(lambda: a.acks == 4)
        self.assertEqual({e["state"] for e in self.b.events},
                         {"NORMAL", "WATCH", "WARNING", "HIGH_SHUTOFF"})
        self.assertEqual(len({e["event_id"] for e in self.b.events}), 4)
        high, = [e for e in self.b.events if e["level"] == 3]
        self.assertEqual(high["request"], "CLOSE")
        self.assertEqual(high["ts_ms"], 3)
        self.assertEqual(high["schema"], "srtp.alert.v1")
        self.assertTrue(high["simulated"])

    def test_rejected_connack_cannot_ack_event(self):
        self.b.refuse = "reject"
        a = self.start()
        a.offer(decision(7))
        until(lambda: a.retries >= 2)
        self.assertEqual(a.critical_acks, 0)
        self.assertEqual(len(list(self.root.glob("s3-*.json"))), 1)
        self.b.refuse = None
        until(lambda: a.critical_acks == 1)

    def test_lost_puback_keeps_id(self):
        self.b.fail_once = "disconnect"
        a = self.start()
        a.offer(decision(1))
        until(lambda: a.critical_acks == 1)
        self.assertGreaterEqual(self.b.sessions, 2)
        self.assertEqual(len(self.b.events), 2)
        self.assertEqual(self.b.events[0], self.b.events[1])
        self.assertFalse(list(self.root.glob("s3-*.json")))

    def test_wrong_puback_is_retried(self):
        self.b.fail_once = "wrong_id"
        a = self.start()
        a.offer(decision(2))
        until(lambda: a.critical_acks == 1)
        self.assertEqual(a.retries, 1)
        self.assertEqual(len(self.b.events), 2)
        self.assertEqual(self.b.events[0]["event_id"], self.b.events[1]["event_id"])

    def test_timeout_while_waiting_for_puback(self):
        self.b.permit_ack.clear()
        a = self.start()
        a.offer(decision(9))
        self.assertTrue(self.b.published.wait(2))
        until(lambda: a.retries >= 1)
        self.assertTrue(list(self.root.glob("s3-*.json")))
        self.b.permit_ack.set()
        until(lambda: a.critical_acks == 1)
        self.assertEqual(len({x["event_id"] for x in self.b.events}), 1)

    def test_restart_after_outage(self):
        self.b.refuse = "close"
        a = self.start()
        for i in range(6):
            a.offer(decision(i))
        until(lambda: a.processed == 6 and a.retries)
        self.assertTrue(a.close())
        self.assertEqual(len(list(self.root.glob("s3-*.json"))), 6)
        self.b.refuse = None
        restarted = self.start()
        until(lambda: restarted.critical_acks == 6)
        self.assertEqual([e["ts_ms"] for e in self.b.events], list(range(6)))
        self.assertFalse(list(self.root.glob("s3-*.json")))

    def test_no_network_lock_on_producer(self):
        self.b.permit_connect.clear()
        a = self.start(timeout=1.5)
        a.offer(decision(0))
        self.assertTrue(self.b.connected.wait(2))
        # The producer must complete while the broker is still blocked on our barrier.
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(lambda: [a.offer(decision(i, i % 3)) for i in range(1000)])
            future.result(timeout=.8)
        self.assertFalse(self.b.permit_connect.is_set())
        self.b.permit_connect.set()
        until(lambda: a.critical_acks == 1)

    def test_no_storage_lock_on_producer(self):
        started, release = Event(), Event()

        def blocked_write(*_):
            started.set()
            release.wait(3)

        a = self.start()
        with patch("mqtt_alerts.publish", side_effect=blocked_write):
            a.offer(decision(0))
            self.assertTrue(started.wait(2))
            try:
                with ThreadPoolExecutor(1) as pool:
                    pool.submit(a.offer, decision(1)).result(timeout=.8)
            finally:
                release.set()
            until(lambda: a.critical_acks == 2)

    def test_concurrent_burst_and_ring_wrap(self):
        self.b.refuse = "close"
        a = self.start(capacity=8)
        with ThreadPoolExecutor(4) as pool:
            def storm(offset):
                for i in range(offset, offset+200):
                    a.offer(decision(i, i % 4))
            list(pool.map(storm, (0, 200, 400, 600)))
        until(lambda: a.processed == 800, timeout=15)
        self.assertEqual(a.stats()["pending_normal"], 8)
        self.assertEqual(a.evicted, 592)
        self.assertEqual(len(a.critical), 200)
        self.assertEqual(len(list(self.root.glob("s3-*.json"))), 200)
        self.b.refuse = None
        until(lambda: a.critical_acks == 200, timeout=25)
        delivered = [e for e in self.b.events if e["level"] == 3]
        self.assertEqual({e["ts_ms"] for e in delivered}, set(range(3, 800, 4)))
        self.assertEqual(len({e["event_id"] for e in delivered}), 200)
        self.assertFalse(list(self.root.glob("s3-*.json")))

    def test_trailing_transition_rate_limit_s3_bypasses(self):
        a = self.start(rate_s=.4)
        for i in range(100):
            a.offer(decision(i, i % 3))
        a.offer(decision(100))
        until(lambda: a.acks == 3)
        self.assertEqual(a.coalesced, 98)
        self.assertEqual({r["ts_ms"] for r in self.b.events}, {0, 99, 100})
        self.assertLess([r["ts_ms"] for r in self.b.events].index(100), 2)

    def test_io_failure_keeps_live_delivery(self):
        a = self.start()
        with patch("mqtt_alerts.publish", side_effect=OSError("full")):
            a.offer(replace(decision(0), reasons=("full",)))
            until(lambda: a.critical_acks == 1)
        self.assertEqual(a.storage_errors, 1)
        self.assertEqual(self.b.events[0]["reasons"], ["full"])

    def test_invalid_saved_event_not_forwarded_or_deleted(self):
        bad = self.root / "s3-garbage.json"
        bad.write_text("{}\n", encoding="ascii")
        a = self.start()
        a.offer(decision(2))
        until(lambda: a.critical_acks == 1)
        self.assertEqual(a.storage_errors, 1)
        self.assertEqual(len(self.b.events), 1)
        self.assertTrue(bad.is_file())


if __name__ == "__main__":
    unittest.main()

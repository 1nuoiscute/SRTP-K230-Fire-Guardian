"""Opt-in MQTT 3.1.1, QoS 1 for an isolated lab broker (plain TCP).

The guard only calls SimpleQueue.put. Storage and network have separate workers.
All application IDs survive retries. Each reconnect starts a clean MQTT session.
"""
from collections import deque
import ipaddress
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import re
import secrets
import socket
import struct
from threading import Condition, Event, Thread
import time

from fusion_guard import STATES
from fusion_io import publish, read_record


def length_bytes(size):
    if not 0 <= size <= 268435455:
        raise ValueError("invalid MQTT remaining length")
    result = bytearray()
    while True:
        size, digit = divmod(size, 128)
        result.append(digit | (128 if size else 0))
        if not size:
            return bytes(result)


def field(value):
    return struct.pack("!H", len(value)) + value


def send_packet(sock, header, body):
    sock.sendall(bytes([header]) + length_bytes(len(body)) + body)


def expect(sock, expected):
    data = bytearray()
    while len(data) < len(expected):
        piece = sock.recv(len(expected) - len(data))
        if not piece:
            raise ConnectionError("broker disconnected")
        data.extend(piece)
    if data != expected:
        raise ConnectionError("unexpected MQTT acknowledgement")


class Broker:
    def __init__(self, address, port, timeout, device):
        self.address = (str(ipaddress.IPv4Address(address)), port)
        if not 1 <= port <= 65535 or not .01 <= timeout <= 30:
            raise ValueError("invalid port or timeout")
        self.timeout = timeout
        self.client = ("fg" + secrets.token_hex(8)).encode("ascii")
        self.topic = field(f"srtp/v1/{device}/alarm".encode("ascii"))
        self.sock = None
        self.packet_id = 0

    def send(self, event):
        if self.sock is None:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(self.timeout)
            self.sock.connect(self.address)
            send_packet(self.sock, 0x10, field(b"MQTT") + b"\x04\x02\x00\x00" + field(self.client))
            expect(self.sock, b"\x20\x02\x00\x00")
        self.packet_id = self.packet_id % 65535 + 1
        packet = struct.pack("!H", self.packet_id)
        payload = json.dumps(event, separators=(",", ":"), allow_nan=False).encode("utf8")
        send_packet(self.sock, 0x32, self.topic + packet + payload)
        expect(self.sock, b"\x40\x02" + packet)

    def disconnect(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None


class Alerts:
    """One instance per device and private spool. Stop only after producers finish."""
    def __init__(self, address, port, device, spool, *, capacity=64, rate_s=2,
                 timeout=1., retry_s=.5, max_retry_s=30):
        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", device)
                or not 1 <= capacity <= 65536 or not 0 <= rate_s <= 3600
                or not .001 <= retry_s <= max_retry_s <= 3600):
            raise ValueError("invalid alert configuration")
        self.broker = Broker(address, port, timeout, device)
        self.spool = Path(spool)
        self.device, self.session = device, secrets.token_hex(8)
        self.rate, self.retry, self.max_retry = rate_s, retry_s, max_retry_s
        self.incoming = SimpleQueue()
        self.normal = deque(maxlen=capacity)
        self.critical = deque()
        self.changed = Condition()
        self.stop = Event()
        self.processed = self.coalesced = self.evicted = 0
        self.acks = self.critical_acks = self.retries = self.storage_errors = 0
        self.writer = Thread(target=self._write, daemon=True, name="alert-storage")
        self.sender = Thread(target=self._send, daemon=True, name="alert-network")

    def start(self):
        self.writer.start()
        self.sender.start()
        return self

    def offer(self, decision):
        """Accept one immutable transition. No disk, sockets or waits."""
        self.incoming.put(decision)

    def close(self, timeout=3):
        """Stage pending ingress. Unacknowledged S3 files survive process restart."""
        self.incoming.put(None)
        self.writer.join(timeout)
        self.stop.set()
        with self.changed:
            self.changed.notify_all()
        self.sender.join(timeout)
        return not self.sender.is_alive() and not self.writer.is_alive()

    def stats(self):
        return dict(processed=self.processed, coalesced=self.coalesced, evicted=self.evicted,
                    pending_normal=len(self.normal), pending_s3=len(self.critical),
                    pubacks=self.acks, s3_pubacks=self.critical_acks, retries=self.retries,
                    storage_errors=self.storage_errors)

    def _recover(self):
        try:
            self.spool.mkdir(parents=True, exist_ok=True)
            for path in sorted(self.spool.glob("s3-*.json")):
                try:
                    event = json.loads(read_record(path, 8192) or "")
                    if (not isinstance(event, dict) or event.get("schema") != "srtp.alert.v1"
                            or event.get("device") != self.device or event.get("level") != 3
                            or path.name != f"s3-{event.get('event_id')}.json"):
                        raise ValueError("invalid stored alert")
                    json.dumps(event, allow_nan=False)
                except (ValueError, RecursionError):
                    self.storage_errors += 1
                    continue
                self._enqueue(event, path)
        except OSError:
            self.storage_errors += 1

    def _enqueue(self, event, path=None):
        with self.changed:
            if event["level"] == 3:
                self.critical.append((event, path))
            else:
                if len(self.normal) == self.normal.maxlen:
                    self.evicted += 1
                self.normal.append((event, None))
            self.changed.notify()

    def _event(self, d):
        seq = self.processed + 1
        return dict(schema="srtp.alert.v1", device=self.device, session=self.session, seq=seq,
                    event_id=f"{self.session}-{seq:016d}", ts_ms=d.ms, level=d.level,
                    state=STATES[d.level], advisory=d.advisory, reasons=d.reasons,
                    faults=d.faults, latched=d.latched, simulated=True,
                    request="CLOSE" if d.close else "HOLD")

    def _write(self):
        self._recover()
        due, pending = 0., None
        while True:
            now = time.monotonic()
            if pending is not None and now >= due:
                self._enqueue(pending)
                pending, due = None, now + self.rate
            try:
                decision = self.incoming.get(timeout=max(0, due-now) if pending else None)
            except Empty:
                continue
            if decision is None:
                if pending is not None:
                    self._enqueue(pending)
                return
            event = self._event(decision)
            if decision.level == 3:
                # S3 never competes for a ring slot. Loss of storage degrades
                # restart protection, but RAM delivery continues in this process.
                path = self.spool / f"s3-{event['event_id']}.json"
                try:
                    publish(path, event)
                except OSError:
                    self.storage_errors += 1
                    path = None
                self._enqueue(event, path)
            elif time.monotonic() >= due and pending is None:
                self._enqueue(event)
                due = time.monotonic() + self.rate
            else:
                if pending is not None:
                    self.coalesced += 1
                pending = event
            self.processed += 1

    def _send(self):
        delay = self.retry
        try:
            while not self.stop.is_set():
                with self.changed:
                    self.changed.wait_for(lambda: self.stop.is_set() or self.critical or self.normal)
                    if self.stop.is_set():
                        break
                    queue = self.critical if self.critical else self.normal
                    item = queue[0]
                event, path = item
                try:
                    self.broker.send(event)
                except OSError:
                    self.retries += 1
                    self.broker.disconnect()
                    self.stop.wait(delay)
                    delay = min(delay * 2, self.max_retry)
                    continue
                delay = self.retry
                if path is not None:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        self.storage_errors += 1  # Replayed after restart; dedupe by event_id.
                with self.changed:
                    if queue and queue[0] is item:
                        queue.popleft()
                self.acks += 1
                if event["level"] == 3:
                    self.critical_acks += 1
        finally:
            self.broker.disconnect()

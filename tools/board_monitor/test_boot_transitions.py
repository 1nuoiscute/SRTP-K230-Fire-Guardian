"""Regression tests for reboot and late-result handling without ADB or a UART."""

from queue import Queue
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from board_control import RELEASE, PendingCommand
from board_data import Freshness, demo_snapshot
from monitor import Monitor
from session import Timeline


BOOT_A = "11111111-1111-1111-1111-111111111111"
BOOT_B = "22222222-2222-2222-2222-222222222222"


def snapshot(boot):
    return {**demo_snapshot(), "board": f"{boot}\n100.00 80.00\n{RELEASE}"}


class BootTransitions(unittest.TestCase):
    def new_monitor(self):
        monitor = Monitor.__new__(Monitor)
        monitor.live = Timeline("test")
        monitor.args = SimpleNamespace(demo=False, replay=True)
        monitor.freshness = Freshness()
        monitor.adb_identity = None
        monitor.adb_issue = None
        monitor.board_log_tails = {}
        monitor.pending = None
        monitor.sending = None
        monitor.view = None
        return monitor

    def queue_page_reply(self, monitor, sequence):
        for line in (f"DEMO_PARENT_EVENT seq={sequence} action=2",
                     "SINGLE_KEY2 data same_camera=1"):
            monitor.accept("rt_line", line)

    def test_reboot_invalidates_old_display_state(self):
        timeline = Timeline("test")
        for boot in (BOOT_A, "", BOOT_B):
            if boot == BOOT_A:
                timeline.append("rt_line", {"text": "SINGLE_READY capture"})
            timeline.append("sample", {"raw": snapshot(boot)})
        self.assertEqual(timeline.device_state("page", 1), "camera")
        self.assertEqual(timeline.device_state("panel", 2), "shown")
        self.assertEqual(timeline.boot_boundary(2), -1)
        self.assertEqual(timeline.boot_boundary(3), 3)
        self.assertIsNone(timeline.device_state("vision", 3))
        self.assertIsNone(timeline.device_state("page", 3))
        self.assertIsNone(timeline.device_state("panel", 3))
        timeline.append("rt_line", {"text": "SINGLE_PROGRESS frames=10 elapsed=1 mode=data"})
        self.assertEqual(timeline.device_state("page", 4), "data")
        self.assertEqual(timeline.device_state("page", 1), "camera")

    def test_result_waits_for_snapshot_from_same_boot(self):
        monitor = self.new_monitor()
        monitor.accept("sample", snapshot(BOOT_A))
        command = PendingCommand("2", len(monitor.live.events), 100, BOOT_A, sequence=1)
        monitor.pending = command
        self.queue_page_reply(monitor, 1)
        self.assertTrue(monitor.check_control(5))
        self.assertIs(monitor.pending, command)
        self.assertIsNone(command.confirmed_result(999, snapshot(BOOT_B)))
        monitor.accept("sample", snapshot(BOOT_A))
        self.assertTrue(monitor.check_control(7))
        self.assertIsNone(monitor.pending)
        self.assertIn("板端已切换至数据页", monitor.live.events[-1]["data"]["text"])

    def test_reboot_cancels_waiting_result_even_if_sequence_is_reused(self):
        monitor = self.new_monitor()
        monitor.accept("sample", snapshot(BOOT_A))
        monitor.pending = PendingCommand("2", len(monitor.live.events), 100, BOOT_A, sequence=1)
        self.queue_page_reply(monitor, 1)
        monitor.check_control(5)
        monitor.accept("sample", snapshot(BOOT_B))
        self.assertIsNone(monitor.pending)
        receipts = [monitor.live.events[i]["data"]["text"] for i in monitor.live.indices["control"]]
        self.assertIn("旧命令结果未确认", receipts[-1])
        self.assertFalse(any("板端已切换至数据页" in text for text in receipts))

    def test_late_transport_result_does_not_change_new_pending_command(self):
        monitor = self.new_monitor()
        old = PendingCommand("2", 0, float("inf"), BOOT_A)
        new = PendingCommand("2", 0, float("inf"), BOOT_B)
        monitor.pending = monitor.sending = new
        monitor.inbox = Queue()
        monitor.inbox.put(("control_result", (old, 5, None)))
        monitor.inbox.put(("control_result", (old, None, "旧调用异常")))
        monitor.reader = None
        monitor.last_panel = {"mock": True}
        monitor.root = Mock()
        monitor.render = Mock()
        monitor.tick()
        self.assertIs(monitor.pending, new)
        self.assertIs(monitor.sending, new)
        self.assertIsNone(new.sequence)
        self.assertEqual(monitor.live.indices["control"], [])

    def test_interrupted_command_holds_transport_slot_until_worker_returns(self):
        monitor = self.new_monitor()
        monitor.reader = Mock()
        monitor.reader.process.poll.return_value = None
        monitor.accept("sample", snapshot(BOOT_A))
        command = PendingCommand("2", len(monitor.live.events), 100, BOOT_A)
        monitor.pending = monitor.sending = command
        monitor.accept("rt_state", "COM6 已关闭")
        monitor.accept("rt_state", "COM6 正在接收")
        self.assertIsNone(monitor.pending)
        self.assertFalse(monitor.controls_available(snapshot(BOOT_A)))
        monitor.inbox = Queue()
        monitor.inbox.put(("control_result", (command, 1, None)))
        monitor.last_panel = {"mock": True}
        monitor.root = Mock()
        monitor.render = Mock()
        monitor.tick()
        self.assertTrue(monitor.controls_available(snapshot(BOOT_A)))
        self.assertIsNone(monitor.pending)

    def test_uart_disconnect_does_not_claim_success(self):
        monitor = self.new_monitor()
        monitor.pending = PendingCommand("k", 0, 100, BOOT_A)
        monitor.accept("rt_state", "COM6 已关闭")
        self.assertIsNone(monitor.pending)
        receipt = monitor.live.events[monitor.live.indices["control"][-1]]
        self.assertIn("命令结果未确认", receipt["data"]["text"])


if __name__ == "__main__":
    unittest.main()

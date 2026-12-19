"""Exercise the real playback loop with keyboard and mouse events, no desktop required."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import offline_roi_player as player
from fusion import Frame, VisualPolicy
from fusion_io import parse_vision


INNER = (45., 40., 60., 50., .8)
OUTER = (2., 3., 18., 21., .8)
ROI = (.3, .3, .7, .7)


def frame(i, *boxes):
    return Frame(i+1, i*1000, 100, 100, len(boxes), boxes)


def replay(mode="normal", onset=0, **params):
    profile = player.offline_profile((100, 100), ROI, .35)
    return player.Replay(profile, "a"*64, VisualPolicy(**params), mode, onset)


class Player(unittest.TestCase):
    def test_portrait_drag(self):
        x, y, w, h = view = player.fit((720, 1280))
        self.assertGreater(x, player.STAGE[0])
        self.assertEqual(player.selection((x+w, y+h), (x-1, y-1), view), (0., 0., 1., 1.))
        self.assertIsNone(player.selection((x-1, y), (x+w, y+h), view))

    def test_tiny_drag_ignored(self):
        self.assertIsNone(player.selection((5, 5), (8, 55), (0, 0, 100, 100)))

    def test_mouse_release_changes_same_paused_frame(self):
        r = replay()
        f = frame(0, INNER)
        self.assertEqual(player.label(r.feed(f)), "STOVE_ON")
        drag = player.Drag((0, 0, 100, 100))
        for e, x, y in ((cv2.EVENT_LBUTTONDOWN, 0, 0), (cv2.EVENT_MOUSEMOVE, 22, 22),
                        (cv2.EVENT_LBUTTONUP, 24, 24)):
            drag(e, x, y, 0, None)
        player.controls(r, f, 255, drag, ROI)
        self.assertEqual(r.guard.profile.roi, (0., 0., .24, .24))
        self.assertEqual(player.label(r.decision), "WATCH")
        player.controls(r, f, ord("r"), drag, ROI)
        self.assertEqual(player.label(r.decision), "STOVE_ON")

    def test_threshold_key_bounds(self):
        r = replay()
        f = frame(0, INNER)
        r.feed(f)
        drag = player.Drag((0, 0, 100, 100))
        for _ in range(20):
            player.controls(r, f, ord("+"), drag, ROI)
        self.assertEqual(r.guard.profile.min_score, 1)
        self.assertNotEqual(player.label(r.decision), "STOVE_ON")
        for _ in range(20):
            player.controls(r, f, ord("-"), drag, ROI)
        self.assertEqual(r.guard.profile.min_score, .25)

    def test_vis2_round_trip_and_truncation(self):
        value = player.vis2(frame(0, *([INNER]*15)), "c"*16)
        msg = parse_vision(value)
        self.assertEqual(msg.frame.total, 15)
        self.assertEqual(msg.frame.boxes, (INNER,)*12)

    def test_safe_and_stove(self):
        r = replay()
        self.assertEqual(player.label(r.feed(frame(0))), "SAFE")
        self.assertEqual(player.label(r.feed(frame(1, INNER))), "STOVE_ON")
        self.assertEqual([x["ms"] for x in r.events], [0, 1000])

    def test_warning_spread(self):
        r = replay(n=3, m=5)
        for i in range(5):
            r.feed(frame(i, OUTER))
        self.assertEqual(player.label(r.decision), "WARNING")

    def test_high_gas_survives_roi_edit(self):
        r = replay("gas")
        f = frame(0)
        self.assertEqual(player.label(r.feed(f)), "HIGH")
        r.configure(ROI, .25)
        self.assertEqual(player.label(r.recheck(f)), "HIGH")

    def test_no_presence_and_rise(self):
        for mode in ("rise", "unattended"):
            r = replay(mode, stove_long_ms=2000)
            for i in range(6):
                r.feed(frame(i, INNER))
            self.assertIn("DRY_BOIL_RISK", r.decision.reasons)

    def test_repeated_timestamp(self):
        r = replay()
        r.feed(frame(0))
        with self.assertRaises(ValueError):
            r.feed(frame(0))

    def test_mode_change_waits_for_next_sample(self):
        r = replay()
        f = frame(0)
        r.feed(f)
        player.controls(r, f, ord("3"), player.Drag((0, 0, 100, 100)), ROI)
        self.assertEqual(player.label(r.feed(Frame(2, 100, 100, 100, 0, ()))), "SAFE")
        self.assertEqual(player.label(r.feed(Frame(3, 1000, 100, 100, 0, ()))), "HIGH")

    def test_controls_pause_step_exit_and_artifacts(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            model = root/"mock.onnx"
            model.write_bytes(b"mock")
            video = root/"mock.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10., (100, 100))
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(np.full((100, 100, 3), 45, np.uint8))
            writer.release()
            photo, timeline = root/"sample.jpg", root/"timeline.json"
            args = ["--video", str(video), "--model", str(model), "--snapshot", str(photo),
                    "--timeline", str(timeline), "--paused"]
            with patch.object(player, "Detector") as detector, patch.object(cv2, "namedWindow"), \
                    patch.object(cv2, "setMouseCallback"), patch.object(cv2, "imshow") as show, \
                    patch.object(cv2, "getWindowProperty", return_value=1), patch.object(cv2, "destroyAllWindows"), \
                    patch.object(cv2, "waitKey", side_effect=map(ord, "+n q")), redirect_stdout(StringIO()):
                detector.return_value.infer.return_value = (INNER,)
                result = player.main(args)
                self.assertEqual(result["frames"], 3)
                self.assertEqual(result["threshold"], .3)
                self.assertEqual(show.call_count, 4)
                self.assertTrue(json.loads(timeline.read_text(encoding="utf-8"))["synthetic"])
                self.assertEqual(cv2.imdecode(np.frombuffer(photo.read_bytes(), np.uint8), 1).shape,
                                 (784, 1280, 3))
                with self.assertRaisesRegex(ValueError, "new file"):
                    player.main(args)

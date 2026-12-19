"""Synthetic geometry, generated source clips and controlled clock changes."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

import offline_video_fusion_bench as bench
import video_audit as audit
from fusion import BoxMotion, Frame, VisualPolicy
from video_audit import at_score, motion_stats, top_frames


A = (5., 5., 25., 25., .65)
B = (50., 50., 95., 95., .95)


def frame(i, *boxes):
    return Frame(i+1, i*200, 100, 100, len(boxes), boxes)


def stats(frames, **kw):
    return motion_stats(frames, VisualPolicy(**kw), (20, 20, 80, 80))


class ModelView(unittest.TestCase):
    def test_normalized_to_pixels(self):
        self.assertEqual(bench.crop_pixels((1920, 1080), [.28, .4, .78, .9]), (538, 432, 1498, 972))

    def test_crop_offsets_before_roi_and_area(self):
        detector = Mock()
        detector.infer.return_value = ((0, 0, 40, 20, .8),)
        frame_bgr = np.zeros((40, 80, 3), np.uint8)
        boxes = bench.detect_view(detector, frame_bgr, .25, [.25, .25, .75, .75])
        self.assertEqual(detector.infer.call_args.args[0].shape, (20, 40, 3))
        self.assertEqual(boxes, ((20, 10, 60, 30, .8),))
        f = Frame(1, 0, 80, 40, 1, boxes)
        self.assertEqual(stats([f])[0]["area"]["median"], .25)
        p = bench.offline_profile((80, 40), [.25, .25, .75, .75], .35)
        self.assertEqual(bench.evaluate([f], [], p, .25, 1, 1)[0]["inside"], 1)

    def test_bad_crop(self):
        for coords in [(0, 0, 0, 1), (.6, 0, .2, 1), (0, .5, 1, 1.1), (-1, 0, 1, 1),
                       (0, 0, .00001, 1), (0, 0, float("nan"), 1)]:
            with self.subTest(coords=coords), self.assertRaises(ValueError):
                bench.crop_pixels((80, 40), coords)

    def test_board_exact_twofold_both(self):
        im = np.random.default_rng(12).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        np.testing.assert_array_equal(bench.board_top(im)[0], bench.board_top(im, "release")[0])

    def test_release_pillow_box_rgb(self):
        im = np.random.default_rng(2).integers(0, 256, (420, 748, 3), dtype=np.uint8)
        got, shape = bench.board_top(im, "release")
        expected = np.array(Image.fromarray(im[:, :, ::-1]).resize(shape, Image.Resampling.BOX))
        np.testing.assert_array_equal(got[0, :, :shape[1]].transpose(1, 2, 0), expected)
        self.assertTrue((got[0, :, shape[1]:] == 114).all())

    def test_release_upscale(self):
        im = np.random.default_rng(3).integers(0, 256, (50, 120, 3), dtype=np.uint8)
        got, shape = bench.board_top(im, "release")
        expected = np.array(Image.fromarray(im[:, :, ::-1]).resize(shape, Image.Resampling.BILINEAR))
        np.testing.assert_array_equal(got[0, :, :shape[1]].transpose(1, 2, 0), expected)

    def test_threshold_filter(self):
        f, = at_score([frame(0, A, B)], .70)
        self.assertEqual((f.total, f.boxes), (1, (B,)))

    def test_empty_statistics_have_no_fake_zeros(self):
        d, rows = stats([frame(0)])
        self.assertEqual(d["area"]["n"], 0)
        self.assertIsNone(d["center_step"]["p95"])
        self.assertEqual(top_frames(rows), {"anomaly": [], "large": [], "multi": []})

    def test_distribution_all_boxes_vs_frames(self):
        d, _ = stats([frame(0, A, B), frame(1, B), frame(2)])
        self.assertEqual((d["detected"], d["multi"], d["large"]), (2, 1, 2))
        self.assertEqual(d["area"]["n"], 3)
        self.assertAlmostEqual(d["area"]["median"], .2025)
        self.assertAlmostEqual(d["area"]["maximum"], .2025)

    def test_iou_prevents_identity_swap(self):
        d, rows = stats([frame(0, A, B), frame(1, B, A)])
        self.assertEqual([b["track"] for b in rows[1]["boxes"]], [2, 1])
        self.assertEqual(d["center_step"]["maximum"], 0)
        self.assertEqual(d["size_step"]["maximum"], 0)

    def test_match_one_to_one(self):
        d, _ = stats([frame(0, A), frame(1, A, A)])
        self.assertEqual(d["center_step"]["n"], 1)

    def test_new_object_not_jitter(self):
        d, _ = stats([frame(0, A), frame(1, B)])
        self.assertEqual(d["center_step"]["n"], 0)

    def test_discontinuous_track(self):
        d, _ = stats([frame(0, A), frame(3, A), frame(4), frame(5, A)])
        self.assertEqual(d["center_step"]["n"], 0)

    def test_changed_dimensions(self):
        d, _ = stats([frame(0, A), Frame(2, 200, 101, 100, 1, (A,))])
        self.assertEqual(d["center_step"]["n"], 0)

    def test_anchor_limits_slow_drift(self):
        d, _ = stats([frame(i, (5+.25*i, 5, 25+.25*i, 25, .9)) for i in range(12)])
        self.assertEqual(d["static"], 0)
        self.assertAlmostEqual(d["center_step"]["median"], .0025)

    def test_top_time_spacing_and_counts(self):
        _, rows = stats([frame(i, A, B) for i in range(20)])
        self.assertEqual(top_frames(rows)["large"], [0, 3, 6, 9])
        self.assertEqual(len(top_frames(rows)["multi"]), 4)

    def test_pixel_stability_vs_flicker(self):
        frames = [frame(i, A) for i in range(7)]
        _, rows = stats(frames)
        r = audit.ablation(frames, VisualPolicy(), rows, [[bytes([i%2 * 200])] for i in range(7)])
        self.assertEqual((r["geometry"]["lost_frames"], r["pixels"]["lost_frames"]), (3, 0))

    def test_bad_grid_count(self):
        with self.assertRaises(ValueError):
            BoxMotion(VisualPolicy()).update(frame(0, A), [])

    def test_luma_grid_on_tiny_box(self):
        img = np.full((10, 10, 3), 55, np.uint8)
        grid, = audit.luma_grids(img, [(1.2, 1.2, 1.25, 1.25, .9)])
        self.assertEqual(grid, b"\x37"*144)


class AuditEndToEnd(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root/"test.avi"
        self.model = self.root/"test.onnx"
        self.model.write_bytes(b"fixture")
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 5., (100, 100))
        self.assertTrue(writer.isOpened())
        for _ in range(8):
            writer.write(np.full((100, 100, 3), 31, dtype=np.uint8))
        writer.release()
        self.case = dict(sha256=bench.digest(self.video), frames=8, roi=[.1, .1, .8, .8], kind="normal")
        self.cases = self.root/"cases.json"
        self.cases.write_text(json.dumps({self.video.name: self.case}))

    def run_case(self, sub, *args):
        out = self.root/sub
        argv = ["bench", "--cases", str(self.cases), "--out", str(out), "--audit-sheets",
                "--audit-pixels", "--thresholds", ".25", ".75", *map(str, args)]
        with patch.object(sys, "argv", argv), patch.object(bench, "Detector") as detector:
            detector.return_value.infer.return_value = (B, A)
            detector.return_value.layout = "vendor80"
            detector.return_value.input.type = "tensor(float)"
            bench.main()
        return json.loads((out/"summary.json").read_text(encoding="utf-8"))["videos"][0]

    def test_sheet_integrity_and_cache(self):
        first = self.run_case("live", "--model", self.model, "--video", self.video)
        directory = self.root/"live"
        audit = first["audit"]
        info = json.loads((directory/audit["sheet"]).read_text())
        self.assertEqual(info["jpg_sha256"], bench.digest(directory/info["jpg"]))
        self.assertEqual(audit["trace_sha256"], bench.digest(directory/audit["trace"]))
        self.assertEqual(info["groups"]["multi"], [0, 3, 6])
        self.assertEqual(audit["scan"]["0.25"]["luma_step"]["n"], 14)
        self.assertEqual(audit["ablation"]["pixels"]["lost_frames"], 4)
        self.assertEqual(audit["scan"]["0.75"]["multi"], 0)
        self.assertTrue(cv2.imdecode(np.frombuffer((directory/info["jpg"]).read_bytes(), np.uint8), 1).size)
        cached = self.run_case("cached", "--from-report", directory/"summary.json",
                               "--audit-videos", self.video)
        self.assertEqual(first["trace_sha256"], cached["trace_sha256"])
        self.assertEqual(first["audit"], cached["audit"])

    def test_cached_crop_cannot_be_changed(self):
        self.run_case("one", "--model", self.model, "--video", self.video)
        with self.assertRaisesRegex(ValueError, "stove-crop"):
            self.run_case("two", "--from-report", self.root/"one"/"summary.json",
                          "--stove-crop", 0, 0, .5, .5)

    def test_no_unbound_cached_images(self):
        self.run_case("one", "--model", self.model, "--video", self.video)
        self.video.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.run_case("two", "--from-report", self.root/"one"/"summary.json", "--audit-videos", self.video)

    def test_pinned_decode_count(self):
        with self.assertRaisesRegex(ValueError, "decoded 8 of 9"):
            bench.read_video(self.video, Mock(infer=lambda *_: ()), .25, case={**self.case, "frames": 9})

    def test_wrong_hash_before_inference(self):
        detector = Mock()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            bench.read_video(self.video, detector, .25, case={**self.case, "sha256": "0"*64})
        detector.infer.assert_not_called()

    def test_unknown_video_keeps_strict_nominal_count(self):
        cap = Mock()
        cap.get.side_effect = [10., 22.]
        cap.read.side_effect = [(True, np.zeros((10, 10, 3), np.uint8)), (False, None)]
        with patch.object(cv2, "VideoCapture", return_value=cap), self.assertRaisesRegex(ValueError, "1 of 22"):
            bench.read_video(self.video, Mock(infer=lambda *_: ()), .25)
        cap.release.assert_called_once()

    def test_pinned_pts_must_increase(self):
        cap = Mock()
        cap.get.side_effect = [30., 7., 33., 33.]
        cap.read.return_value = True, np.zeros((10, 10, 3), np.uint8)
        with patch.object(cv2, "VideoCapture", return_value=cap), self.assertRaisesRegex(ValueError, "PTS"):
            bench.read_video(self.video, Mock(infer=lambda *_: ()), .25, case=self.case)

    def test_zero_detections_sheet(self):
        info = dict(video=self.video.name, sha256=self.case["sha256"])
        result = audit.audit([frame(i) for i in range(8)], bench.offline_profile((100, 100), None, .35),
                             [.25], .25, .12, self.root/"empty", info, "b"*64, video=self.video, sheets=True)
        self.assertEqual(json.loads((self.root/result["sheet"]).read_text())["tiles"], [])
        self.assertTrue((self.root/"empty.jpg").exists())

"""All fixtures are arrays or tiny local files. No SDK, model download or camera."""
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import offline_video_fusion_bench as bench
from fusion import Frame


INNER = (430., 350., 640., 460., .9)
OUTER = (40., 100., 200., 300., .8)
PROFILE = bench.offline_profile((1280, 720), (.3, .35, .7, .85), .35)


def frames(boxes, step=250):
    return [Frame(i+1, i * step, 1280, 720, len(row), row) for i, row in enumerate(boxes)]


def output(channels=84, *records):
    result = np.zeros((1, channels, 8400), dtype=np.float32)
    for i, record in enumerate(records):
        result[0, :4, i] = record[:4]
        result[0, 7 if channels == 84 else 4, i] = record[4]
    return result


def decode(raw):
    return bench.decode(raw, (1280, 720), (640, 360))


class Geometry(unittest.TestCase):
    def test_full_vi1_byte_parity(self):
        bgr = np.random.default_rng(42).integers(256, size=(720, 1280, 3), dtype=np.uint8)
        tensor, geometry = bench.board_top(bgr)
        self.assertEqual(geometry, (640, 360))
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.uint8)
        self.assertTrue(tensor.flags.c_contiguous)
        rgbp = bgr[..., ::-1].transpose(2, 0, 1).copy()
        sums = rgbp.reshape(3, 360, 2, 640, 2).sum(axis=(2, 4))
        np.testing.assert_array_equal(tensor[0, :, :360], (sums + 2) // 4)
        self.assertTrue((tensor[0, :, 360:] == 114).all())

    def test_round_half_up_and_channel_order(self):
        bgr = np.zeros((720, 1280, 3), np.uint8)
        bgr[0, 0] = (2, 6, 10)
        self.assertEqual(bench.board_top(bgr)[0][0, :, 0, 0].tolist(), [3, 2, 1])

    def test_portrait_right_padding(self):
        tensor, geometry = bench.board_top(np.full((1280, 720, 3), 255, np.uint8))
        self.assertEqual(geometry, (360, 640))
        self.assertTrue((tensor[0, :, :, :360] == 255).all())
        self.assertTrue((tensor[0, :, :, 360:] == 114).all())

    def test_other_aspects_are_top_left(self):
        tensor, geom = bench.board_top(np.full((240, 320, 3), 17, np.uint8))
        self.assertEqual(geom, (640, 480))
        self.assertEqual(tensor[0, 1, 0, 0], 17)
        self.assertEqual(tensor[0, 1, 480, 0], 114)

    def test_native1_640x384_board_top(self):
        tensor, geometry = bench.board_top(np.full((360, 640, 3), 17, np.uint8), input_size=(640, 384))
        self.assertEqual(geometry, (640, 360))
        self.assertEqual(tensor.shape, (1, 3, 384, 640))
        self.assertTrue((tensor[0, :, :360] == 17).all())
        self.assertTrue((tensor[0, :, 360:] == 114).all())

    def test_native1_5040_decode(self):
        raw = np.zeros((1, 5, 5040), dtype=np.float32)
        raw[0, :4, 0] = (320, 180, 100, 60)
        raw[0, 4, 0] = .8
        result = bench.decode(raw, (640, 360), (640, 360), output_shape=(5, 5040))
        self.assertEqual(result[0][:4], (270., 150., 370., 210.))
        self.assertAlmostEqual(result[0][4], .8, places=6)

    def test_sample_frames_keeps_pts(self):
        selected = bench.sample_frames(frames([(), (), (), (), (), (), (), ()], 160), 6)
        self.assertEqual([f.ms for f in selected], [0, 320, 480, 640, 800, 960, 1120])

    def test_wrong_frame_type(self):
        with self.assertRaises(ValueError):
            bench.board_top(np.zeros((3, 3, 3), float))

    def test_vendor_uses_only_channel_seven(self):
        raw = output(84, (50, 50, 20, 30, .25), (100, 100, 30, 20, .2499))
        raw[0, 4:7] = 1
        self.assertEqual(decode(raw), ((80., 70., 120., 130., .25),))

    def test_native_uses_four(self):
        self.assertEqual(decode(output(5, (50, 50, 20, 30, .5))),
                         ((80., 70., 120., 130., .5),))

    def test_clip_before_nms_and_remove_padding(self):
        boxes = decode(output(84, (20, 350, 20, 60, .5), (20, 355, 20, 70, .4),
                              (99, 500, 40, 20, .99)))
        self.assertEqual(boxes, ((20., 640., 60., 720., .5),))

    def test_portrait_coordinate_restore(self):
        boxes = bench.decode(output(5, (350, 600, 60, 200, .5)), (720, 1280), (360, 640))
        self.assertEqual(boxes[0][:4], (640., 1000., 720., 1280.))

    def test_strict_iou_at_boundary(self):
        self.assertEqual(len(decode(output(5, (40, 40, 40, 40, .9),
                                            (50, 40, 40, 40, .8)))), 2)
        self.assertEqual(len(decode(output(5, (40, 40, 40, 40, .9),
                                            (49, 40, 40, 40, .8)))), 1)

    def test_nonfinite_and_degenerate(self):
        self.assertEqual(decode(output(5, (np.nan, 2, 2, 2, .6), (1, 2, -3, 2, .3),
                                       (3, 5, 2, 2, np.inf), (2, 2, 4, 0, .9))), ())

    def test_bad_output_rejected(self):
        for raw in (output().transpose(0, 2, 1), output(6), output(84).astype(float)):
            with self.assertRaises(ValueError):
                decode(raw)

    def test_limit_before_nms(self):
        boxes = [(10, 10, 10, 10, .9)] * 300 + [(200, 200, 5, 5, .7)]
        self.assertEqual(len(decode(output(84, *boxes))), 1)

    def test_cap_after_nms(self):
        self.assertEqual(len(decode(output(5, *((2 + 4*i, 10, 2, 2, .8)
                                                for i in range(120))))), 100)

    def test_input_scaling_and_cpu_only(self):
        for dtype, expected in (("tensor(uint8)", 255), ("tensor(float)", 1)):
            with patch("onnxruntime.InferenceSession") as create:
                session = create.return_value
                session.get_providers.return_value = ["CPUExecutionProvider"]
                session.get_inputs.return_value = [SimpleNamespace(
                    name="x", type=dtype, shape=[1, 3, 640, 640])]
                session.get_outputs.return_value = [SimpleNamespace(type="tensor(float)")]
                session.run.return_value = [output(5)]
                model = bench.Detector(Path("mock.onnx"), 1)
                self.assertFalse(model.infer(np.full((2, 2, 3), 255, np.uint8), .15))
                tensor = session.run.call_args.args[1]["x"]
                self.assertEqual(tensor[0, 0, 0, 0], expected)
                self.assertEqual(create.call_args.kwargs["providers"], ["CPUExecutionProvider"])

    def test_native1_detector_accepts_hw_shape_and_maps_to_vis2_frame(self):
        with patch("onnxruntime.InferenceSession") as create:
            session = create.return_value
            session.get_providers.return_value = ["CPUExecutionProvider"]
            session.get_inputs.return_value = [SimpleNamespace(
                name="x", type="tensor(float)", shape=[1, 3, 384, 640])]
            session.get_outputs.return_value = [SimpleNamespace(
                type="tensor(float)", shape=[1, 5, 5040])]
            raw = np.zeros((1, 5, 5040), dtype=np.float32)
            raw[0, :4, 0] = (320, 180, 100, 60)
            raw[0, 4, 0] = .8
            session.run.return_value = [raw]
            model = bench.Detector(Path("native1.onnx"), 1, "release", "native1_640x384")
            self.assertEqual(model.input_size, (640, 384))
            boxes = model.infer(np.zeros((720, 1280, 3), np.uint8), .15)
            self.assertEqual(boxes[0][:4], (540., 300., 740., 420.))


class Replay(unittest.TestCase):
    def test_n_of_m_requires_new_evidence(self):
        ticks = bench.evaluate(frames([(OUTER,), (), (OUTER,), (INNER,), (OUTER,), ()]),
                               [], PROFILE, .25, 3, 5)
        self.assertEqual([t["confirmed_outside"] for t in ticks], [False]*4 + [True, False])
        self.assertEqual(ticks[3]["inside"], 1)

    def test_long_gap_clears_window(self):
        ticks = bench.evaluate(frames([(OUTER,)] * 4, 1601), [], PROFILE, .25, 2, 3)
        self.assertFalse(any(t["confirmed_outside"] for t in ticks))

    def test_simultaneous_roi_and_threshold_sweep(self):
        trace = StringIO()
        results = bench.replay(frames([(INNER, (*OUTER[:4], .2))] * 4), [], PROFILE,
                               [{"kind": "normal", "start_ms": 0, "end_ms": 1000}],
                               [.15, .20, .25], 1, 1, trace)
        self.assertEqual(results["0.15"][0]["inside_frames"], 4)
        self.assertEqual(results["0.20"][0]["outside_frames"], 4)
        self.assertEqual(results["0.25"][0]["outside_frames"], 0)
        record = json.loads(trace.getvalue().splitlines()[0])
        self.assertEqual(record["outside_fraction"], [0, 1])
        self.assertEqual(len(record["scan"]), 3)

    def test_non_frame_sensor_tick_does_not_advance_vision(self):
        ticks = bench.evaluate(frames([(OUTER,), (OUTER,)], 1000),
                               [(330, {"mq2_mv": 700})], PROFILE, .25, 2, 2)
        self.assertNotIn("seq", ticks[1])
        self.assertEqual(ticks[0]["state"], "UNKNOWN")
        self.assertEqual(ticks[1]["state"], "WATCH")
        self.assertTrue(ticks[2]["confirmed_outside"])

    def test_fresh_heat_corroborates_and_expires(self):
        ticks = bench.evaluate(frames([(OUTER,)] * 11, 1000),
                               [(i*1000, {"temp_c": 62}) for i in range(4)], PROFILE, .25, 1, 1)
        self.assertEqual([t["state"] for t in ticks[:4]], ["WATCH", "WATCH", "WARNING", "HIGH"])
        self.assertEqual(ticks[-1]["state"], "WARNING")

    def test_csv_independent_samples_and_invalid(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "test.csv"
            p.write_text("video,ms,temp_c,mq2_mv\na,0,25.5,460\na,100,,invalid\na,110,28,\n")
            rows = bench.load_csv(p, ["a"])["a"]
            a, b, c = [env for _, env in bench.environment_stream(rows)]
            self.assertEqual(a.temp, b.temp)
            self.assertIsNone(b.mq2.value)
            self.assertEqual(b.mq2, c.mq2)
            self.assertEqual(c.temp.value, 28)

    def test_reject_bad_csv(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "test.csv"
            for row in ("a,0,26,420", "a,1,nan,420", "b,1,25,", "a,2,,", "a,2,,5200"):
                p.write_text(f"video,ms,temp_c,mq2_mv\na,0,25,400\n{row}\n")
                with self.assertRaises(ValueError):
                    bench.load_csv(p, ["a"])

    def test_no_truth_no_statistics(self):
        ticks = bench.evaluate(frames([(OUTER,)] * 5), [], PROFILE, .25, 1, 1)
        metrics = bench.aggregate([bench.summarize_event(ticks, bench.labels_for(None, 1250)[0])])
        self.assertIsNone(metrics["high"]["abnormal"]["p50_ms"])
        self.assertIsNone(metrics["confirmed_outside"]["tpr_minus_normal_fpr"])
        self.assertIsNone(metrics["suppression_rate"])

    def test_events_are_half_open_and_disjoint(self):
        for spec in ([{"kind": "other"}], [{"kind": "normal", "end_ms": 0}],
                     [{"kind": "normal"}, {"kind": "abnormal", "start_ms": 1}]):
            with self.assertRaises(ValueError):
                bench.labels_for(spec, 1000)

    def test_unlabelled_or_abnormal_flash_is_not_a_false_positive(self):
        ticks = bench.evaluate(frames([(), (OUTER,), ()]), [], PROFILE, .25, 1, 1)
        for kind in ("unlabelled", "abnormal"):
            event = bench.summarize_event(ticks, dict(start_ms=0, end_ms=750, kind=kind))
            self.assertEqual(event["flashes"], 0)

    def test_flash_denominator_and_misses(self):
        ticks = bench.evaluate(frames([(), (OUTER,), ()]), [], PROFILE, .25, 1, 1)
        events = [bench.summarize_event(ticks, dict(start_ms=0, end_ms=750, kind=kind))
                  for kind in ("normal", "abnormal")]
        metrics = bench.aggregate(events)
        self.assertEqual(metrics["suppression_rate"], 0)
        self.assertEqual(metrics["high"]["abnormal"]["rate"], 0)
        self.assertIsNone(metrics["high"]["abnormal"]["p95_ms"])

    def test_controls_keep_model_scores_separate(self):
        metrics = bench.control_events([.25], 3, 5)["metrics"]["0.25"]
        self.assertEqual(metrics["suppression_rate"], 1)
        self.assertEqual(metrics["high"]["tpr_minus_normal_fpr"], 1)
        self.assertEqual(metrics["high"]["abnormal"]["p50_ms"], 5500)
        self.assertEqual(metrics["high"]["abnormal"]["p95_ms"], 6850)

    def test_alarm_predating_an_abnormal_event_gets_no_latency_credit(self):
        ticks = bench.evaluate(frames([(OUTER,)] * 5), [], PROFILE, .25, 1, 1)
        event = bench.summarize_event(ticks, dict(start_ms=250, end_ms=1250, kind="abnormal"))
        self.assertIsNone(event["delays_ms"]["confirmed_outside"])
        self.assertIn("confirmed_outside", event["active_before_start"])

    def test_new_rising_edge_after_clear_counts(self):
        ticks = bench.evaluate(frames([(OUTER,), (OUTER,), (), (OUTER,)]), [], PROFILE, .25, 1, 1)
        event = bench.summarize_event(ticks, dict(start_ms=250, end_ms=1000, kind="abnormal"))
        self.assertEqual(event["delays_ms"]["confirmed_outside"], 500)

    def test_trace_identity_and_clock_checked_before_reuse(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            trace = root / "trace_000.jsonl"
            trace.write_text(json.dumps(dict(ms=0, seq=1, boxes=[OUTER])) + "\n")
            entry = dict(width=1280, height=720, frames=1, fps=4, end_ms=250,
                         video="a", sha256="a"*64, trace=trace.name, trace_sha256=bench.digest(trace))
            actual, _ = bench.cached_frames(root, entry, 0, .25)
            self.assertEqual(actual[0].boxes, (OUTER,))
            trace.write_text(json.dumps(dict(ms=1, seq=1, boxes=[])))
            with self.assertRaisesRegex(ValueError, "identity"):
                bench.cached_frames(root, entry, 0, .25)
            entry.update(trace_sha256=bench.digest(trace))
            with self.assertRaisesRegex(ValueError, "discontinuity"):
                bench.cached_frames(root, entry, 0, .25)

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            bench.evaluate([], [], PROFILE, .25, 6, 5)


if __name__ == "__main__":
    unittest.main()

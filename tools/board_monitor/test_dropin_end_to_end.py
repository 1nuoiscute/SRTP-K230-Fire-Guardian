"""Real ORT CPU and video decoder; temporary constant outputs are protocol fixtures only."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import offline_video_fusion_bench as bench


class DropInEndToEnd(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.video = self.root / "generated.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 4., (128, 72))
        self.assertTrue(writer.isOpened())
        try:
            for i in range(24):
                writer.write(np.full((72, 128, 3), i, dtype=np.uint8))
        finally:
            writer.release()
        self.labels = self.root / "events.json"
        self.labels.write_text(json.dumps({self.video.name: [
            {"start_ms": 0, "end_ms": 1000, "kind": "normal"},
            {"start_ms": 1000, "end_ms": 6000, "kind": "abnormal"}]}))
        self.csv = self.root / "env.csv"
        self.csv.write_text("video,ms,temp_c,mq2_mv\n" + "".join(
            f"{self.video.name},{i*1000},24,{700 if i else 420}\n" for i in range(6)))

    def model(self, channels, dtype):
        result = np.zeros((1, channels, 8400), np.float32)
        result[0, :4, 0] = [30, 60, 20, 30]
        result[0, 7 if channels == 84 else 4, 0] = .45
        node = helper.make_node("Constant", [], ["y"], value=numpy_helper.from_array(result))
        graph = helper.make_graph([node], "fixture",
                                  [helper.make_tensor_value_info("x", dtype, [1, 3, 640, 640])],
                                  [helper.make_tensor_value_info("y", TensorProto.FLOAT, result.shape)])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        path = self.root / "fixture.onnx"
        onnx.save(model, path)
        return path

    def invoke(self, out, *source):
        argv = ["bench", *map(str, source), "--labels", str(self.labels), "--sensor-csv", str(self.csv),
                "--thresholds", "0.25", "0.50", "--threads", "1", "--out", str(out)]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            bench.main()
        return json.loads((out / "summary.json").read_text(encoding="utf8"))

    def check_abi(self, channels, dtype):
        path = self.model(channels, dtype)
        before = [bench.digest(p) for p in (path, self.video)]
        output = self.root / "cpu"
        result = self.invoke(output, "--model", path, "--video", self.video)
        self.assertEqual(result["provider"], "CPUExecutionProvider")
        self.assertEqual(result["layout"], "vendor80" if channels == 84 else "native1")
        self.assertEqual(result["videos"][0]["frames"], 24)
        self.assertEqual(len((output/"trace_000.jsonl").read_text().splitlines()), 24)
        self.assertEqual(result["metrics"]["0.25"]["high"]["abnormal"]["p50_ms"], 3000)
        self.assertEqual(result["metrics"]["0.50"]["high"]["abnormal"]["triggered"], 0)
        self.assertIn("合成控制组", (output/"summary.md").read_text(encoding="utf8"))
        with patch.object(bench, "Detector", side_effect=AssertionError("re-inference")):
            cached = self.invoke(self.root/"cached", "--from-report", output/"summary.json")
        self.assertEqual(result["metrics"], cached["metrics"])
        self.assertEqual(result["videos"][0]["trace_sha256"], cached["videos"][0]["trace_sha256"])
        self.assertEqual(before, [bench.digest(p) for p in (path, self.video)])

    def test_native_uint8(self):
        self.check_abi(5, TensorProto.UINT8)

    def test_vendor_float(self):
        self.check_abi(84, TensorProto.FLOAT)

    def test_refuse_mismatched_digest_before_inference(self):
        path = self.model(5, TensorProto.FLOAT)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.invoke(self.root/"bad", "--model", path, "--video", self.video,
                        "--expected-sha256", "0"*64)
        self.assertFalse((self.root/"bad").exists())


if __name__ == "__main__":
    unittest.main()

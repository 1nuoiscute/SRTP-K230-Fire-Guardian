"""Compile only the repository's two CPU math blocks, with synthetic host buffers."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from offline_video_fusion_bench import board_top, decode


SOURCE = Path(__file__).resolve().parents[2] / "src/recording_demo"
ORACLE = """
#include "dual_vision.h"
#include <fstream>
int main(int argc, char**) {
    using Dims = std::vector<unsigned>;
    const bool native=argc==2;
    auto model=fire::Model::identify(Dims{1,3,native?384u:640u,640},
                                     Dims{1,native?5u:84u,native?5040u:8400u},true,true);
    static_assert(sizeof(fire::Box)==20);
    static unsigned char src[3*1280*720];
    std::vector<unsigned char> dst(model.input_bytes());
    std::vector<float> raw(model.floats());
    if (!std::ifstream("rgb",std::ios::binary).read((char*)src,sizeof src)) return 1;
    if (!std::ifstream("raw",std::ios::binary).read((char*)raw.data(),raw.size()*4)) return 2;
    model.preprocess(src,sizeof src,dst.data(),dst.size());
    const auto boxes = model.decode(raw.data(),raw.size());
    if (!std::ofstream("tensor",std::ios::binary).write((char*)dst.data(), dst.size())) return 3;
    if (!std::ofstream("kept",std::ios::binary).write((const char*)boxes.data(),
        boxes.size()*sizeof(fire::Box))) return 4;
    return 0;
}
"""


class ReferenceMath(unittest.TestCase):
    def test_original_cpp_integer_resize_clip_nms_and_caps(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"oracle.cc").write_text(ORACLE, encoding="utf-8")
            exe = root / ("oracle.exe" if os.name == "nt" else "oracle")
            subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "oracle.cc",
                            "-I",str(SOURCE),str(SOURCE/"dual_vision.cc"), "-o", str(exe)], cwd=root, check=True)
            rng = np.random.default_rng(20261219)
            bgr = rng.integers(256, size=(720, 1280, 3), dtype=np.uint8)
            bgr[:, :, ::-1].transpose(2, 0, 1).copy().tofile(root/"rgb")
            for height, channels, anchors, channel, args in (
                    (640, 84, 8400, 7, []), (384, 5, 5040, 4, ["native"])):
                actual, geometry = board_top(bgr, input_size=(640, height))
                for n in (8, 240, anchors):
                    with self.subTest(anchors=n):
                        raw = np.zeros((1, channels, anchors), np.float32)
                        raw[0, :4, :n] = rng.uniform(-10, 1, (4, n)) + rng.uniform(
                            0, np.array([660, 460, 300, 240])[:, None], (4, n))
                        raw[0, channel, :n] = rng.permutation(np.linspace(.15, .98, n, dtype=np.float32))
                        raw[0, channel, :5] = [.25, .999, .998, np.nan, .997]
                        raw[0, :4, :5] = np.array([[100, 90, 3, 8], [40, 40, 40, 40],
                                                   [50, 40, 40, 40], [60, 60, 10, 10],
                                                   [40, 40, 40, 40]], dtype=np.float32).T
                        raw.tofile(root/"raw")
                        subprocess.run([str(exe), *args], cwd=root, check=True)
                        self.assertEqual((root/"tensor").read_bytes(), actual.tobytes())
                        expected = np.fromfile(root/"kept", dtype=np.float32).reshape(-1, 5)
                        np.testing.assert_array_equal(expected, decode(raw, (1280, 720), geometry))


if __name__ == "__main__":
    unittest.main()

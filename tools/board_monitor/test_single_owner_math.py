"""Compile only the repository's two CPU math blocks, with synthetic host buffers."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from offline_video_fusion_bench import board_top, decode


def host_oracle():
    path = Path(__file__).resolve().parents[2] / "src/recording_demo/single_owner_vision.cc"
    src = path.read_text(encoding="utf-8")
    # Intentionally fail on a moved block: re-audit the ABI before updating these anchors.
    constants = src[src.index("static constexpr int W="):].splitlines()[0]
    box = src[src.index("struct Box {"):].splitlines()[0]
    prep = src[src.index("memset(v,114,"):src.index("\n  }\n  hrt::sync(input")]
    post = src[src.index("std::vector<Box> boxes;"):src.index("return kept;")]
    return """
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>
""" + constants + "\n" + box + """
static void preprocess(const unsigned char *rgb, unsigned char *v) {
""" + prep + """
}
static std::vector<Box> detections(const float *v) {
""" + post + """
    return kept;
}
int main() {
    static_assert(sizeof(Box)==20);
    static unsigned char src[3*SW*SH], dst[3*MW*MW];
    static float raw[84*N];
    if (!std::ifstream("rgb",std::ios::binary).read((char*)src,sizeof src)) return 1;
    if (!std::ifstream("raw",std::ios::binary).read((char*)raw,sizeof raw)) return 2;
    preprocess(src, dst);
    const auto boxes = detections(raw);
    if (!std::ofstream("tensor",std::ios::binary).write((char*)dst, sizeof dst)) return 3;
    if (!std::ofstream("kept",std::ios::binary).write((const char*)boxes.data(),
        boxes.size()*sizeof(Box))) return 4;
    return 0;
}
"""


class ReferenceMath(unittest.TestCase):
    def test_original_cpp_integer_resize_clip_nms_and_caps(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"oracle.cc").write_text(host_oracle(), encoding="utf-8")
            exe = root / ("oracle.exe" if os.name == "nt" else "oracle")
            subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "oracle.cc",
                            "-o", str(exe)], cwd=root, check=True)
            rng = np.random.default_rng(20261219)
            bgr = rng.integers(256, size=(720, 1280, 3), dtype=np.uint8)
            bgr[:, :, ::-1].transpose(2, 0, 1).copy().tofile(root/"rgb")
            actual, geometry = board_top(bgr)
            for n in (8, 240, 8400):
                with self.subTest(anchors=n):
                    raw = np.zeros((1, 84, 8400), np.float32)
                    raw[0, :4, :n] = rng.uniform(-10, 1, (4, n)) + rng.uniform(
                        0, np.array([660, 460, 300, 240])[:, None], (4, n))
                    raw[0, 7, :n] = rng.permutation(np.linspace(.15, .98, n, dtype=np.float32))
                    raw[0, 7, :5] = [.25, .999, .998, np.nan, .997]
                    raw[0, :4, :5] = np.array([[100, 90, 3, 8], [40, 40, 40, 40],
                                               [50, 40, 40, 40], [60, 60, 10, 10],
                                               [40, 40, 40, 40]], dtype=np.float32).T
                    raw.tofile(root/"raw")
                    subprocess.run([str(exe)], cwd=root, check=True)
                    self.assertEqual((root/"tensor").read_bytes(), actual.tobytes())
                    expected = np.fromfile(root/"kept", dtype=np.float32).reshape(-1, 5)
                    np.testing.assert_array_equal(expected, decode(raw, (1280, 720), geometry))


if __name__ == "__main__":
    unittest.main()

"""Small CPU-only checks for class isolation, geometry and deduplication."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from dual_native_smoke import DualNative
from smoke_v1 import overlaps, preprocess_board_top_rect


class SmokePipelineTest(unittest.TestCase):
    def test_borderline_and_cross_view_duplicates(self):
        a = ["a", 0, 0]
        self.assertTrue(overlaps(a, ["b", 65535, 255]))
        self.assertFalse(overlaps(a, ["b", 65535, 511]))
        self.assertTrue(overlaps(a, ["a", 65535, 511]))

    def test_full_hd_aspect_uses_bottom_padding(self):
        x, meta = preprocess_board_top_rect(Image.new("RGB", (1280,720), (1,2,3)))
        self.assertEqual(x.shape, (1,3,384,640))
        self.assertEqual(meta["new_h"], 360)
        self.assertTrue((x[0,:,359,0] == [1,2,3]).all())
        self.assertTrue((x[:,:,360:,:] == 114).all())

    def test_same_box_two_classes_survives_independent_nms(self):
        def fake_head(path, role):
            def predict(x):
                self.assertEqual(x.shape, (1,3,384,640))
                out = np.zeros((1,5,5040), dtype=np.float32)
                out[0,:,0] = [300,180,100,100,.8 if role == "smoke" else .6]
                out[0,:,1] = [300,180,100,100,.5]
                return out
            return predict

        with patch("dual_native_smoke.open_head", fake_head):
            result = DualNative("f", "s").predict(Image.new("RGB",(1280,720)))
        for role, score in [("smoke", .8), ("fire", .6)]:
            self.assertEqual(len(result[role]), 1)
            self.assertAlmostEqual(result[role][0]["score"], score)
            self.assertEqual(result[role][0]["x1"], 500)


if __name__ == "__main__":
    unittest.main()

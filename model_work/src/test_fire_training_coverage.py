"""Numerical label-bound and nonsquare target-size regression checks."""
import unittest
from audit_fire_training_coverage_20261117 import decode_boxes,boundary_overflow,min_side_640


class TrainingCoverageTests(unittest.TestCase):
    def test_six_decimal_border_rounding_is_preserved_not_clipped(self):
        box=decode_boxes('0 0.300000 0.500000 0.600001 0.5\n',640,640)[0]
        self.assertLess(box[0],0.)
        self.assertAlmostEqual(boundary_overflow(box,640,640),.00032,places=7)
        self.assertLess(boundary_overflow(box,640,640),.001)

    def test_substantive_overflow_exceeds_serialization_tolerance(self):
        with self.assertRaises(ValueError):decode_boxes('0 0.3 0.5 0.6001 0.5\n',640,640)
        self.assertGreater(boundary_overflow([-.032,160.,384.032,480.],640,640),.001)
        with self.assertRaises(ValueError):decode_boxes('1 .5 .5 .2 .2\n',640,640)

    def test_square_letterbox_scale_uses_original_longer_dimension(self):
        box=decode_boxes('0 .5 .5 .5 .5\n',1280,720)[0]
        self.assertEqual(box,[320.,180.,960.,540.])
        self.assertEqual(min_side_640(box,1280,720),180.)


if __name__=='__main__':unittest.main()

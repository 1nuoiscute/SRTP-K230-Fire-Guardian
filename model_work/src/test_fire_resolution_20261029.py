"""Regression tests for the resolution comparison's evidence boundaries."""
import unittest

from eval_fire_resolution_20261029 import (
    NAMES, baseline_difference, combine_video_rows, empty_runs, validate_boxes,
)


def box(x1=0, y1=0, x2=10, y2=10, confidence=0.5):
    return dict(xyxy=[x1, y1, x2, y2], confidence=confidence)


class ResolutionEvidenceTests(unittest.TestCase):
    @staticmethod
    def inventories():
        full = [dict(frame_index=i, source_pixel_sha256=str(i), predictions={n: [] for n in NAMES})
                for i in range(734)]
        samples = [dict(video_index=7, **full[i]) for i in range(27)]
        for i in range(280):
            samples.append(dict(video_index=1 + i % 6, frame_index=i,
                                source_pixel_sha256="sample" + str(i),
                                predictions={n: [] for n in NAMES}))
        return samples, full

    def test_missing_frame_cannot_masquerade_as_full_video(self):
        samples, full = self.inventories()
        full[-1] = dict(full[-2])
        with self.assertRaises(ValueError):
            combine_video_rows(samples, full)

    def test_duplicate_sample_not_counted_twice(self):
        samples, full = self.inventories()
        samples[-1] = dict(samples[-2])
        with self.assertRaises(ValueError):
            combine_video_rows(samples, full)

    def test_overlapping_pixels_and_predictions_must_agree(self):
        samples, full = self.inventories()
        samples[0] = dict(samples[0], source_pixel_sha256="different")
        with self.assertRaises(ValueError):
            combine_video_rows(samples, full)
        samples, full = self.inventories()
        samples[0] = dict(samples[0], predictions={n: [box()] for n in NAMES})
        with self.assertRaises(ValueError):
            combine_video_rows(samples, full)

    def test_expected_merge_and_empty_runs_preserve_gaps(self):
        samples, full = self.inventories()
        self.assertEqual(len(combine_video_rows(samples, full)), 1014)
        rows = [dict(frame_index=i, predictions={"m": {"boxes": [box()] if i == 2 else []}})
                for i in (0, 1, 2, 3, 5)]
        self.assertEqual(empty_runs(rows, "m"), [
            dict(start=0, end=1, frames=2), dict(start=3, end=3, frames=1),
            dict(start=5, end=5, frames=1)])

    def test_invalid_detector_output_fails_before_metrics(self):
        for candidate in (box(x2=0), box(x1=-1), box(x2=101), box(confidence=float("nan")),
                          box(y2=float("inf")), box(confidence=0.249)):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                validate_boxes([candidate], 100, 100)
        validate_boxes([box(x2=100, y2=100)], 100, 100)

    def test_baseline_rounding_is_distinct_from_changed_predictions(self):
        self.assertTrue(baseline_difference([box(confidence=0.50004)], [box()])["within_tolerance"])
        self.assertFalse(baseline_difference([box()], [])["within_tolerance"])
        self.assertFalse(baseline_difference([box(x1=1)], [box()])["within_tolerance"])
        self.assertFalse(baseline_difference([box(confidence=0.51)], [box()])["within_tolerance"])


if __name__ == "__main__":
    unittest.main()


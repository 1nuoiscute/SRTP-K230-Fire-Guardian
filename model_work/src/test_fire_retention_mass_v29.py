"""Analytical reconstruction tests for the normalization diagnostic."""
import unittest
import torch
from diagnose_fire_retention_mass_v29 import mass_breakdown


class MassTests(unittest.TestCase):
    def pair(self, logits):
        scores = torch.tensor(logits, dtype=torch.float32).reshape(-1, 1, 2)
        boxes = torch.zeros(scores.shape[0], 8, 2)
        teacher = dict(scores=scores, boxes=boxes)
        delta = torch.tensor([.1, -.1]).repeat(4).reshape(1, 8, 1)
        student = dict(scores=scores+.4, boxes=boxes+delta)
        return student, teacher

    def test_global_loss_matches_production_and_image_decomposition(self):
        s,t = self.pair([[1., 1.], [-2., -2.]])
        r = mass_breakdown(s,t,2)
        for value in r.values():
            self.assertAlmostEqual(value['global_loss'], sum(value['global_contribution']), places=6)
            self.assertAlmostEqual(value['global_loss'], value['reconstructed_global_loss'], places=6)
        self.assertGreater(r['classification']['global_coefficient'][0], r['classification']['global_coefficient'][1])

    def test_low_mass_clamp_and_zero_geometry_are_explicit(self):
        s,t = self.pair([[-12., -12.], [-14., -14.]])
        r = mass_breakdown(s,t,2)
        self.assertEqual(r['classification']['denominator'], 1.)
        self.assertEqual(r['classification']['global_coefficient'], [1.,1.])
        self.assertEqual(r['geometry']['mass'], [0.,0.])
        self.assertEqual(r['geometry']['global_loss'], 0.)
        self.assertAlmostEqual(r['classification']['global_loss'], 2*r['classification']['equal_image_mean_loss'], places=6)

    def test_duplicating_diagnostic_batch_preserves_unclamped_global_mean(self):
        s,t = self.pair([[1., 1.], [2., 2.]])
        r = mass_breakdown(s,t,2)
        repeated = mass_breakdown({k:torch.cat([v,v]) for k,v in s.items()},
                                  {k:torch.cat([v,v]) for k,v in t.items()},2)
        for name in r:
            self.assertAlmostEqual(r[name]['global_loss'], repeated[name]['global_loss'], places=6)
            self.assertAlmostEqual(r[name]['equal_image_mean_loss'], repeated[name]['equal_image_mean_loss'], places=6)


if __name__ == '__main__':
    unittest.main()

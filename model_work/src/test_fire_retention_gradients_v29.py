"""Analytical edge cases for conflict metrics and additive source gradients."""
import unittest
import math
import torch
from diagnose_fire_retention_gradients_v29 import summarize_pair, subset_terms, resolved_hyperparameters
from fire_teacher_loss import retention_terms
from capture_fire_training_batches_v29 import select_batches


class GradientDiagnosticTests(unittest.TestCase):
    def test_opposite_gradients_and_zero_gradient_do_not_fake_alignment(self):
        v=summarize_pair(4.,1.,-2.)
        self.assertEqual(v['cosine'],-1.)
        self.assertEqual(v['combined_norm'],1.)
        self.assertEqual(v['supervised_dot_combined'],2.)
        self.assertEqual(v['retention_dot_combined'],-1.)
        z=summarize_pair(4.,0.,0.)
        self.assertIsNone(z['cosine'])
        self.assertEqual(z['retention_to_supervised_norm'],0.)

    def test_combined_clipping_scale_uses_vector_sum(self):
        v=summarize_pair(144.,25.,0.)
        self.assertEqual(v['combined_norm'],13.)
        self.assertAlmostEqual(v['combined_clip10_scale'],10/13)
        with self.assertRaises(ValueError):summarize_pair(1.,1.,2.)
        with self.assertRaises(ValueError):summarize_pair(-1.,1.,0.)

    def test_source_contributions_and_gradients_preserve_whole_batch_denominator(self):
        teacher=dict(scores=torch.tensor([[[2.,2.]], [[-.5,-.5]]]),boxes=torch.zeros(2,8,2))
        student=dict(scores=(teacher['scores']+.3).requires_grad_(),boxes=(teacher['boxes']+torch.randn(2,8,2)*.1).requires_grad_())
        full=retention_terms(student,teacher,torch.tensor([True,True]),2)
        left=subset_terms(student,teacher,[0],2);right=subset_terms(student,teacher,[1],2)
        for f,a,b in zip(full,left,right):self.assertTrue(torch.allclose(f,a+b,atol=1e-6))
        g=torch.autograd.grad(sum(full),(student['scores'],student['boxes']),retain_graph=True)
        split=torch.autograd.grad(sum(left)+sum(right),(student['scores'],student['boxes']))
        for a,b in zip(g,split):self.assertTrue(torch.allclose(a,b,atol=1e-6))
        isolated=retention_terms(student,teacher,torch.tensor([True,False]),2)
        self.assertNotAlmostEqual(float(isolated[0].detach()),float(left[0].detach()),places=5)

    def test_empty_source_subset_has_exact_zero_loss_and_gradient(self):
        teacher=dict(scores=torch.zeros(2,1,2),boxes=torch.zeros(2,8,2))
        student={k:v.clone().requires_grad_() for k,v in teacher.items()}
        a,b=subset_terms(student,teacher,[],2)
        self.assertEqual(float((a+b).detach()),0.)
        gradients=torch.autograd.grad(a+b,(student['scores'],student['boxes']))
        self.assertTrue(all(torch.count_nonzero(g)==0 for g in gradients))

    def test_partial_launch_overrides_cannot_substitute_for_resolved_loss_gains(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'args.yaml'
            path.write_text('epochs: 6\n',encoding='utf8')
            with self.assertRaises(ValueError):resolved_hyperparameters(path)
            path.write_text('box: 7.5\ncls: 0.5\ndfl: 1.5\ncls_pw: 0.0\nnbs: 8\n',encoding='utf8')
            self.assertEqual(resolved_hyperparameters(path).box,7.5)

    def test_stratum_selection_is_earliest_and_deduplicated(self):
        members={k:dict(origin=k) for k in ('commons_reviewed_blue','reviewed_flame','reviewed_old_video','legacy_train')}
        sources=['commons_reviewed_blue','commons_reviewed_blue','reviewed_flame','reviewed_flame','reviewed_old_video','reviewed_old_video','legacy_train','legacy_train','negative']
        rows=[dict(batch=i+1,files=[s]) for i,s in enumerate(sources)]
        selected,groups=select_batches(rows,members)
        self.assertEqual(selected,list(range(1,10)))
        self.assertEqual(groups['zero_retention'],[9])
        with self.assertRaises(ValueError):select_batches(rows[:2],members)


if __name__=='__main__':unittest.main()

"""Projection direction and actual pre-optimizer application invariants."""
import unittest
from types import SimpleNamespace
import torch
from fire_classification_projection_v30 import projection_plan, ClassificationProjectionLoss


class ProjectionTests(unittest.TestCase):
    def test_conflict_removes_only_opposing_component(self):
        s=[torch.tensor([-2.,3.])];r=[torch.tensor([1.,0.])]
        c,info=projection_plan(s,r)
        self.assertTrue(torch.equal(c[0],torch.tensor([0.,3.])))
        self.assertEqual(info['alpha'],2.)
        self.assertEqual(info['dot_after'],0.)
        self.assertTrue(info['projected'])

    def test_aligned_gradients_are_byte_identical(self):
        s=[torch.tensor([2.,3.])];r=[torch.tensor([1.,0.])]
        c,info=projection_plan(s,r)
        self.assertEqual(info['alpha'],0.)
        self.assertTrue(torch.equal(c[0],s[0]))

    def test_zero_retention_has_no_defined_angle_or_change(self):
        s=[torch.tensor([-2.,3.])];r=[torch.zeros(2)]
        c,info=projection_plan(s,r)
        self.assertFalse(info['projected']);self.assertIsNone(info['cosine_before'])
        self.assertTrue(torch.equal(c[0],s[0]))

    def test_antiparallel_keeps_retention_and_removes_native_component(self):
        r=[torch.tensor([1.,2.])];s=[-2*r[0]]
        c,info=projection_plan(s,r)
        self.assertEqual(info['alpha'],2.)
        self.assertTrue(torch.equal(c[0]+r[0],r[0]))

    def test_vector_inventory_and_finite_contracts(self):
        a=torch.ones(2)
        for s,r in [([],[]),([a],[]),([a],[torch.ones(3)]),([a],[a.double()]),([torch.tensor([float('nan'),1.])],[a]),([torch.ones(2,dtype=torch.int32)],[torch.ones(2,dtype=torch.int32)])]:
            with self.assertRaises(ValueError):projection_plan(s,r)

    def fake(self,eligible=True):
        classes=[(f'model.23.cv3.part{i}',torch.nn.Parameter(torch.zeros(2))) for i in range(42)]
        others=[(f'model.23.cv2.part{i}',torch.nn.Parameter(torch.zeros(1))) for i in range(24)]
        s=[torch.tensor([-2.,3.]) for _ in classes];r=[torch.tensor([1.,0.]) for _ in classes]
        c,info=projection_plan(s,r)
        for (_,p),a,b in zip(classes,s,r):p.grad=a+b
        for _,p in others:p.grad=torch.tensor([4.])
        obj=ClassificationProjectionLoss.__new__(ClassificationProjectionLoss)
        obj.core=SimpleNamespace(named_parameters=lambda:iter(classes+others),parameters=lambda:iter([p for _,p in classes+others]))
        obj.class_named=classes;obj.parameters=[p for _,p in classes];obj.projection_records=[]
        obj.pending=dict(eligible=42,supervised=s,retained=r,corrected=c,info=info) if eligible else dict(eligible=0)
        trainer=SimpleNamespace(amp=False,accumulate=1,scaler=SimpleNamespace(is_enabled=lambda:False),epoch=0)
        return obj,trainer,classes,others

    def test_actual_gradients_change_only_classification_and_once(self):
        obj,trainer,classes,others=self.fake()
        before=[p.grad.clone() for _,p in others]
        record=obj.apply_projection(trainer)
        self.assertTrue(record['projected'])
        self.assertEqual(record['dot_after'],0.)
        self.assertTrue(all(torch.equal(p.grad,torch.tensor([1.,3.])) for _,p in classes))
        self.assertTrue(all(torch.equal(p.grad,b) for (_,p),b in zip(others,before)))
        self.assertIsNone(obj.pending)
        with self.assertRaises(RuntimeError):obj.apply_projection(trainer)

    def test_zero_eligible_preserves_every_actual_gradient(self):
        obj,trainer,classes,others=self.fake(eligible=False)
        before=[p.grad.clone() for _,p in classes+others]
        record=obj.apply_projection(trainer)
        self.assertFalse(record['projected'])
        self.assertTrue(all(torch.equal(p.grad,b) for (_,p),b in zip(classes+others,before)))

    def test_mismatch_and_accumulation_fail_before_optimizer(self):
        obj,trainer,classes,others=self.fake();classes[0][1].grad.add_(.5)
        with self.assertRaises(RuntimeError):obj.apply_projection(trainer)
        obj,trainer,_,_=self.fake();trainer.accumulate=2
        with self.assertRaises(RuntimeError):obj.apply_projection(trainer)


if __name__=='__main__':unittest.main()

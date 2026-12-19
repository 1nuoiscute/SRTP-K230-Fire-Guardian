"""Extra consistency forwards may learn affine weights but never update BN statistics."""
import tempfile
import unittest
from pathlib import Path
import torch
from fire_cross_scale_retention_v28 import frozen_bn_forward,preserve_paths

class CrossScaleTests(unittest.TestCase):
    def model(self):
        return torch.nn.Sequential(torch.nn.BatchNorm2d(2),torch.nn.Conv2d(2,2,1),torch.nn.BatchNorm2d(2)).train()

    def test_extra_forward_keeps_statistics_and_affine_gradients(self):
        core=self.model();core[2].eval()
        before={k:v.clone() for k,v in core.state_dict().items() if k.endswith(('running_mean','running_var','num_batches_tracked'))}
        with frozen_bn_forward(core):
            self.assertTrue(all(not m.training for m in core.modules() if isinstance(m,torch.nn.BatchNorm2d)))
            core(torch.randn(3,2,4,4)).square().sum().backward()
        self.assertTrue(core[0].training);self.assertFalse(core[2].training)
        self.assertTrue(all(torch.equal(v,core.state_dict()[k]) for k,v in before.items()))
        self.assertGreater(core[0].weight.grad.abs().sum().item(),0)

    def test_exception_restores_every_original_flag(self):
        core=self.model();core[2].eval()
        with self.assertRaisesRegex(RuntimeError,'deliberate'):
            with frozen_bn_forward(core):raise RuntimeError('deliberate')
        self.assertTrue(core[0].training);self.assertFalse(core[2].training)

    def test_illegal_buffer_update_fails_and_restores_all_flags(self):
        core=self.model()
        with self.assertRaisesRegex(RuntimeError,'altered BN'):
            with frozen_bn_forward(core):core[0].running_mean.add_(1)
        self.assertTrue(core[0].training);self.assertTrue(core[2].training)

    def test_negatives_revisions_new_sources_are_never_retained(self):
        with tempfile.TemporaryDirectory() as d:
            data=Path(d);labels=data/'labels/train';labels.mkdir(parents=True)
            rows=[]
            variants=[{}, {'teacher_preserve':False},{'label_revised':True},{'visible_flame_train_revision':True},
                      {'origin':'new_source'}, {'teacher_preserve':1}, {'empty':True}]
            for i,change in enumerate(variants):
                row=dict(image=f'{i}.jpg',teacher_preserve=True,origin='legacy_train',label_revised=False,visible_flame_train_revision=False)
                row.update({k:v for k,v in change.items() if k!='empty'});rows.append(row)
                (labels/f'{i}.txt').write_text('' if change.get('empty') else '0 .5 .5 .2 .2\n',encoding='utf8')
            self.assertEqual(preserve_paths(data,rows),[str((data/'images/train/0.jpg').resolve())])

if __name__=='__main__':unittest.main()

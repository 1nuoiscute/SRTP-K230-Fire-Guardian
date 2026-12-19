"""Head-state swaps must preserve fixed tensors and exact candidate definitions."""
import copy
import unittest
import torch
from run_fire_head_state_v27 import make_state

class HeadStateTests(unittest.TestCase):
    def endpoints(self):
        a={'model.0.conv.weight':torch.tensor([1.]),'model.23.dfl.conv.weight':torch.tensor([2.]),
           'model.23.cv2.0.bn.weight':torch.tensor([3.]),'model.23.cv2.0.bn.bias':torch.tensor([4.]),
           'model.23.cv2.0.bn.running_mean':torch.tensor([5.]),'model.23.cv2.0.bn.running_var':torch.tensor([6.]),
           'model.23.cv2.0.bn.num_batches_tracked':torch.tensor(7)}
        b={k:v.clone() for k,v in a.items()}
        for k in b:
            if k.startswith('model.23.') and '.dfl.' not in k:b[k]+=10
        return a,b

    def test_swaps_affect_buffers_separately_from_bn_affine_parameters(self):
        a,b=self.endpoints()
        old_a=copy.deepcopy(a);old_b=copy.deepcopy(b)
        for spec,parameter_source,buffer_source in [('v26_parameters_v18_bn',b,a),('v18_parameters_v26_bn',a,b)]:
            result=make_state(a,b,spec)
            for key in ('weight','bias'):
                name='model.23.cv2.0.bn.'+key
                self.assertTrue(torch.equal(result[name],parameter_source[name]))
            for key in ('running_mean','running_var','num_batches_tracked'):
                name='model.23.cv2.0.bn.'+key
                self.assertTrue(torch.equal(result[name],buffer_source[name]))
        self.assertTrue(all(torch.equal(a[k],old_a[k]) and torch.equal(b[k],old_b[k]) for k in a))

    def test_half_is_fixed_prespecified_float_blend_and_keeps_integer_base(self):
        a,b=self.endpoints();r=make_state(a,b,'head_half')
        self.assertTrue(torch.equal(r['model.0.conv.weight'],a['model.0.conv.weight']))
        self.assertTrue(torch.equal(r['model.23.dfl.conv.weight'],a['model.23.dfl.conv.weight']))
        self.assertEqual(r['model.23.cv2.0.bn.running_mean'].item(),10.)
        self.assertEqual(r['model.23.cv2.0.bn.num_batches_tracked'].item(),7)

    def test_changed_fixed_state_dfl_or_invalid_contract_is_rejected(self):
        for key in ('model.0.conv.weight','model.23.dfl.conv.weight'):
            a,b=self.endpoints();b[key]+=1
            with self.subTest(key=key),self.assertRaises(ValueError):make_state(a,b,'head_half')
        a,b=self.endpoints()
        with self.assertRaises(ValueError):make_state(a,b,'unknown')
        with self.assertRaises(ValueError):make_state(a,{},'head_half')
        b['model.23.cv2.0.bn.weight']=torch.zeros(2)
        with self.assertRaises(ValueError):make_state(a,b,'head_half')

    def test_nonfinite_state_cannot_be_hidden_by_nonselected_swap(self):
        for spec in ('v26_parameters_v18_bn','v18_parameters_v26_bn','head_half'):
            a,b=self.endpoints();b['model.23.cv2.0.bn.running_mean'][0]=float('nan')
            with self.subTest(spec=spec),self.assertRaises(ValueError):make_state(a,b,spec)

if __name__=='__main__':unittest.main()

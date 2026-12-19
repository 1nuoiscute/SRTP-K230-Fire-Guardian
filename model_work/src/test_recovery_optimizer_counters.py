"""A legitimate no-gradient parameter does not update on every optimizer call."""
import unittest
import torch
from audit_fire_teacher_membership_v29 import validate_optimizer_counters

class RecoveryCounterTests(unittest.TestCase):
    def state(self):
        a=torch.nn.Parameter(torch.tensor(1.));b=torch.nn.Parameter(torch.tensor(2.))
        optimizer=torch.optim.AdamW([a,b],lr=.01)
        (a.square()+b.square()).backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
        a.square().backward();optimizer.step()
        return optimizer.state_dict()

    def test_actual_no_gradient_parameter_can_lag_global_calls(self):
        counters=validate_optimizer_counters(self.state(),2)
        self.assertEqual(sorted(counters.values()),[1,2])

    def test_counters_cannot_exceed_global_calls_or_move_backwards(self):
        state=self.state()
        with self.assertRaises(ValueError):validate_optimizer_counters(state,1)
        counters=validate_optimizer_counters(state,2)
        previous={k:v+1 for k,v in counters.items()}
        with self.assertRaises(ValueError):validate_optimizer_counters(state,2,previous)

    def test_nonfinite_optimizer_state_is_rejected(self):
        state=self.state();next(iter(state['state'].values()))['exp_avg'].fill_(float('nan'))
        with self.assertRaises(ValueError):validate_optimizer_counters(state,2)

if __name__=='__main__':unittest.main()

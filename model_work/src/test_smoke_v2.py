"""M7 regression checks without requiring any local weights or datasets."""
import unittest
import numpy as np
from dual_native_smoke import SmokeMotionGate
from smoke_v2_paths import Block
from smoke_v2_train import score


class M7Tests(unittest.TestCase):
    def test_switching_resolution_or_static_background_never_passes(self):
        gate = SmokeMotionGate()
        box = dict(x1=0,y1=0,x2=16,y2=16)
        a = np.zeros((16,16,3),np.uint8)
        self.assertEqual(gate.filter(a,[box]),[])
        self.assertEqual(gate.filter(a,[box]),[])
        self.assertEqual(gate.filter(a[:8]+100,[box]),[])

    def test_gate_advances_on_empty_frames_and_ignores_exterior(self):
        gate = SmokeMotionGate()
        a = np.zeros((32,64,3),np.uint8)
        box = dict(x1=0,y1=0,x2=20,y2=20)
        gate.filter(a,[])
        a[:,32:]=255
        self.assertFalse(gate.filter(a,[box]))
        a[:10,:10]=100
        self.assertEqual(gate.filter(a,[box]),[box])
        self.assertEqual(gate.filter(a,[box]),[])

    def test_blocklist_raw_and_board(self):
        block = Block([dict(h=["a","b"],p=[0,1<<63])])
        self.assertEqual(block.distance(dict(h=["b"],p=[65535,511])),0)
        self.assertEqual(block.distance(dict(h=["c"],p=[65535,511])),9)
        self.assertEqual(block.distance(dict(h=["d"],p=[65535,255])),8)

    def test_development_score_rewards_recall_and_clean_backgrounds(self):
        items = [dict(id=str(i),source="hard",gt_xyxy=[]) for i in range(20)]
        items.append(dict(id="pos",source="base",gt_xyxy=[[0,0,40,40]]))
        box = dict(x1=0,y1=0,x2=40,y2=40,score=.8)
        good = {"pos":[box]}
        self.assertGreater(score(items,good)["fitness"],score(items,{})["fitness"])
        self.assertGreater(score(items,good)["fitness"],score(items,{**good,"1":[box]})["fitness"])


if __name__ == "__main__":
    unittest.main()

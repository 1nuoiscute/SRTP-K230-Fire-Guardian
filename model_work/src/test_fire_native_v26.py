"""Cache-boundary regression tests for cross-run model comparisons."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from eval_fire_native_v26 import checked_cache,merge_baselines
from eval_fire_resolution_20261029 import sha

class NativeEvidenceTests(unittest.TestCase):
    def sample(self):
        boxes=dict(boxes=[dict(xyxy=[1,2,8,9],confidence=.5)],wall_ms=1)
        a=dict(id='v/1',kind='video',width=10,height=10,source_pixel_sha256='abc',
               predictions={n+'@640':copy.deepcopy(boxes) for n in ('v18_last','v24_last')})
        b=copy.deepcopy(a)
        b['predictions'].update({n+'@960':copy.deepcopy(boxes) for n in ('v18_last','v24_last')})
        return {'v/1':a},{'v/1':b}

    def test_join_preserves_control_and_does_not_mutate_caches(self):
        a,b=self.sample()
        before=copy.deepcopy(a)
        joined=merge_baselines(a,b)
        self.assertEqual(len(joined[0]['predictions']),4)
        self.assertEqual(a,before)

    def test_same_id_different_pixels_labels_or_geometry_is_rejected(self):
        for field,value in [('source_pixel_sha256','tampered'),('width',11),('gt',[[0,0,2,2]])]:
            a,b=self.sample()
            b['v/1'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):merge_baselines(a,b)

    def test_changed_shared_prediction_or_missing_sample_is_rejected(self):
        a,b=self.sample()
        b['v/1']['predictions']['v18_last@640']['boxes']=[]
        with self.assertRaises(ValueError):merge_baselines(a,b)
        with self.assertRaises(ValueError):merge_baselines(a,{})

    def make_cache(self,folder,rows):
        (folder/'plan.json').write_text('{}',encoding='utf8')
        (folder/'predictions.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf8')
        (folder/'comparison_complete.json').write_text(json.dumps(dict(
            plan_sha256=sha(folder/'plan.json'),predictions_sha256=sha(folder/'predictions.jsonl'))),encoding='utf8')

    def test_hashed_but_duplicate_inventory_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            self.make_cache(folder,[{'id':str(i)} for i in range(1304)]+[{'id':'0'}])
            with self.assertRaises(ValueError):checked_cache(folder)

    def test_summary_pin_and_plan_prediction_tampering_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            rows=[{'id':str(i)} for i in range(1305)]
            self.make_cache(folder,rows)
            summary=sha(folder/'comparison_complete.json')
            self.assertEqual(len(checked_cache(folder,expected_summary=summary)[1]),1305)
            with self.assertRaises(ValueError):checked_cache(folder,expected_summary='wrong')
            (folder/'plan.json').write_text('{"changed":true}',encoding='utf8')
            with self.assertRaises(ValueError):checked_cache(folder)
            self.make_cache(folder,rows)
            with (folder/'predictions.jsonl').open('a',encoding='utf8') as f:f.write('{}\n')
            with self.assertRaises(ValueError):checked_cache(folder)

if __name__=='__main__':unittest.main()

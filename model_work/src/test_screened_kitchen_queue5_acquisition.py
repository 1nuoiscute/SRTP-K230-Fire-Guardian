import io
import unittest
from acquire_screened_kitchen_queue5_20261117 import assert_eligible,bounded_read

class AcquisitionBoundaryTests(unittest.TestCase):
    def test_held_sources_fail_closed(self):
        for status,keys in [('held_related_protected_author',[]),('held_attribution_manual_review',[]),('unmatched_author_metadata_pending_visual_review',['wikimedia-user:reserved'])]:
            with self.assertRaises(ValueError):assert_eligible(dict(status=status,matched_protected_author_keys=keys,author_identity_keys=['display:a']))
        assert_eligible(dict(status='related_known_author_pending_scene_review',matched_protected_author_keys=[],author_identity_keys=['display:a']))
    def test_payload_limit_is_enforced_while_reading(self):
        self.assertEqual(bounded_read(io.BytesIO(b'abcd'),4),b'abcd')
        with self.assertRaises(ValueError):bounded_read(io.BytesIO(b'abcde'),4)
if __name__=='__main__':unittest.main()

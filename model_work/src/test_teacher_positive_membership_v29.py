"""Regression coverage for stale legacy flags versus actual teacher training identity."""
import copy
import tempfile
import unittest
from pathlib import Path
from data_integrity import sha256
from teacher_positive_membership_v29 import select_teacher_positives

class TeacherMembershipTests(unittest.TestCase):
    def fixture(self,folder):
        labels=folder/'labels/train';labels.mkdir(parents=True)
        rows=[]
        specs=[('known_blue','blue','0 .5 .5 .2 .2\n'),('changed_label','same','0 .4 .4 .2 .2\n'),
               ('changed_image','new_pixels','0 .5 .5 .2 .2\n'),('empty','empty','')]
        for name,pixels,label in specs:
            path=labels/(name+'.txt');path.write_text(label,encoding='utf8')
            rows.append(dict(image=name+'.jpg',sha256=pixels,label_sha256=sha256(path),teacher_preserve=False,label_revised=True,origin='commons_reviewed_blue'))
        teacher=[copy.deepcopy(rows[0]),dict(rows[1],label_sha256='previous_label'),dict(rows[2],sha256='old_pixels'),copy.deepcopy(rows[3])]
        return rows,teacher

    def test_known_revised_blue_is_retained_even_when_old_flags_exclude_it(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);rows,teacher=self.fixture(folder)
            chosen=select_teacher_positives(folder,rows,teacher)
            self.assertEqual([r['image'] for r in chosen],['known_blue.jpg'])
            self.assertFalse(chosen[0]['teacher_preserve'])

    def test_same_filename_or_one_matching_digest_is_insufficient(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);rows,teacher=self.fixture(folder)
            self.assertEqual(select_teacher_positives(folder,rows[1:3],teacher),[])

    def test_current_label_tamper_and_duplicate_membership_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);rows,teacher=self.fixture(folder)
            (folder/'labels/train/known_blue.txt').write_text('0 .2 .2 .1 .1\n',encoding='utf8')
            with self.assertRaises(ValueError):select_teacher_positives(folder,rows,teacher)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);rows,teacher=self.fixture(folder)
            with self.assertRaises(ValueError):select_teacher_positives(folder,[rows[0],rows[0]],teacher)

    def test_empty_teacher_member_never_enters_positive_retention(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);rows,teacher=self.fixture(folder)
            self.assertEqual(select_teacher_positives(folder,[rows[-1]],teacher),[])

if __name__=='__main__':unittest.main()

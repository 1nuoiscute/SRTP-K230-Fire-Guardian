import io,stat,unittest,zipfile,json,tempfile,hashlib
from pathlib import Path
import yaml
from inventory_gc_kitchen_v6_archive import checked_members,classify,inspect,CLASSES

class ArchiveIntakeTests(unittest.TestCase):
 def archive(self,name,symlink=False):
  data=io.BytesIO()
  with zipfile.ZipFile(data,'w') as z:
   i=zipfile.ZipInfo(name)
   if symlink:i.external_attr=(stat.S_IFLNK|0o777)<<16
   z.writestr(i,b'data')
  raw=data.getvalue()
  if chr(92) in name:raw=raw.replace(name.replace(chr(92),'/').encode(),name.encode())
  return zipfile.ZipFile(io.BytesIO(raw))
 def test_paths_and_symlinks_rejected(self):
  for name in ('../escape','C:/escape','train/images/a:stream.jpg','train\\images\\a.jpg','/root','train/CON.txt','train/foo. '):
   with self.subTest(name=name),self.archive(name) as z,self.assertRaises(ValueError):checked_members(z,dict(max_members=10,max_extracted_bytes=100))
  with self.archive('train/link',True) as z,self.assertRaises(ValueError):checked_members(z,dict(max_members=10,max_extracted_bytes=100))
 def test_member_and_expansion_limits(self):
  with self.archive('train/images/a.jpg') as z:
   with self.assertRaises(ValueError):checked_members(z,dict(max_members=0,max_extracted_bytes=100))
   with self.assertRaises(ValueError):checked_members(z,dict(max_members=10,max_extracted_bytes=3))
 def test_renamed_old_test_image_stays_held(self):
  old=[dict(filename_source_key='old',image_sha256='same',split='test')]
  self.assertEqual(classify('new','same',old)['status'],'held_old_valid_test_identity')
 def test_changed_pixels_same_old_validation_prefix_stays_held(self):
  old=[dict(filename_source_key='old',image_sha256='before',split='valid')]
  self.assertEqual(classify('old','after',old)['status'],'held_old_valid_test_identity')
 def test_unmatched_source_not_automatically_approved(self):
  self.assertEqual(classify('new','new',[])['status'],'candidate_unknown_source_pending_alias_pixel_scene_review')
class IntakeIntegrationTests(unittest.TestCase):
 def test_old_test_identity_propagates_to_renamed_augmented_group(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);old=root/'old.json';archive=root/'v6.zip';plan=root/'plan.json';out=root/'out'
   payload=b'old-test-image';old.write_text(json.dumps([dict(filename_source_key='original_test',image_sha256=hashlib.sha256(payload).hexdigest(),split='test')]),encoding='utf8')
   plan.write_text(json.dumps(dict(old_identity=str(old),old_identity_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),max_archive_bytes=100000,max_extracted_bytes=100000,max_members=20)),encoding='utf8')
   with zipfile.ZipFile(archive,'w') as z:
    z.writestr('data.yaml',yaml.safe_dump(dict(nc=4,names=CLASSES,roboflow=dict(version=6,project='gc_kitchen_annotation'))))
    z.writestr('train/images/renamed.rf.aaa.jpg',payload);z.writestr('train/labels/renamed.rf.aaa.txt','1 0.5 0.5 0.2 0.2')
    z.writestr('train/images/renamed.rf.bbb.jpg',b'augmented pixels');z.writestr('train/labels/renamed.rf.bbb.txt','0 0.5 0.5 0.2 0.2')
   summary=inspect(archive,plan,out)
   self.assertEqual(summary['status_counts'],{'held_old_valid_test_identity':2})
   self.assertEqual(summary['raw_boxes_by_class'],{'flame-under-pot':1,'flame-reflection':1})
   self.assertEqual(summary['images_decoded'],0);self.assertEqual(summary['training_admissions'],0)
   self.assertFalse(list(out.rglob('*.jpg')))

if __name__=='__main__':unittest.main()

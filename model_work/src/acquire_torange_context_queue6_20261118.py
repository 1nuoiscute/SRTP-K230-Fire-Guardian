"""Acquire two explicit original tOrange photographs, never enhanced variants or training data."""
import argparse,io,json,time,urllib.request
from pathlib import Path
from urllib.parse import urlsplit
from PIL import Image
from data_integrity import sha256
from acquire_screened_kitchen_queue5_20261117 import bounded_read

def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 if a.out.exists():raise ValueError('Existing acquisition attempt')
 p=json.loads(a.plan.read_text(encoding='utf8'));frozen=dict(p['input_sha256']);frozen[str(a.plan.resolve())]=sha256(a.plan);frozen[str(Path(__file__).resolve())]=sha256(Path(__file__))
 if len(p['rows'])!=2 or p['max_images']!=2:raise ValueError('Wrong frozen scope')
 for name,h in frozen.items():
  if sha256(Path(name))!=h:raise ValueError('Source metadata changed')
 for row in p['rows']:
  u=urlsplit(row['download_url'])
  if u.scheme!='https' or u.hostname!='torange.biz' or '/HD/' not in u.path or 'ai' in u.path.lower():raise ValueError('Non-original path')
  if row['protected_author_display_matches'] or row['role']!='pending_visual_review_only':raise ValueError('Wrong role')
 a.out.mkdir(parents=True);(a.out/'review').mkdir();save(a.out/'launch.json',dict(input_sha256=frozen,attribution=p['attribution']))
 (a.out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes());(a.out/'plan_snapshot.json').write_bytes(a.plan.read_bytes());rows=[];total=0
 try:
  for row in p['rows']:
   time.sleep(p['request_interval_seconds']);request=urllib.request.Request(row['download_url'],headers={'User-Agent':'SRTP-source-review/1.0 (educational research)'})
   with urllib.request.urlopen(request,timeout=30) as stream:
    if urlsplit(stream.url).hostname!='torange.biz':raise ValueError('Unexpected redirect')
    payload=bounded_read(stream,min(p['max_bytes_per_image'],p['max_total_bytes']-total))
   with Image.open(io.BytesIO(payload)) as im:
    if im.format!='JPEG' or im.width*im.height>p['max_pixels_per_image']:raise ValueError('Unexpected original dimensions/type')
    im.load();width,height=im.size;exif=dict(im.getexif());preview=im.copy();preview.thumbnail((1400,1100));preview.save(a.out/'review'/row['file'],quality=93)
   file=a.out/row['file'];file.write_bytes(payload);total+=len(payload)
   rows.append(dict(row,sha256=sha256(file),width=width,height=height,bytes=len(payload),exif_camera={str(k):str(v) for k,v in exif.items() if k in (271,272,306,36867)},status='downloaded_pending_visual_review'))
   save(a.out/'manifest.json',rows)
  for name,h in frozen.items():
   if sha256(Path(name))!=h:raise ValueError('Input changed')
  save(a.out/'acquisition_complete.json',dict(rows=rows,total_bytes=total,images_acquired=len(rows),labels_created=0,model_predictions=0,training_admissions=0,protected_media_accessed=False))
 except Exception as error:save(a.out/'acquisition_failed.json',dict(error=f'{type(error).__name__}: {error}',completed_rows=rows));raise
 print(json.dumps([dict(file=r['file'],width=r['width'],height=r['height'],bytes=r['bytes']) for r in rows]))
if __name__=='__main__':main()

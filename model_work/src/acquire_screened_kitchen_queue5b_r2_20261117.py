"""Acquire explicitly screened Commons works into a new pending-review queue only."""
import argparse
import hashlib
import io
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from PIL import Image
from data_integrity import sha256
from fetch_kitchen_context_queue import query, clean
from queue5b_license_metadata import license_allowed
from screen_kitchen_source_author_aliases import author_keys

ELIGIBLE={'related_known_author_pending_scene_review','unmatched_author_metadata_pending_visual_review'}

def read(path):return json.loads(path.read_text(encoding='utf8'))
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def assert_eligible(row):
    if row['status'] not in ELIGIBLE or row['matched_protected_author_keys'] or not row['author_identity_keys']:
        raise ValueError('Held, unknown or protected author cannot be acquired')

def bounded_read(stream,limit):
    payload=stream.read(limit+1)
    if len(payload)>limit:raise ValueError('Download exceeds frozen byte limit')
    return payload

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();plan=read(a.plan);folder=Path(plan['discovery']);screen=read(folder/'license_screening_complete.json')
    if a.out.exists():raise ValueError('Refusing overwrite')
    if plan['stage']!='pending_review_only' or len(plan['titles'])!=len(set(plan['titles'])):raise ValueError('Invalid scope')
    if len(plan['titles'])>plan['max_images']:raise ValueError('Too many images')
    frozen={str(a.plan.resolve()):sha256(a.plan),str(Path(__file__).resolve()):sha256(Path(__file__))}
    for path,digest in plan['frozen_inputs'].items():
        if sha256(Path(path))!=digest:raise ValueError('Frozen screening input changed')
        frozen[path]=digest
    launch=read(folder/'launch.json')
    for path,digest in launch['input_sha256'].items():
        if sha256(Path(path))!=digest:raise ValueError('Original source registry changed')
        frozen[path]=digest
    discovery=read(folder/'discovery_complete.json')
    if sha256(folder/'discovery_complete.json')!=screen['discovery_sha256']:raise ValueError('Unbound author screening')
    for item in discovery['api_requests']:
        path=folder/'metadata'/item['file']
        if sha256(path)!=item['sha256']:raise ValueError('Saved metadata changed')
        frozen[str(path.resolve())]=item['sha256']
    by_title={r['title']:r for r in screen['rows']};prior={r['title']:r for r in discovery['rows']}
    for title in plan['titles']:assert_eligible(by_title[title])
    for module in ('fetch_kitchen_context_queue.py','screen_kitchen_source_author_aliases.py','data_integrity.py','queue5b_license_metadata.py'):
        path=Path(__file__).with_name(module);frozen[str(path.resolve())]=sha256(path)
    a.out.mkdir(parents=True);(a.out/'metadata').mkdir();(a.out/'review').mkdir()
    save(a.out/'launch.json',dict(input_sha256=frozen,started_utc=datetime.now(timezone.utc).isoformat(),role='pending_review_only'))
    (a.out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes());save(a.out/'plan_snapshot.json',plan)
    rows=[];total=0
    try:
        for i,title in enumerate(plan['titles']):
            raw,response=query([title],plan['download_width']);file=a.out/'metadata'/f'candidate_{i:02d}.json';file.write_bytes(raw)
            pages=list(response['query']['pages'].values())
            if len(pages)!=1 or pages[0]['title']!=title:raise ValueError('Canonical source changed')
            info=pages[0]['imageinfo'][0];ext=info['extmetadata'];value=lambda k:clean(ext.get(k,{}).get('value',''))
            if info['sha1']!=prior[title]['original_sha1']:raise ValueError('Original work changed')
            if author_keys(ext.get('Artist',{}).get('value',''))!=set(by_title[title]['author_identity_keys']):raise ValueError('Author identity changed')
            if not license_allowed(value('LicenseShortName'),value('LicenseUrl')) or info['mime']!='image/jpeg':raise ValueError('License or type changed')
            url=info.get('thumburl',info['url']);host=urlsplit(url).hostname
            if urlsplit(url).scheme!='https' or host not in ('upload.wikimedia.org','thumb.wikimedia.org'):raise ValueError('Unexpected image host')
            limit=min(plan['max_bytes_per_image'],plan['max_total_bytes']-total)
            time.sleep(15)
            request=urllib.request.Request(url,headers={'User-Agent':'SRTP-kitchen-source-review/1.0 (educational research)'})
            with urllib.request.urlopen(request,timeout=30) as stream:payload=bounded_read(stream,limit)
            with Image.open(io.BytesIO(payload)) as im:
                if im.format!='JPEG' or max(im.size)>plan['max_download_side'] or im.width*im.height>plan['max_pixels_per_image']:raise ValueError('Unexpected image dimensions/type')
                im.load();width,height=im.size;pixels=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
                preview=im.copy();preview.thumbnail((1400,1100));preview.save(a.out/'review'/f'context5b_{i:02d}.jpg',quality=92)
            name=f'context5b_{i:02d}.jpg';(a.out/name).write_bytes(payload);total+=len(payload)
            rows.append(dict(file=name,title=title,source_page=by_title[title]['source_page'],author=value('Artist'),
                author_screen_status=by_title[title]['status'],license=value('LicenseShortName'),license_url=value('LicenseUrl'),
                description=value('ImageDescription'),capture_date=value('DateTimeOriginal'),credit=value('Credit'),
                original_sha1=info['sha1'],original_url=info['url'],download_url=url,sha256=sha256(a.out/name),
                rgb_sha256=pixels,width=width,height=height,bytes=len(payload),metadata_sha256=sha256(file),
                status='pending_visual_and_role_review',training_admitted=False,independent_test=False))
            save(a.out/'manifest.json',rows)
        for path,digest in frozen.items():
            if sha256(Path(path))!=digest:raise ValueError('Frozen input changed during acquisition')
        save(a.out/'acquisition_complete.json',dict(rows=rows,images_downloaded=len(rows),bytes_downloaded=total,
            training_admissions=0,labels_created=0,model_predictions=0,protected_images_downloaded=0,
            independent_test=False,completed_utc=datetime.now(timezone.utc).isoformat()))
    except Exception as error:
        save(a.out/'acquisition_failed.json',dict(error=f'{type(error).__name__}: {error}',completed_rows=rows));raise
    print(json.dumps([dict(file=r['file'],width=r['width'],height=r['height'],bytes=r['bytes']) for r in rows]))

if __name__=='__main__':main()

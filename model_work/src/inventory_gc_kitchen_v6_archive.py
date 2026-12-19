"""Inventory a YOLO gc_kitchen v6 ZIP without extracting images or admitting TRAIN."""
import argparse
import hashlib
import json
import math
import stat
import unicodedata
import zipfile
from collections import Counter,defaultdict
from pathlib import Path,PurePosixPath
import yaml
from data_integrity import sha256

SPLITS={'train','valid','test'}
CLASSES=['flame-reflection','flame-under-pot','gas-stove-flame','no-flame']

def checked_members(z,limits):
    items=z.infolist()
    if len(items)>limits['max_members']:raise ValueError('Member count limit')
    total=0;seen=set()
    for item in items:
        name=item.orig_filename;parts=name.rstrip('/').split('/')
        reserved={'CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),*(f'LPT{i}' for i in range(1,10))}
        if not name or chr(92) in name or name.startswith('/') or not parts or any(p in ('','.','..') or p.endswith((' ','.')) or any(ord(c)<32 or c in '<>:"|?*' for c in p) or p.split('.')[0].upper() in reserved for p in parts):raise ValueError('Unsafe archive member')
        key=unicodedata.normalize('NFC',name.rstrip('/')).casefold()
        if key in seen:raise ValueError('Colliding archive member')
        seen.add(key)
        if stat.S_ISLNK(item.external_attr>>16):raise ValueError('Archive symlink')
        total+=item.file_size
        if total>limits['max_extracted_bytes']:raise ValueError('Expanded byte limit')
        if item.flag_bits&1:raise ValueError('Encrypted archive member')
    return [i for i in items if not i.is_dir()]

def stream_sha(z,item):
    h=hashlib.sha256();count=0
    with z.open(item) as stream:
        while True:
            block=stream.read(1024*1024)
            if not block:break
            count+=len(block)
            if count>item.file_size:raise ValueError('Expanded member size changed')
            h.update(block)
    if count!=item.file_size:raise ValueError('Truncated member')
    return h.hexdigest()

def classify(key,digest,old):
    matches=[r for r in old if r['filename_source_key']==key or r['image_sha256']==digest]
    splits=sorted({r['split'] for r in matches})
    return dict(prior_splits=splits,status='held_old_valid_test_identity' if set(splits)&{'valid','test'} else 'prior_train_source_not_new' if splits else 'candidate_unknown_source_pending_alias_pixel_scene_review',identity_match_by_byte=any(r['image_sha256']==digest for r in matches),identity_match_by_prefix=any(r['filename_source_key']==key for r in matches))

def inspect(archive,protocol,out):
    if out.exists():raise ValueError('Refusing overwrite')
    p=json.loads(protocol.read_text(encoding='utf8'));old_path=Path(p['old_identity'])
    if sha256(old_path)!=p['old_identity_sha256']:raise ValueError('Old identity freeze changed')
    old=json.loads(old_path.read_text(encoding='utf8'))
    if archive.stat().st_size>p['max_archive_bytes']:raise ValueError('Archive byte limit')
    archive_sha=sha256(archive);rows=[];classes=Counter();files_per_split=Counter();protected=set()
    for name in ('kitchen_context_queue3_review_20261003.json','kitchen_context_queue4_review_20261003.json'):
        for r in json.loads((Path(__file__).resolve().parents[2]/'docs'/name).read_text(encoding='utf8'))['rows']:
            if r['role']!='development':protected.add(r['sha256'])
    with zipfile.ZipFile(archive) as z:
        items=checked_members(z,p);by={i.filename:i for i in items}
        configs=[i for i in items if i.filename=='data.yaml']
        if len(configs)!=1 or configs[0].file_size>100000:raise ValueError('Expected root YOLO data.yaml')
        meta=yaml.safe_load(z.read(configs[0]));names=meta.get('names')
        if isinstance(names,dict):names=[names[k] for k in sorted(names)]
        if names!=CLASSES or meta.get('nc')!=4 or meta.get('roboflow',{}).get('version')!=6 or meta['roboflow'].get('project')!='gc_kitchen_annotation':raise ValueError('Wrong project/version/classes')
        labels=set();used=set()
        for item in items:
            parts=PurePosixPath(item.filename).parts
            if len(parts)!=3 or parts[0] not in SPLITS:continue
            split,kind,name=parts
            if kind=='labels' and name.endswith('.txt'):labels.add(item.filename)
            if kind!='images':continue
            if Path(name).suffix.lower() not in ('.jpg','.jpeg','.png'):raise ValueError('Unexpected image type')
            label=f'{split}/labels/{Path(name).stem}.txt'
            if label not in by or by[label].file_size>1000000:raise ValueError('Missing or oversized label')
            counts=Counter()
            for line in z.read(by[label]).decode('utf-8-sig').splitlines():
                if not line.strip():continue
                values=line.split()
                if len(values)!=5:raise ValueError('Malformed label')
                c=int(values[0]);x,y,w,h=map(float,values[1:])
                if c not in range(4) or not all(math.isfinite(v) and 0<=v<=1 for v in (x,y,w,h)) or w<=0 or h<=0:raise ValueError('Invalid raw label')
                counts[CLASSES[c]]+=1;classes[CLASSES[c]]+=1
            digest=stream_sha(z,item);key=Path(name).stem.split('.rf.',1)[0];status=classify(key,digest,old)
            if digest in protected:status['status']='held_protected_image_identity'
            rows.append(dict(member=item.filename,sha256=digest,filename_source_key=key,export_split=split,label_sha256=stream_sha(z,by[label]),raw_box_counts=dict(counts),**status));used.add(label);files_per_split[split]+=1
        if not rows or labels!=used:raise ValueError('Empty export or orphan labels')
    if sha256(archive)!=archive_sha or sha256(old_path)!=p['old_identity_sha256']:raise ValueError('Input changed')
    grouped=defaultdict(list)
    for r in rows:grouped[r['filename_source_key']].append(r)
    for members in grouped.values():
        inherited=sorted({s for r in members for s in r['prior_splits']})
        protect=any(r['status']=='held_protected_image_identity' for r in members)
        for r in members:
            r['group_prior_splits']=inherited
            if protect:r['status']='held_protected_image_identity'
            elif set(inherited)&{'valid','test'}:r['status']='held_old_valid_test_identity'
            elif inherited:r['status']='prior_train_source_not_new'
    out.mkdir(parents=True)
    (out/'inventory.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    summary=dict(archive_sha256=archive_sha,protocol_sha256=sha256(protocol),old_identity_sha256=p['old_identity_sha256'],images=len(rows),by_split=dict(files_per_split),filename_groups=len(grouped),status_counts=dict(Counter(r['status'] for r in rows)),raw_boxes_by_class=dict(classes),inventory_sha256=sha256(out/'inventory.json'),images_decoded=0,images_extracted=0,labels_modified=0,training_admissions=0,independent_kitchens=None,limits='Prefix and exact-byte triage only; unmatched is not novel or approved. Original split roles override new export split. No inference or TRAIN write.')
    (out/'intake_complete.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8');return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','protocol','out'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();print(json.dumps(inspect(args.archive,args.protocol,args.out),indent=2))

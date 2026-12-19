"""Recompute approved-TRAIN geometry/duplicates and bind the completed visual audit."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from collections import Counter, defaultdict
from data_integrity import sha256
from source_exposure import commons_source_key

ROOT=Path(__file__).resolve().parents[2]
DATA=Path('D:/SRTP_Datasets/fire_kitchen_source_v20_20261003')


def read(p):return json.loads(p.read_text(encoding='utf8'))


def main():
    import cv2
    import numpy as np
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--folder',type=Path,required=True)
    args=parser.parse_args();folder=args.folder
    plan=read(folder/'plan.json');inventory=read(folder/'inventory_complete.json');visual=read(folder/'visual_review_complete.json')
    if inventory['plan_sha256']!=sha256(folder/'plan.json') or visual['plan_sha256']!=sha256(folder/'plan.json') or visual['inventory_sha256']!=sha256(folder/'inventory_complete.json'):
        raise ValueError('Audit stage identities differ')
    for path,digest in plan['input_sha256'].items():
        if sha256(Path(path))!=digest:raise ValueError('Frozen original changed: '+path)
    source=read(DATA/'build_manifest.json');original={r['image']:r for r in source['lineage']}
    rows=inventory['rows']
    if len(rows)!=1445 or len({r['image'] for r in rows})!=1445 or sum(r['weight'] for r in rows)!=2409:
        raise ValueError('TRAIN inventory differs')
    pixels=defaultdict(list);bytes_map=defaultdict(list);residuals=[];metadata_mismatches=[]
    for row in rows:
        raw=original[row['image']];image=DATA/'images/train'/row['image'];label=DATA/'labels/train'/(image.stem+'.txt')
        if sha256(image)!=row['sha256'] or sha256(label)!=row['label_sha256'] or (row['sha256'],row['label_sha256'])!=(raw['sha256'],raw['label_sha256']):
            raise ValueError('TRAIN identity differs')
        im=cv2.imread(str(image));h,w=im.shape[:2]
        if (row['width'],row['height'])!=(w,h):raise ValueError('Decoded geometry differs')
        boxes=[];small=0;sides=[]
        for index,line in enumerate(label.read_text(encoding='utf8').splitlines(),1):
            if not line.strip():continue
            cls,x,y,bw,bh=map(float,line.split())
            if cls!=0 or not all(math.isfinite(v) for v in (x,y,bw,bh)):raise ValueError('Invalid single-class raw label')
            box=[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h];boxes.append(box)
            side=min(bw*w,bh*h)*640/max(w,h);sides.append(side);small+=side<12
            overflow=max(-box[0],-box[1],box[2]-w,box[3]-h,0.)
            if overflow>0:residuals.append(dict(image=row['image'],box_index=index,pixels=overflow))
            if overflow>.001:raise ValueError('Substantive out-of-bounds label')
        if row['box_count']!=len(boxes) or row['boxes_min_side_below12_at640']!=small or any(abs(a-b)>1e-8 for l,r in zip(boxes,row['boxes_xyxy']) for a,b in zip(l,r)):
            raise ValueError('Box geometry/scale counts differ')
        if sides and not math.isclose(min(sides),row['min_side_640'],abs_tol=1e-8):raise ValueError('Target scale differs')
        expected=raw.get('boxes_xyxy',raw.get('expected_boxes_xyxy'))
        if expected is not None and (len(expected)!=len(boxes) or any(abs(a-b)>.01 for l,r in zip(expected,boxes) for a,b in zip(l,r))):metadata_mismatches.append(row['image'])
        pixels[(w,h,hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest())].append(row['image']);bytes_map[row['sha256']].append(row['image'])
    if metadata_mismatches!=inventory['metadata_box_mismatches'] or residuals!=inventory['boundary_serialization_residuals']:raise ValueError('Residual/metadata counts differ')
    if [v for v in pixels.values() if len(v)>1]!=inventory['exact_pixel_duplicate_groups'] or [v for v in bytes_map.values() if len(v)>1]!=inventory['exact_byte_duplicate_groups']:
        raise ValueError('Exact duplicate inventory differs')
    selected=[r['image'] for r in plan['selected']]
    if len(selected)!=121 or [r['image'] for r in visual['images']]!=selected or [r['index'] for r in visual['images']]!=list(range(1,122)):
        raise ValueError('Fixed visual review selection differs')
    if visual['actually_viewed_sheets']!=inventory['sheets'] or len(inventory['sheets'])!=21:
        raise ValueError('Visual sheet identity differs')
    flattened=[]
    for sheet in inventory['sheets']:
        if sha256(folder/sheet['file'])!=sheet['sha256']:raise ValueError('Viewed sheet changed')
        flattened.extend(sheet['images'])
    if flattened!=selected:raise ValueError('Sheet selection differs')
    for r in visual['images']:
        raw=original[r['image']]
        if r['image_sha256']!=raw['sha256'] or r['label_sha256']!=raw['label_sha256'] or r['label_revision_proposed']:
            raise ValueError('Visual annotation identity or no-relabel scope differs')
    qrows=[]
    for name in ('kitchen_context_queue3_review_20261003.json','kitchen_context_queue4_review_20261003.json'):
        qrows.extend(read(ROOT/'docs'/name)['rows'])
    forbidden=[r for r in qrows if r['role']!='development']
    for row in original.values():
        for r in forbidden:
            same_author=bool(row.get('author')) and row['author'].strip().casefold()==r['author'].strip().casefold()
            same_work=bool(row.get('source_page')) and commons_source_key(row['source_page'])==commons_source_key(r['source_page'])
            if row['sha256']==r['sha256'] or same_work or same_author or row['source_group']==r['source_group'] or (row.get('original_sha1') and row['original_sha1']==r.get('original_sha1')):
                raise ValueError('Reserved/held metadata relationship present in TRAIN')
    result=dict(inventory_sha256=sha256(folder/'inventory_complete.json'),visual_review_sha256=sha256(folder/'visual_review_complete.json'),
        approved_train_images_verified=1445,weighted_uses_verified=2409,positive_images=sum(r['box_count']>0 for r in rows),
        boxes=sum(r['box_count'] for r in rows),reviewed_images=121,reviewed_pages=21,
        frozen_dependencies_verified=len(plan['input_sha256']),boundary_rounding_residuals=len(residuals),max_boundary_residual_pixels=max(r['pixels'] for r in residuals),
        metadata_box_mismatches=metadata_mismatches,exact_byte_duplicate_groups=len([v for v in bytes_map.values() if len(v)>1]),exact_pixel_duplicate_groups=len([v for v in pixels.values() if len(v)>1]),
        forbidden_roles_checked_by_metadata=True,forbidden_role_images_decoded=False,labels_modified=False,training_started=False,
        independent_kitchens_count=None,independent_events_count=None)
    target=folder/'independent_recheck.json'
    if target.exists():raise ValueError('Existing audit')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

"""Inventory approved TRAIN, render fixed target-domain labels, and protect reserved roles."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

from data_integrity import sha256,validate_yolo
from train_fire_teacher_membership_v29 import DATA, DATA_SHA, ROOT, verify_data
from source_exposure import commons_source_key


def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def family(row):
    name=row['image']
    if row['origin']=='legacy_train':
        if name.startswith('kitchen_stove_fire__'):return 'legacy_kitchen'
        if name.startswith('ks_flame__') and (row.get('label_revised') or row.get('visible_flame_train_revision')):return 'legacy_ks_revision'
        return None
    return 'crop_negative' if row['origin'] in ('food_hard_negative_crop','sticker_hard_negative_crop') else row['origin']


def decode_boxes(text,width,height):
    validate_yolo(text);boxes=[]
    for line in text.splitlines():
        if not line.strip():continue
        cls,x,y,w,h=map(float,line.split())
        if cls!=0:raise ValueError('Expected current single fire class')
        boxes.append([(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height])
    return boxes


def boundary_overflow(box,width,height):
    a,b,c,d=box
    return max(-a,-b,c-width,d-height,0.)


def min_side_640(box,width,height):
    a,b,c,d=box
    return min(c-a,d-b)*640/max(width,height)


def role_matches(row,review_rows):
    source=commons_source_key(row['source_page']) if row.get('source_page') else None
    hits=[]
    for candidate in review_rows:
        key=commons_source_key(candidate['source_page']) if candidate.get('source_page') else None
        if candidate['sha256']==row['sha256'] or (source is not None and source==key) or row.get('source_group')==candidate.get('source_group') or (row.get('original_sha1') and row['original_sha1']==candidate.get('original_sha1')):
            hits.append(candidate)
    return hits


def card(im,item,index):
    import cv2
    import numpy as np
    tile=np.full((560,480,3),24,np.uint8)
    cv2.putText(tile,f'{index:03d} {item["family"]}',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.46,(240,240,240),1)
    cv2.putText(tile,item['image'][:62],(8,40),cv2.FONT_HERSHEY_SIMPLEX,.28,(220,220,220),1)
    cv2.putText(tile,f'labels={len(item["boxes_xyxy"])} weight={item["weight"]} min640={item["min_side_640"]:.1f}' if item['min_side_640'] is not None else f'empty fire label; weight={item["weight"]}',(8,58),cv2.FONT_HERSHEY_SIMPLEX,.35,(220,220,220),1)
    h,w=im.shape[:2]
    def put(image,box,x,y,bw,bh):
        ih,iw=image.shape[:2];scale=min(bw/iw,bh/ih);nw,nh=round(iw*scale),round(ih*scale)
        x+=(bw-nw)//2;y+=(bh-nh)//2
        tile[y:y+nh,x:x+nw]=cv2.resize(image,(nw,nh))
        for a,b,c,d in box:
            cv2.rectangle(tile,(round(x+a*scale),round(y+b*scale)),(round(x+c*scale),round(y+d*scale)),(0,255,80),1)
    boxes=item['boxes_xyxy']
    if boxes:
        put(im,boxes,5,68,470,282)
        x1=min(b[0] for b in boxes);y1=min(b[1] for b in boxes);x2=max(b[2] for b in boxes);y2=max(b[3] for b in boxes)
        margin=max(24,.3*max(x2-x1,y2-y1));a=max(0,int(x1-margin));b=max(0,int(y1-margin));c=min(w,int(x2+margin+1));d=min(h,int(y2+margin+1))
        cv2.putText(tile,'label-union context crop (not full scene)',(8,371),cv2.FONT_HERSHEY_SIMPLEX,.35,(200,200,200),1)
        put(im[b:d,a:c],[[x-a,y-b,z-a,t-b] for x,y,z,t in boxes],5,380,470,174)
    else:put(im,[],5,68,470,486)
    return tile


def main():
    import cv2
    import numpy as np
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise ValueError('Existing audit output')
    if sha256(DATA/'build_manifest.json')!=DATA_SHA:raise ValueError('Current TRAIN identity changed')
    m=read(DATA/'build_manifest.json');frozen=verify_data()
    review_files=[ROOT/'docs/kitchen_context_queue3_review_20261003.json',ROOT/'docs/kitchen_context_queue4_review_20261003.json',ROOT/'docs/blue_source_queue2_review_20260930.json']
    role_rows=[]
    for p in review_files[:2]:role_rows.extend(read(p)['rows'])
    for row in m['lineage']:
        if any(r['role']!='development' for r in role_matches(row,role_rows)):
            raise ValueError('Held/reserved metadata matches approved TRAIN')
    selected=[r for r in m['lineage'] if family(r)]
    order={k:i for i,k in enumerate(['legacy_kitchen','legacy_ks_revision','reviewed_flame','reviewed_old_video','commons_reviewed_blue','reviewed_commons_queue','crop_negative'])}
    selected.sort(key=lambda r:(order[family(r)],r['image']))
    if len(selected)!=121 or Counter(family(r) for r in selected)!=dict(legacy_kitchen=44,legacy_ks_revision=8,reviewed_flame=10,reviewed_old_video=24,commons_reviewed_blue=10,reviewed_commons_queue=14,crop_negative=11):
        raise ValueError('Fixed visual inventory differs')
    for p in [*review_files,ROOT/'model_work/docs/FIRE_TRAIN_SCENE_COVERAGE_PROTOCOL_20261117.md',Path(__file__)]:frozen[str(p)]=sha256(p)
    args.out.mkdir(parents=True);(args.out/'sheets').mkdir()
    write(args.out/'plan.json',dict(role=__doc__,selected=[dict(image=r['image'],sha256=r['sha256'],label_sha256=r['label_sha256'],family=family(r)) for r in selected],
        input_sha256=frozen,approved_train_only=True,predictions_shown=False,labels_modified=False,
        reserved_images_decoded=False,started_utc=datetime.now(timezone.utc).isoformat()))
    (args.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    selected_names={r['image'] for r in selected};selected_pixels={};inventory=[];pixel_groups=defaultdict(list);byte_groups=defaultdict(list)
    metadata_mismatches=[];boundary_residuals=[];grouping=defaultdict(list)
    for row in m['lineage']:
        path=DATA/'images/train'/row['image'];label=DATA/'labels/train'/(path.stem+'.txt')
        im=cv2.imread(str(path))
        if im is None:raise ValueError('Cannot decode approved TRAIN: '+row['image'])
        h,w=im.shape[:2];text=label.read_text(encoding='utf8');boxes=decode_boxes(text,w,h)
        for index,box in enumerate(boxes,1):
            overflow=boundary_overflow(box,w,h)
            if overflow>0:boundary_residuals.append(dict(image=row['image'],box_index=index,pixels=overflow))
            if overflow>1e-3:raise ValueError('Current box substantively out of bounds: '+row['image'])
        expected=row.get('boxes_xyxy',row.get('expected_boxes_xyxy'))
        if expected is not None and (len(expected)!=len(boxes) or any(abs(x-y)>.01 for a,b in zip(expected,boxes) for x,y in zip(a,b))):
            metadata_mismatches.append(row['image'])
        key=hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest();pixel_groups[(w,h,key)].append(row['image']);byte_groups[row['sha256']].append(row['image'])
        sides=[min_side_640(box,w,h) for box in boxes]
        item=dict(image=row['image'],sha256=row['sha256'],label_sha256=row['label_sha256'],origin=row['origin'],
            source_group=row['source_group'],source_key=commons_source_key(row['source_page']) if row.get('source_page') else None,
            width=w,height=h,weight=row['weight'],boxes_xyxy=boxes,box_count=len(boxes),min_side_640=min(sides) if sides else None,
            boxes_min_side_below12_at640=sum(s<12 for s in sides),family=family(row),
            full_kitchen_context=row.get('full_kitchen_context'),context_metadata_present='full_kitchen_context' in row)
        inventory.append(item);grouping[(row['origin'],row['source_group'])].append(item)
        if row['image'] in selected_names:selected_pixels[row['image']]=im
    by_name={r['image']:r for r in inventory};tiles=[]
    for index,row in enumerate(selected,1):tiles.append(card(selected_pixels[row['image']],by_name[row['image']],index))
    sheets=[]
    for start in range(0,len(tiles),6):
        six=tiles[start:start+6]+[np.zeros_like(tiles[0])]*(6-len(tiles[start:start+6]))
        canvas=np.concatenate([np.concatenate(six[:3],1),np.concatenate(six[3:],1)],0)
        path=args.out/'sheets'/f'sheet_{start//6+1:02d}.jpg'
        if not cv2.imwrite(str(path),canvas):raise ValueError('Review sheet encoding failed')
        sheets.append(dict(file=path.relative_to(args.out).as_posix(),sha256=sha256(path),indices=list(range(start+1,min(start+6,len(tiles))+1)),images=[r['image'] for r in selected[start:start+6]]))
    aggregates={}
    for origin in sorted({r['origin'] for r in inventory}):
        rr=[r for r in inventory if r['origin']==origin]
        aggregates[origin]=dict(images=len(rr),weighted_uses=sum(r['weight'] for r in rr),positive_images=sum(bool(r['boxes_xyxy']) for r in rr),
            boxes=sum(r['box_count'] for r in rr),source_group_values=len({r['source_group'] for r in rr}),
            small_box_images=sum(r['boxes_min_side_below12_at640']>0 for r in rr),
            context_metadata_known=sum(r['context_metadata_present'] for r in rr),full_context_explicit_true=sum(r['full_kitchen_context'] is True for r in rr))
    for p,digest in frozen.items():
        if sha256(Path(p))!=digest:raise ValueError('Frozen input changed during audit')
    write(args.out/'inventory_complete.json',dict(plan_sha256=sha256(args.out/'plan.json'),train_images=len(inventory),weighted_uses=sum(r['weight'] for r in inventory),
        aggregate_by_origin=aggregates,rows=inventory,sheets=sheets,metadata_box_mismatches=metadata_mismatches,boundary_serialization_residuals=boundary_residuals,
        exact_byte_duplicate_groups=[v for v in byte_groups.values() if len(v)>1],exact_pixel_duplicate_groups=[v for v in pixel_groups.values() if len(v)>1],
        approved_role_metadata_checked=True,frozen_dependencies_verified=len(frozen),visual_review_complete=False,
        independent_kitchens_count=None,independent_events_count=None,labels_modified=False,new_training=False,
        reserved_images_decoded=False,completed_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(aggregate_by_origin=aggregates,selected_images=len(selected),pages=len(sheets),metadata_box_mismatches=metadata_mismatches,
        byte_duplicate_groups=sum(len(v)>1 for v in byte_groups.values()),pixel_duplicate_groups=sum(len(v)>1 for v in pixel_groups.values())),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

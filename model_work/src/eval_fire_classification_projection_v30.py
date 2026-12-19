"""Evaluate V30 best/last at 640/960 against hash-bound exposed V29 history."""
import argparse
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import eval_fire_resolution_20261029 as R

ROOT=Path(__file__).resolve().parents[2]
BASELINE=ROOT/'model_work/out/fire_teacher_membership_v29_comparison_20261117'
OVERLAP=ROOT/'model_work/out/fire_head_state_v27_20261117'
BASELINE_SHA='ab80f37eaa62604800fef5175be6bf483149a87a4932c226599631f7fed322b3'
OVERLAP_PRED_SHA='d7c7e2b47c8f6d4aec46e2c6ccd9214eb8299e4c2961ef494f9face6f345f434'


def checked_cache(folder, expected_summary=None, expected_predictions=None):
    done=R.read(folder/'comparison_complete.json')
    if expected_summary and R.sha(folder/'comparison_complete.json')!=expected_summary:
        raise ValueError('Historical summary identity changed')
    if R.sha(folder/'plan.json')!=done['plan_sha256']:
        raise ValueError('Historical plan changed')
    digest=R.sha(folder/'predictions.jsonl')
    if digest!=done['predictions_sha256'] or (expected_predictions and digest!=expected_predictions):
        raise ValueError('Historical predictions changed')
    rows=R.records(folder/'predictions.jsonl')
    indexed={r['id']:r for r in rows}
    if len(rows)!=1305 or len(indexed)!=1305:
        raise ValueError('Historical input count/uniqueness differs')
    return R.read(folder/'plan.json'),indexed


def merge_baselines(left,right):
    if left.keys()!=right.keys():
        raise ValueError('Baseline sample IDs differ')
    merged=[]
    for key,row in left.items():
        other=right[key]
        # Bind labels/metadata as well as pixels, not merely sample names.
        if {k:v for k,v in row.items() if k!='predictions'}!={k:v for k,v in other.items() if k!='predictions'}:
            raise ValueError('Baseline sample pixels, geometry or annotations differ')
        current=dict(row,predictions=dict(row['predictions']))
        common=current['predictions'].keys() & other['predictions'].keys()
        if any(current['predictions'][key]!=other['predictions'][key] for key in common):
            raise ValueError('Shared baseline predictions differ')
        for key,value in other['predictions'].items():
            if key not in current['predictions']:current['predictions'][key]=value
        merged.append(current)
    return merged


def main():
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists(): raise ValueError('Existing output; never overwrite')
    done=R.read(args.training/'training_complete.json')
    protocol=R.read(args.training/'protocol.json')
    audited=R.read(args.training/'independent_training_recheck.json')
    if audited['projection']['steps']!=1812 or audited['role']!='V30 full training audit':raise ValueError('Complete V30 training audit required before inference')
    if (done['native_loader_size']!=960 or done['actual_batches_per_arm']!=1812
            or done['arms']['native']['actual_optimizer_steps']!=1812
            or done['protocol_sha256']!=R.sha(args.training/'protocol.json')
            or not done['arms']['native']['frozen_state_equal']):
        raise ValueError('Incomplete native-960 training evidence')
    p25,left=checked_cache(BASELINE,expected_summary=BASELINE_SHA)
    pres,right=checked_cache(OVERLAP,expected_predictions=OVERLAP_PRED_SHA)
    inputs=merge_baselines(left,right)
    if p25['videos']!=pres['videos']: raise ValueError('Video sources differ')
    frozen={}
    for folder in (BASELINE,OVERLAP):
        for filename in ('plan.json','predictions.jsonl','comparison_complete.json'):
            frozen[str(folder/filename)]=R.sha(folder/filename)
    # Freeze original media, labels, baseline weights and historical source snapshots.
    frozen.update(p25['input_sha256'])
    frozen.update(pres['input_sha256'])
    for path in (args.training/'training_complete.json',args.training/'protocol.json',args.training/'retention_membership.json',args.training/'retention_paths.json',args.training/'independent_training_recheck.json'):
        frozen[str(path)]=R.sha(path)
    models={}
    for name in ('best','last'):
        path=args.training/'native/weights'/f'{name}.pt'
        digest=done['arms']['native']['checkpoints'][name+'.pt']['sha256']
        models['v30_'+name]=dict(weights=str(path.resolve()),expected_sha256=digest)
        frozen[str(path)]=digest
    for path,digest in frozen.items():
        if R.sha(path)!=digest: raise ValueError('Input identity changed: '+path)
    args.out.mkdir(parents=True)
    snapshot=args.out/'source_snapshot'
    snapshot.mkdir()
    for name in (Path(__file__).name,'eval_fire_resolution_20261029.py','data_integrity.py'):
        source=Path(__file__).with_name(name)
        shutil.copyfile(source,snapshot/name)
        frozen[str(source)]=R.sha(source)
    plan=dict(role='V30 classification conflict projection with unchanged V29 losses; both checkpoints at 640/960',
              started_utc=datetime.now(timezone.utc).isoformat(),configuration=dict(sizes=[640,960],**R.CONFIG),
              videos=p25['videos'],models=models,input_sha256=frozen,
              training_protocol=protocol['role'],historical_control_only=True,
              reserved_sources_used=False,quarantined_sources_used=False,independent_test=False,on_board=False)
    R.write(args.out/'plan.json',plan)
    torch.set_num_threads(2)
    nets={name:YOLO(meta['weights']) for name,meta in models.items()}
    if any(net.names!={0:'fire'} for net in nets.values()): raise ValueError('Wrong model classes')
    baseline_keys=list(inputs[0]['predictions'])
    keys=baseline_keys+[name+'@'+str(size) for name in models for size in (640,960)]
    if len(set(keys))!=len(keys): raise ValueError('Duplicate model variants')
    warmed=set()
    results=[]
    with (args.out/'predictions.jsonl').open('x',encoding='utf8') as stream:
        def infer(im,old):
            h,w=im.shape[:2]
            if (w,h)!=(old['width'],old['height']): raise ValueError('Image geometry changed')
            row=dict(old,predictions=dict(old['predictions']))
            for name,net in nets.items():
                for size in (640,960):
                    signature=(name,size,h,w)
                    if signature not in warmed:
                        net.predict(im,imgsz=size,**R.CONFIG,verbose=False)
                        warmed.add(signature)
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    pred=net.predict(im,imgsz=size,**R.CONFIG,verbose=False)[0]
                    torch.cuda.synchronize()
                    elapsed=(time.perf_counter()-start)*1000
                    boxes=[dict(confidence=float(b.conf.item()),xyxy=b.xyxy[0].tolist()) for b in pred.boxes]
                    R.validate_boxes(boxes,w,h)
                    row['predictions'][name+'@'+str(size)]=dict(boxes=boxes,wall_ms=elapsed,engine_ms=pred.speed)
            results.append(row)
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            if len(results)%100==0:
                stream.flush()
                print(f'V30 evaluated {len(results)}/1305 inputs',flush=True)
        for row in inputs:
            if row['kind']=='video': continue
            if R.sha(row['image'])!=row['image_sha256']: raise ValueError('Image changed')
            im=cv2.imread(row['image'])
            if im is None: raise ValueError('Image decode failed')
            infer(im,row)
        for number,source in enumerate(plan['videos'],1):
            wanted={r['frame_index']:r for r in inputs if r['kind']=='video' and r['video_index']==number}
            if R.sha(source['path'])!=source['sha256']: raise ValueError('Video changed')
            cap=cv2.VideoCapture(source['path'])
            index=0
            found=set()
            try:
                while True:
                    ok,im=cap.read()
                    if not ok: break
                    if index in wanted:
                        row=wanted[index]
                        if hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()!=row['source_pixel_sha256']:
                            raise ValueError('Video pixels differ')
                        infer(im,row)
                        found.add(index)
                    index+=1
            finally:
                cap.release()
            if found!=set(wanted) or (number==7 and index!=734): raise ValueError('Missing frames')
            print(f'V30 video {number}/9 complete',flush=True)
    if len(results)!=1305: raise ValueError('Incomplete inference')
    summary=R.summarize(results,keys,R.read(R.FULL/'plan.json')['fps'])
    for key in keys:
        summary[key].pop('video_changes_vs_640')
        videos=[r for r in results if r['kind']=='video']
        summary[key]['video_changes_vs_v18_640']=dict(
            gained_any_box=sum(not r['predictions']['v18_last@640']['boxes'] and bool(r['predictions'][key]['boxes']) for r in videos),
            lost_all_boxes=sum(bool(r['predictions']['v18_last@640']['boxes']) and not r['predictions'][key]['boxes'] for r in videos))
    for path,digest in frozen.items():
        if R.sha(path)!=digest: raise ValueError('Input changed during evaluation: '+path)
    R.write(args.out/'comparison_complete.json',dict(role=plan['role'],rows=len(results),
        newly_inferred_predictions=len(results)*4,reused_baseline_predictions=len(results)*len(baseline_keys),
        plan_sha256=R.sha(args.out/'plan.json'),predictions_sha256=R.sha(args.out/'predictions.jsonl'),results=summary,
        legacy_ap=None,legacy_ap_note='Not recomputed: original-label fixed-threshold TP/FP/FN are reported; no AP claim.',
        completed_utc=datetime.now(timezone.utc).isoformat(),independent_test=False,on_board=False,
        limits='Exposed development media, approximate boxes, historical control. Any-box counts are not accuracy; reused timings are not a same-session speed benchmark.'))
    print('V30 full image/video comparison complete',flush=True)


if __name__=='__main__':
    main()

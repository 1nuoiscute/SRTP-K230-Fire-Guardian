"""V27 fixed three-way head-state ablation on exposed development inputs only."""
import argparse
import copy
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import eval_fire_resolution_20261029 as R
from checkpoint_blend import architecture
from eval_fire_native_v26 import checked_cache

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'model_work/runs/fire-frozen-flame-head-v18-20261003/weights/last.pt'
ADAPTED=ROOT/'model_work/runs/fire-native-v26-20261117/native/weights/best.pt'
BASE_SHA='2534a8c727157d0333bf7e0b785cd09e950f5e6e0192831947ba26cfe865b3ce'
ADAPTED_SHA='5b078b31c39dc01d9070c1aa936f892149730703e234b6363809e89b2f69ee1e'
REFERENCE=ROOT/'model_work/out/fire_native_v26_comparison_20261117'
REFERENCE_SHA='8d038f8985f271676da17783f8786d6e01f3e99affad937a85b1260fc6a643f4'
SPECS=('v26_parameters_v18_bn','v18_parameters_v26_bn','head_half')


def head_bn_buffer(key):
    return key.startswith('model.23.') and key.endswith(('.running_mean','.running_var','.num_batches_tracked'))


def make_state(base,adapted,spec):
    import torch
    if spec not in SPECS or base.keys()!=adapted.keys():raise ValueError('Invalid state specification')
    result={}
    for key,left in base.items():
        right=adapted[key]
        if left.shape!=right.shape or left.dtype!=right.dtype:raise ValueError('State contracts differ')
        if left.is_complex() or left.is_quantized:raise ValueError('Unsupported tensor')
        if left.is_floating_point() and (not torch.isfinite(left).all() or not torch.isfinite(right).all()):
            raise ValueError('Nonfinite endpoint')
        fixed=not key.startswith('model.23.') or '.dfl.' in key
        if fixed:
            if not torch.equal(left,right):raise ValueError('Endpoint fixed state differs')
            value=left.clone()
        elif spec=='v26_parameters_v18_bn':value=(left if head_bn_buffer(key) else right).clone()
        elif spec=='v18_parameters_v26_bn':value=(right if head_bn_buffer(key) else left).clone()
        elif left.is_floating_point():value=torch.lerp(left.float(),right.float(),.5).to(left.dtype)
        else:value=left.clone()
        result[key]=value
    return result


def build_candidates(out):
    import torch
    import ultralytics
    from ultralytics import YOLO
    if out.exists():raise ValueError('Existing candidate directory')
    for path,digest in ((BASE,BASE_SHA),(ADAPTED,ADAPTED_SHA)):
        if R.sha(path)!=digest:raise ValueError('Endpoint checkpoint changed')
    left,right=[YOLO(str(path)).model.cpu().float().eval() for path in (BASE,ADAPTED)]
    if architecture(left)!=architecture(right) or left.names!={0:'fire'}:raise ValueError('Architecture/classes differ')
    a,b=left.state_dict(),right.state_dict()
    states={spec:make_state(a,b,spec) for spec in SPECS}
    out.mkdir(parents=True)
    models={}
    for spec,state in states.items():
        model=copy.deepcopy(left)
        model.load_state_dict(state,strict=True)
        path=out/(spec+'.pt')
        metadata=dict(role='V27 development head-state ablation; no training',spec=spec,
                      base_sha256=BASE_SHA,adapted_sha256=ADAPTED_SHA,alpha=.5 if spec=='head_half' else None)
        torch.save(dict(model=model,ema=None,epoch=-1,optimizer=None,train_args=dict(model.args),
                        version=ultralytics.__version__,experiment_metadata=metadata),path)
        loaded=YOLO(str(path)).model.state_dict()
        if loaded.keys()!=state.keys() or any(not torch.equal(loaded[k].cpu(),v) for k,v in state.items()):
            raise ValueError('Serialized candidate differs from prescribed state')
        models['v27_'+spec]=dict(weights=str(path.resolve()),expected_sha256=R.sha(path),metadata=metadata,
             exact_state_reload=True,changed_from_base=sum(not torch.equal(v,a[k]) for k,v in state.items()))
    R.write(out/'models.json',models)
    return models


def main():
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise ValueError('Output exists; inspect instead of overwriting')
    p,by_id=checked_cache(REFERENCE,expected_summary=REFERENCE_SHA)
    frozen=dict(p['input_sha256'])
    for path in (REFERENCE/'plan.json',REFERENCE/'comparison_complete.json',REFERENCE/'predictions.jsonl',BASE,ADAPTED):
        frozen[str(path)]=R.sha(path)
    protocol=ROOT/'model_work/docs/FIRE_HEAD_STATE_V27_PROTOCOL_20261117.md'
    frozen[str(protocol)]=R.sha(protocol)
    for path,digest in frozen.items():
        if R.sha(path)!=digest:raise ValueError('Frozen input changed: '+path)
    args.out.mkdir(parents=True)
    snapshot=args.out/'source_snapshot';snapshot.mkdir()
    for name in (Path(__file__).name,'eval_fire_native_v26.py','eval_fire_resolution_20261029.py','data_integrity.py','checkpoint_blend.py'):
        source=Path(__file__).with_name(name)
        shutil.copyfile(source,snapshot/name)
        frozen[str(source)]=R.sha(source)
    # Record before constructing checkpoint variants or running any new inference.
    launch=dict(role='V27 three prespecified head-state variants on exposed media',started_utc=datetime.now(timezone.utc).isoformat(),
                specs=SPECS,input_sha256=frozen,configuration=dict(imgsz=640,**R.CONFIG),videos=p['videos'],
                reserved_sources_used=False,quarantined_sources_used=False,independent_test=False,on_board=False)
    R.write(args.out/'launch.json',launch)
    models=build_candidates(args.out/'weights')
    for m in models.values():frozen[m['weights']]=m['expected_sha256']
    plan=dict(launch,models=models,input_sha256=frozen)
    R.write(args.out/'plan.json',plan)
    inputs=list(by_id.values())
    baseline_keys=[k for k in inputs[0]['predictions'] if k.endswith('@640')]
    keys=baseline_keys+[n+'@640' for n in models]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate model variants')
    torch.set_num_threads(2)
    nets={n:YOLO(m['weights']) for n,m in models.items()}
    results=[];warmed=set()
    with (args.out/'predictions.jsonl').open('x',encoding='utf8') as stream:
        def infer(im,old):
            h,w=im.shape[:2]
            if (w,h)!=(old['width'],old['height']):raise ValueError('Geometry changed')
            row=dict(old,predictions={k:old['predictions'][k] for k in baseline_keys})
            for name,net in nets.items():
                signature=(name,h,w)
                if signature not in warmed:
                    net.predict(im,imgsz=640,**R.CONFIG,verbose=False);warmed.add(signature)
                torch.cuda.synchronize();start=time.perf_counter()
                pred=net.predict(im,imgsz=640,**R.CONFIG,verbose=False)[0]
                torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                boxes=[dict(confidence=float(b.conf.item()),xyxy=b.xyxy[0].tolist()) for b in pred.boxes]
                R.validate_boxes(boxes,w,h)
                row['predictions'][name+'@640']=dict(boxes=boxes,wall_ms=elapsed,engine_ms=pred.speed)
            results.append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            if len(results)%100==0:
                stream.flush();print(f'V27 {len(results)}/1305 inputs',flush=True)
        for row in inputs:
            if row['kind']=='video':continue
            if R.sha(row['image'])!=row['image_sha256']:raise ValueError('Image changed')
            im=cv2.imread(row['image'])
            if im is None:raise ValueError('Image decode failed')
            infer(im,row)
        for number,source in enumerate(plan['videos'],1):
            if R.sha(source['path'])!=source['sha256']:raise ValueError('Video changed')
            wanted={r['frame_index']:r for r in inputs if r['kind']=='video' and r['video_index']==number}
            cap=cv2.VideoCapture(source['path']);index=0;found=set()
            try:
                while True:
                    ok,im=cap.read()
                    if not ok:break
                    if index in wanted:
                        row=wanted[index]
                        if hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()!=row['source_pixel_sha256']:
                            raise ValueError('Video pixels changed')
                        infer(im,row);found.add(index)
                    index+=1
            finally:cap.release()
            if found!=set(wanted) or (number==7 and index!=734):raise ValueError('Incomplete video')
            print(f'V27 video {number}/9 complete',flush=True)
    if len(results)!=1305:raise ValueError('Incomplete predictions')
    summary=R.summarize(results,keys,R.read(R.FULL/'plan.json')['fps'])
    for key in keys:
        del summary[key]['video_changes_vs_640']
        videos=[r for r in results if r['kind']=='video']
        summary[key]['video_changes_vs_v18_640']=dict(
            gained_any_box=sum(not r['predictions']['v18_last@640']['boxes'] and bool(r['predictions'][key]['boxes']) for r in videos),
            lost_all_boxes=sum(bool(r['predictions']['v18_last@640']['boxes']) and not r['predictions'][key]['boxes'] for r in videos))
    # Recheck source bytes and exact expected tensor construction independently of prediction metrics.
    for path,digest in frozen.items():
        if R.sha(path)!=digest:raise ValueError('Frozen input changed during evaluation: '+path)
    R.write(args.out/'comparison_complete.json',dict(role=plan['role'],rows=len(results),
        newly_inferred_predictions=len(results)*len(models),reused_baseline_predictions=len(results)*len(baseline_keys),
        plan_sha256=R.sha(args.out/'plan.json'),predictions_sha256=R.sha(args.out/'predictions.jsonl'),results=summary,
        completed_utc=datetime.now(timezone.utc).isoformat(),independent_test=False,on_board=False,
        limits='Exposed approximate labels, correlated frames/backgrounds, no model default change or independent acceptance. Historical timings reused.'))
    print('V27 complete; visual review and independent audit remain',flush=True)

if __name__=='__main__':main()

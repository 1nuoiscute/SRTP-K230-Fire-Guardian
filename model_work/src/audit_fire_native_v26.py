"""Recompute exposed comparison counts and verify native-V26 checkpoint boundaries."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from eval_fire_resolution_20261029 import read,records,sha,validate_boxes
from data_integrity import matches,iou

ROOT=Path(__file__).resolve().parents[2]


def audit_comparison(folder):
    done=read(folder/'comparison_complete.json')
    plan=read(folder/'plan.json')
    if sha(folder/'plan.json')!=done['plan_sha256'] or sha(folder/'predictions.jsonl')!=done['predictions_sha256']:
        raise ValueError('Comparison artifact changed')
    rows=records(folder/'predictions.jsonl')
    if len(rows)!=1305 or len({r['id'] for r in rows})!=1305:raise ValueError('Sample count differs')
    if Counter(r['kind'] for r in rows)!=dict(video=1014,legacy=286,blue=5):raise ValueError('Input strata differ')
    video=[r for r in rows if r['kind']=='video']
    v7=sorted([r for r in video if r['video_index']==7],key=lambda r:r['frame_index'])
    if [r['frame_index'] for r in v7]!=list(range(734)):raise ValueError('Full video inventory differs')
    tight=[r for r in rows if 'visible_flame_boxes' in r]
    if len(tight)!=10 or sum(len(r['visible_flame_boxes']) for r in tight)!=15:raise ValueError('Tight-label inventory differs')
    for key,result in done['results'].items():
        for row in rows:validate_boxes(row['predictions'][key]['boxes'],row['width'],row['height'])
        get=lambda row:row['predictions'][key]['boxes']
        if result['video7']['empty_frames']!=sum(not get(r) for r in v7):raise ValueError('Empty count differs')
        runs=[]
        for row in v7:
            if not get(row):
                frame=row['frame_index']
                if runs and runs[-1]['end']==frame-1:
                    runs[-1]['end']=frame
                    runs[-1]['frames']+=1
                else:runs.append(dict(start=frame,end=frame,frames=1))
        if runs!=result['video7']['empty_runs']:raise ValueError('Empty runs differ')
        for threshold in (.3,.5):
            counts=Counter()
            for row in tight:counts.update(matches(row['visible_flame_boxes'],[b['xyxy'] for b in get(row)],threshold))
            expected=result['visible_flame'][str(threshold)]
            if any(expected[k]!=counts[k] for k in ('tp','fp','fn')):raise ValueError('Tight counts differ')
            denom=2*counts['tp']+counts['fp']+counts['fn']
            if not math.isclose(expected['micro_f1'],2*counts['tp']/denom,abs_tol=1e-12):raise ValueError('Tight F1 differs')
        blue=sum(max((iou(r['primary_box'],b['xyxy']) for b in get(r)),default=0)>=.5 for r in rows if r['kind']=='blue')
        if blue!=result['blue_primary_localized_iou50']:raise ValueError('Blue localization differs')
        for group,expected in result['legacy_by_provenance'].items():
            rr=[r for r in rows if r['kind']=='legacy' and r['provenance']==group]
            if (len(rr),sum(bool(get(r)) for r in rr),sum(len(get(r)) for r in rr))!=(expected['images'],expected['images_with_boxes'],expected['boxes']):
                raise ValueError('Legacy group counts differ')
        for index,expected in result['by_video'].items():
            rr=[r for r in video if r['video_index']==int(index)]
            if (len(rr),sum(bool(get(r)) for r in rr),sum(len(get(r)) for r in rr))!=(expected['frames'],expected['frames_with_boxes'],expected['boxes']):
                raise ValueError('Per-video counts differ')
        expected=result['selected_visible_blue_window']
        if expected!=dict(frame560_boxes=len(get(v7[560])),frames708_719_with_boxes=sum(bool(get(r)) for r in v7[708:720])):
            raise ValueError('Selected blue-window count differs')
    for path,digest in plan['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('Frozen dependency changed: '+path)
    if done['independent_test'] or done['on_board']:raise ValueError('Invalid evidence role')
    return dict(rows=len(rows),models=len(done['results']),summary_sha256=sha(folder/'comparison_complete.json'),
                predictions_sha256=sha(folder/'predictions.jsonl'),frozen_input_files=len(plan['input_sha256']),
                recomputed_counts=True,independent_test=False,on_board=False)


def audit_training(folder):
    import torch
    from ultralytics import YOLO
    from train_fire_native_v26 import START,START_SHA,verify_data
    from backbone_freeze_audit import is_backbone_key
    done=read(folder/'training_complete.json')
    if done['protocol_sha256']!=sha(folder/'protocol.json'):raise ValueError('Training protocol changed')
    native=folder/'native'
    batch=read(native/'scale_batches.json')
    cadence=read(native/'optimizer_cadence_audit.json')
    if len(batch)!=1812 or cadence['batches']!=1812 or cadence['actual_optimizer_steps']!=1812 or len(cadence['steps'])!=1812:
        raise ValueError('Actual update budget differs')
    if [r['batch'] for r in cadence['steps']]!=list(range(1,1813)):raise ValueError('Update cadence differs')
    if Counter(r['size'] for r in batch)!={960:1812}:raise ValueError('Native size audit differs')
    if sha(START)!=START_SHA:raise ValueError('Starting weight changed')
    state=YOLO(str(START)).model.state_dict()
    fixed={k:v for k,v in state.items() if is_backbone_key(k,23) or '.dfl.' in k}
    checks={}
    for name in ('best.pt','last.pt'):
        path=native/'weights'/name
        if sha(path)!=done['arms']['native']['checkpoints'][name]['sha256']:raise ValueError('Checkpoint changed')
        live=YOLO(str(path)).model.state_dict()
        if any(not torch.equal(live[k].cpu(),v.cpu()) for k,v in fixed.items()):raise ValueError('Serialized frozen features changed')
        if any(v.is_floating_point() and not torch.isfinite(v).all() for v in live.values()):raise ValueError('Nonfinite checkpoint')
        changed=sum(k.startswith('model.23.') and k.endswith('.weight') and not torch.equal(v.cpu(),state[k].cpu()) for k,v in live.items())
        if changed!=42:raise ValueError('Head update audit differs')
        checks[name]=dict(fixed_feature_tensors=len(fixed),fixed_unchanged=True,changed_head_weight_tensors=changed,sha256=sha(path))
    control=read(ROOT/'model_work/runs/fire-scale-v25-pair-r2-20261029/fixed/scale_batches.json')
    order_equal=len(batch)==len(control) and all(a['files_sha256']==b['files_sha256'] for a,b in zip(batch,control))
    return dict(actual_optimizer_steps=1812,checkpoints=checks,original_data_files_verified=len(verify_data()),
                historical_control_batch_file_order_equal=order_equal,
                augmented_pixels_equal_claim=False,source_sha256=START_SHA)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison',type=Path,required=True)
    parser.add_argument('--training',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result=dict(comparison=audit_comparison(args.comparison))
    if args.training:result['training']=audit_training(args.training)
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()

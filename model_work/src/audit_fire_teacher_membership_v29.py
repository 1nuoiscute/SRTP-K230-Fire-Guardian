"""Independent V29 actual-image coverage, per-epoch mask, replay and checkpoint audit."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from audit_fire_native_v26 import audit_comparison,audit_training
from eval_fire_resolution_20261029 import read,sha
from teacher_positive_membership_v29 import freeze_teacher_membership

ROOT=Path(__file__).resolve().parents[2]
DATA=Path('D:/SRTP_Datasets/fire_kitchen_source_v20_20261003')
START=ROOT/'model_work/runs/fire-frozen-flame-head-v18-20261003/weights/last.pt'


def check_retention(training):
    protocol=read(training/'protocol.json')
    parent=ROOT/'model_work/runs/fire-retention-v28-20261117'
    if protocol['historical_control_sha256']!=sha(parent/'training_complete.json'):raise ValueError('V28 control identity differs')
    for name,digest in protocol['source_sha256_by_file'].items():
        if sha(training/'source_snapshot'/name)!=digest:raise ValueError('Runtime source snapshot changed')
    expected_policy=dict(cls_gain=1.,box_gain=1.,size=640,student_second_pass_bn_updates=False,teacher_gradients=False)
    if protocol['retention']!=expected_policy:raise ValueError('Retention gains or mechanics changed')
    membership=freeze_teacher_membership(DATA,START)
    if read(training/'retention_membership.json')!=membership:raise ValueError('Recorded teacher membership differs')
    if read(training/'retention_paths.json')!=dict(paths=membership['paths'],images=1045):raise ValueError('Mask paths differ')
    for path,digest in membership['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('Teacher training source changed')
    old=read(parent/'retention_paths.json')['paths']
    if len(old)!=970:raise ValueError('Historical positive mask differs')
    member={r['image']:r for r in membership['rows']}
    extra=set(member)-{Path(p).name for p in old}
    if len(extra)!=75:raise ValueError('Extra positive count differs')
    meta=read(DATA/'build_manifest.json');all_members={r['image']:r for r in meta['lineage']}
    expected_all=Counter({r['image']:r['weight'] for r in meta['lineage']})
    expected_positive=Counter({r['image']:r['weight'] for r in membership['rows']})
    expected_origins=Counter()
    for name,count in expected_positive.items():expected_origins[member[name]['origin']]+=count
    batches=read(training/'native/scale_batches.json');retention=read(training/'native/retention_audit.json')
    values=retention['batches'];checks=retention['checks']
    if len(batches)!=1812 or len(values)!=1812 or len(checks)!=6:raise ValueError('Incomplete per-batch record')
    epoch_all={i:Counter() for i in range(1,7)};epoch_positive={i:Counter() for i in range(1,7)}
    actual_origins=Counter();extra_uses=0
    for index,(batch,value) in enumerate(zip(batches,values),1):
        files=batch['files'];epoch=batch['epoch']
        if batch['batch']!=index or epoch not in epoch_all or len(files)!=batch['image_count'] or any(n not in all_members for n in files):
            raise ValueError('Actual input membership/count differs')
        original_paths=[str((DATA/'images/train'/name).resolve()) for name in files]
        if hashlib.sha256('\n'.join(original_paths).encode()).hexdigest()!=batch['files_sha256']:
            raise ValueError('Actual file list does not match recorded batch identity')
        chosen=[name for name in files if name in member]
        origins=Counter(member[name]['origin'] for name in chosen);new_count=sum(name in extra for name in chosen)
        if (chosen!=value['preserved_image_names'] or len(chosen)!=value['preserved_images']
                or len(files)!=value['total_images'] or origins!=value['preserved_origins'] or new_count!=value['newly_covered_images']):
            raise ValueError('Actual retained images or origins differ from teacher membership')
        if not value['bn_unchanged'] or not all(math.isfinite(value[k]) for k in ('cls_kl','box_kl')):raise ValueError('Invalid retention loss/BN record')
        if not chosen and (value['cls_kl']!=0 or value['box_kl']!=0):raise ValueError('Exempt batch received retention loss')
        epoch_all[epoch].update(files);epoch_positive[epoch].update(chosen)
        actual_origins.update(origins);extra_uses+=new_count
    for epoch in range(1,7):
        if epoch_all[epoch]!=expected_all or epoch_positive[epoch]!=expected_positive:
            raise ValueError('Epoch sampling/retention exposure differs')
        check=checks[epoch-1]
        if (check['epoch']!=epoch or check['stage']!='epoch_end' or check['batches']!=302*epoch
                or check['eligible_images']!=1525*epoch or check['newly_covered_images']!=555*epoch
                or check['preserved_origins']!={k:v*epoch for k,v in expected_origins.items()}
                or not all(check[k] for k in ('teacher_unchanged','teacher_gradients_absent','student_second_pass_bn_unchanged'))):
            raise ValueError('Cumulative teacher or coverage checks differ')
    if extra_uses!=3330 or sum(actual_origins.values())!=9150:raise ValueError('Full-run exposure differs')
    old_batches=read(parent/'native/scale_batches.json')
    if len(old_batches)!=1812:raise ValueError('Historical replay incomplete')
    fields=('batch','epoch','image_count','size','files_sha256','augmented_input_sha256')
    replay={key:sum(a[key]==b[key] for a,b in zip(batches,old_batches)) for key in fields}
    return dict(eligible_unique_train_images=1045,eligible_actual_image_uses=9150,newly_covered_unique_images=75,
                newly_covered_actual_uses=3330,actual_retained_by_origin=dict(actual_origins),epoch_sampling_and_masks_verified=6,
                runtime_sources_verified=len(protocol['source_sha256_by_file']),teacher_source_files_verified=len(membership['input_sha256']),
                zero_eligible_batches=sum(v['preserved_images']==0 for v in values),v28_replay_matches=replay,
                all_augmented_inputs_identical_to_v28=all(n==1812 for n in replay.values()))


def validate_optimizer_counters(optimizer_state,global_calls,previous=None):
    import torch
    states=optimizer_state['state']
    if not states:raise ValueError('Recovery optimizer state missing')
    counters={key:int(value['step']) for key,value in states.items()}
    if any(step<=0 or step>global_calls for step in counters.values()) or max(counters.values())!=global_calls:
        raise ValueError('Recovery optimizer counters outside actual call range')
    if previous is not None and (counters.keys()!=previous.keys() or any(counters[key]<previous[key] for key in counters)):
        raise ValueError('Recovery per-parameter counter regressed')
    if any(v.is_floating_point() and not torch.isfinite(v).all() for state in states.values() for v in state.values() if isinstance(v,torch.Tensor)):
        raise ValueError('Nonfinite recovery optimizer state')
    return counters


def check_recovery(training):
    import gc
    import torch
    from ultralytics import YOLO
    protocol=read(training/'protocol.json')
    strategy=protocol.get('runtime_recovery')
    if not strategy:return dict(recovery_attempt=False)
    if not strategy['replay_from_same_start'] or not strategy['train_and_val_batch_unchanged']:
        raise ValueError('Recovery replay strategy differs')
    records=read(training/'native/recovery_index.json')
    if len(records)!=6 or [r['epoch'] for r in records]!=list(range(1,7)):
        raise ValueError('Recovery snapshots incomplete')
    source=YOLO(str(START)).model.state_dict()
    fixed=[k for k in source if not k.startswith('model.23.') or '.dfl.' in k]
    first=ROOT/'model_work/runs/fire-teacher-membership-v29-20261117'
    saved5=torch.load(first/'native/weights/last.pt',map_location='cpu',weights_only=False)['ema'].state_dict()
    replay_weight_match=None;checked=[];previous_counters=None
    for record in records:
        path=Path(record['path'])
        if sha(path)!=record['sha256'] or record['stage']!='pre_validation':raise ValueError('Recovery snapshot identity differs')
        state=torch.load(path,map_location='cpu',weights_only=False)
        expected=302*record['epoch']
        if (state['epoch']!=record['epoch'] or state['actual_optimizer_steps']!=expected
                or state['actual_batches']!=expected or state['protocol_sha256']!=sha(training/'protocol.json')):
            raise ValueError('Recovery snapshot update identity differs')
        for name in ('model_state','ema_state'):
            current=state[name]
            if current.keys()!=source.keys() or any(not torch.equal(current[k],source[k]) for k in fixed):
                raise ValueError('Recovery fixed state differs')
            if any(v.is_floating_point() and not torch.isfinite(v).all() for v in current.values()):raise ValueError('Nonfinite recovery state')
        counters=validate_optimizer_counters(state['optimizer_state'],expected,previous_counters)
        previous_counters=counters
        if record['epoch']==5:
            replay_weight_match=all(torch.equal(v.to(saved5[k].dtype),saved5[k]) for k,v in state['ema_state'].items())
        checked.append(dict(epoch=record['epoch'],sha256=record['sha256'],actual_optimizer_steps=expected,
                            fixed_tensors_verified=len(fixed),optimizer_parameter_step_counts=dict(Counter(counters.values())),
                            cached_images_dropped=record['released_images'],cached_bytes_dropped=record['released_image_bytes']))
        del state;gc.collect()
    first_batches=read(first/'native/scale_batches.json');replay_batches=read(training/'native/scale_batches.json')
    if len(first_batches)!=1812 or len(replay_batches)!=1812:raise ValueError('Original/replay update inventory incomplete')
    fields=('batch','epoch','image_count','size','files_sha256','augmented_input_sha256')
    replay_inputs={key:sum(a[key]==b[key] for a,b in zip(first_batches,replay_batches)) for key in fields}
    return dict(recovery_attempt=True,original_attempt_updates=1812,selected_attempt_updates=1812,total_formal_attempt_updates=3624,
                pre_validation_snapshots_verified=checked,first_attempt_epoch5_fp16_ema_equal=replay_weight_match,
                first_attempt_input_matches=replay_inputs,all_original_inputs_reproduced=all(n==1812 for n in replay_inputs.values()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',type=Path,required=True)
    p.add_argument('--comparison',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();result=dict(comparison=audit_comparison(args.comparison),training=audit_training(args.training),retention=check_retention(args.training),recovery=check_recovery(args.training))
    with args.out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))

if __name__=='__main__':main()

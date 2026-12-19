"""Independent scalar, data, replay and recovery audit for V30 preflight or full training."""
import argparse
import json
import math
from pathlib import Path
from collections import Counter
from data_integrity import sha256

ROOT=Path(__file__).resolve().parents[2]
CONTROL=ROOT/'model_work/runs/fire-teacher-membership-v29-r2-20261117'


def read(p):return json.loads(p.read_text(encoding='utf8'))


def close(a,b):
    if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,rel_tol=8e-5,abs_tol=2e-6):
        raise ValueError(f'Projection scalar mismatch: {a} versus {b}')


def audit_scalars(folder):
    projection=read(folder/'classification_projection_audit.json');retention=read(folder/'retention_audit.json')
    history=read(folder/'scale_batches.json');control=read(CONTROL/'native/scale_batches.json')
    records=projection['records'];samples=retention['batches']
    if not records or len(records)!=len(history) or len(samples)!=len(records):raise ValueError('Step inventory differs')
    maximum_error=0.;negative_residuals=0;unchanged_steps=0;actual_changed_steps=0
    for i,(r,b,s,c) in enumerate(zip(records,history,samples,control),1):
        if r['batch']!=i or r['epoch']!=b['epoch'] or r['eligible_images']!=s['preserved_images']:raise ValueError('Projection mask/epoch differs')
        for key in ('batch','epoch','image_count','files_sha256','augmented_input_sha256'):
            if b[key]!=c[key]:raise ValueError('V29 augmented input differs')
        rows=r['parameters']
        if len(rows)!=42 or len({v['parameter'] for v in rows})!=42 or any(not v['parameter'].startswith('model.23.cv3.') for v in rows):
            raise ValueError('Classification parameter identity differs')
        s2,r2,dot=[math.fsum(v[k] for v in rows) for k in ('supervised_sq','retention_sq','dot_before')]
        a=-dot/r2 if dot<0 and r2>0 else 0.
        close(s2,r['supervised_sq']);close(r2,r['retention_sq']);close(dot,r['dot_before']);close(a,r['alpha'])
        if r['projected']!=(a>0):raise ValueError('Projection selection differs')
        close(math.fsum(v['dot_after'] for v in rows),r['dot_after'])
        if r['dot_after'] < -r['residual_tolerance']:raise ValueError('Actual post-projection gradient conflicts beyond tolerance')
        if r['dot_after']<0:negative_residuals+=1
        maximum_error=max(maximum_error,r['actual_gradient_additivity_max_abs_error'])
        if r['actual_gradient_additivity_max_abs_error']>3e-5 or not r['nonclassification_gradients_unchanged']:
            raise ValueError('Actual gradient or geometry isolation check failed')
        before=after=correction=0.
        changed=any(not v['unchanged'] for v in rows)
        actual_changed_steps+=changed
        if a==0:
            unchanged_steps+=1
            if changed:raise ValueError('Aligned/zero gradient was changed')
        for v in rows:
            ss,rr,dd=[v[k] for k in ('supervised_sq','retention_sq','dot_before')]
            close(v['actual_before_sq'],max(ss+rr+2*dd,0.))
            close(v['actual_after_sq'],max(ss+(1+a)**2*rr+2*(1+a)*dd,0.))
            close(v['correction_sq'],a*a*rr)
            close(v['dot_after'],dd+a*rr)
            before+=v['actual_before_sq'];after+=v['actual_after_sq'];correction+=v['correction_sq']
        if correction>s2*(1+2e-4)+2e-6:raise ValueError('Projection correction exceeds native gradient magnitude')
        close(r['total_preclip_norm_after']**2-r['total_preclip_norm_before']**2,after-before)
        close(r['clip10_scale'],min(1.,10/r['total_preclip_norm_after']) if r['total_preclip_norm_after'] else 1.)
        if not r['eligible_images'] and (a!=0 or r2!=0):raise ValueError('Zero-mask batch projected')
    if sum(r['projected'] for r in records)!=projection['projected_steps'] or projection['steps']!=len(records):
        raise ValueError('Projection count differs')
    return dict(steps=len(records),projected_steps=projection['projected_steps'],actual_changed_steps=actual_changed_steps,
        nonprojected_byte_identical_steps=unchanged_steps,small_negative_roundoff_residual_steps=negative_residuals,
        max_actual_gradient_additivity_error=maximum_error,all_nonclassification_gradient_checks_passed=True,
        paired_augmented_inputs_equal=True)


def audit_membership(training):
    from teacher_positive_membership_v29 import freeze_teacher_membership
    data=Path('D:/SRTP_Datasets/fire_kitchen_source_v20_20261003')
    start=ROOT/'model_work/runs/fire-frozen-flame-head-v18-20261003/weights/last.pt'
    actual=read(training/'retention_membership.json');expected=freeze_teacher_membership(data,start)
    if actual!=expected:raise ValueError('Teacher membership differs')
    if read(training/'retention_paths.json')!=dict(paths=expected['paths'],images=1045):raise ValueError('Recorded retention paths differ')
    protocol=read(training/'protocol.json')
    if protocol['historical_control_sha256']!=sha256(CONTROL/'training_complete.json'):
        raise ValueError('Historical V29 control differs')
    if protocol['retention']!=dict(cls_gain=1.,box_gain=1.,size=640,student_second_pass_bn_updates=False,teacher_gradients=False):
        raise ValueError('Retention mechanics changed')
    member={r['image']:r for r in actual['rows']}
    all_rows=read(data/'build_manifest.json')['lineage']
    expected_all=Counter({r['image']:r['weight'] for r in all_rows})
    expected_preserved=Counter({r['image']:r['weight'] for r in actual['rows']})
    batches=read(training/'native/scale_batches.json');samples=read(training/'native/retention_audit.json')['batches']
    per_epoch_all={};per_epoch_retained={};origins=Counter()
    for b,v in zip(batches,samples):
        selected=[name for name in b['files'] if name in member]
        if v['preserved_image_names']!=selected or v['preserved_images']!=len(selected):
            raise ValueError('Actual retention mask differs')
        current=Counter(member[n]['origin'] for n in selected)
        if current!=v['preserved_origins'] or not v['bn_unchanged']:raise ValueError('Retention origin/BN differs')
        if not all(math.isfinite(v[k]) for k in ('cls_kl','box_kl')):raise ValueError('Invalid retention loss')
        if not selected and (v['cls_kl']!=0 or v['box_kl']!=0):raise ValueError('Exempt images received retention')
        per_epoch_all.setdefault(b['epoch'],Counter()).update(b['files'])
        per_epoch_retained.setdefault(b['epoch'],Counter()).update(selected)
        origins.update(current)
    full=(training/'training_complete.json').exists()
    if full:
        if sorted(per_epoch_all)!=list(range(1,7)):raise ValueError('Training epochs incomplete')
        for epoch in per_epoch_all:
            if per_epoch_all[epoch]!=expected_all or per_epoch_retained[epoch]!=expected_preserved:
                raise ValueError('Actual epoch sampling/positive uses differ')
    return dict(eligible_unique_images=len(member),eligible_image_uses=sum(origins.values()),
        retained_by_origin=dict(origins),teacher_dependency_files_verified=len(actual['input_sha256']),
        full_epochs_verified=len(per_epoch_all) if full else 0)


def main():
    import torch
    from ultralytics import YOLO
    from backbone_freeze_audit import is_backbone_key
    from audit_fire_teacher_membership_v29 import validate_optimizer_counters
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--training',type=Path,required=True);parser.add_argument('--out',type=Path)
    args=parser.parse_args();out=args.training;folder=out/'native';protocol=read(out/'protocol.json')
    complete_file=out/'training_complete.json'
    is_preflight=not complete_file.exists()
    if is_preflight:complete_file=out/'smoke_complete.json'
    complete=read(complete_file)
    if complete['protocol_sha256']!=sha256(out/'protocol.json'):raise ValueError('Protocol identity differs')
    for path,digest in protocol['data_sha256'].items():
        if sha256(Path(path))!=digest:raise ValueError('Frozen data/dependency changed: '+path)
    for name,digest in protocol['source_sha256_by_file'].items():
        if sha256(out/'source_snapshot'/name)!=digest:raise ValueError('Runtime source snapshot changed')
    scalar=audit_scalars(folder);coverage=audit_membership(out);expected=8 if is_preflight else 1812
    cadence=read(folder/'optimizer_cadence_audit.json')
    if scalar['steps']!=expected or cadence['actual_optimizer_steps']!=expected or cadence['batches']!=expected:
        raise ValueError('Actual optimizer call budget differs')
    if complete['actual_batches_per_arm']!=expected:raise ValueError('Complete marker budget differs')
    source=YOLO(str(ROOT/'model_work/runs/fire-frozen-flame-head-v18-20261003/weights/last.pt')).model.state_dict()
    fixed={k:v.cpu() for k,v in source.items() if is_backbone_key(k,23) or '.dfl.' in k}
    recovery=[];previous_counters=None
    for record in read(folder/'recovery_index.json'):
        path=Path(record['path'])
        if sha256(path)!=record['sha256']:raise ValueError('Recovery snapshot changed')
        snapshot=torch.load(path,map_location='cpu',weights_only=False)
        if snapshot['epoch']!=record['epoch'] or snapshot['stage']!=record['stage'] or record['stage']!=('smoke' if is_preflight else 'pre_validation'):
            raise ValueError('Recovery epoch/stage identity differs')
        expected_calls=8 if is_preflight else record['epoch']*302
        if snapshot['actual_optimizer_steps']!=expected_calls or snapshot['actual_batches']!=expected_calls or snapshot['protocol_sha256']!=sha256(out/'protocol.json') or snapshot['ema_updates']!=expected_calls:
            raise ValueError('Recovery snapshot update/protocol identity differs')
        for key in ('python_rng','numpy_rng','torch_rng','cuda_rng','scheduler_state','scaler_state'):
            if key not in snapshot:raise ValueError('Missing recovery RNG/scheduler state')
        state=snapshot['model_state']
        ema=snapshot['ema_state']
        if state.keys()!=source.keys() or ema.keys()!=source.keys():raise ValueError('Recovery model state keys differ')
        ema_fixed_changed=sum(not torch.equal(ema[k],v) for k,v in fixed.items())
        if (not is_preflight and ema_fixed_changed) or any(v.is_floating_point() and not torch.isfinite(v).all() for v in ema.values()):
            raise ValueError('Invalid/fixed EMA recovery state')
        if any(not torch.equal(state[k],v) for k,v in fixed.items()):raise ValueError('Snapshot fixed state changed')
        if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite online snapshot')
        counters=validate_optimizer_counters(snapshot['optimizer_state'],snapshot['actual_optimizer_steps'],previous_counters)
        previous_counters=counters
        recovery.append(dict(epoch=record['epoch'],sha256=record['sha256'],actual_optimizer_steps=snapshot['actual_optimizer_steps'],ema_fixed_state_enforced=not is_preflight,ema_fixed_changed_tensors=ema_fixed_changed,optimizer_parameter_step_counts=dict(Counter(counters.values()))))
    if len(recovery)!=(1 if is_preflight else 6):raise ValueError('Recovery snapshot inventory differs')
    checkpoints={}
    if not is_preflight:
        for name in ('best.pt','last.pt'):
            path=folder/'weights'/name;state=YOLO(str(path)).model.state_dict()
            if any(not torch.equal(state[k].cpu(),v) for k,v in fixed.items()):raise ValueError('Checkpoint fixed state changed')
            if sha256(path)!=complete['arms']['native']['checkpoints'][name]['sha256']:raise ValueError('Checkpoint identity differs')
            if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite saved checkpoint')
            checkpoints[name]=dict(sha256=sha256(path),fixed_tensors_verified=len(fixed),changed_head_weight_tensors=sum(k.startswith('model.23.') and k.endswith('.weight') and not torch.equal(v.cpu(),source[k].cpu()) for k,v in state.items()))
    result=dict(role='V30 preflight audit' if is_preflight else 'V30 full training audit',
        complete_sha256=sha256(complete_file),projection=scalar,retention=coverage,data_dependencies_verified=len(protocol['data_sha256']),
        runtime_sources_verified=len(protocol['source_sha256_by_file']),fixed_tensors_verified=len(fixed),recovery=recovery,
        checkpoints=checkpoints,independent_test=False,on_board=False)
    target=args.out or out/'independent_training_recheck.json'
    if target.exists():raise ValueError('Existing audit; inspect rather than overwrite')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

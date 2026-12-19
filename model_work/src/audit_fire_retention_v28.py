"""Audit V28 data membership, actual retention calls, frozen state and matched replay inputs."""
import argparse
import json
import math
from pathlib import Path
from audit_fire_native_v26 import audit_comparison,audit_training
from eval_fire_resolution_20261029 import read,sha
from fire_cross_scale_retention_v28 import preserve_paths

ROOT=Path(__file__).resolve().parents[2]


def check_retention(training):
    protocol=read(training/'protocol.json')
    parent=ROOT/'model_work/runs/fire-native-v26-20261117'
    if protocol['historical_control_sha256']!=sha(parent/'training_complete.json'):
        raise ValueError('V26 supervised-only control identity differs')
    for name,digest in protocol['source_sha256_by_file'].items():
        if sha(training/'source_snapshot'/name)!=digest:raise ValueError('Runtime training source snapshot changed')
    policy=protocol['retention']
    if policy!=dict(cls_gain=1.,box_gain=1.,size=640,student_second_pass_bn_updates=False,teacher_gradients=False):
        raise ValueError('Retention policy differs')
    data=Path('D:/SRTP_Datasets/fire_kitchen_source_v20_20261003')
    approved=preserve_paths(data,read(data/'build_manifest.json')['lineage'])
    paths=read(training/'retention_paths.json')
    if len(approved)!=970 or paths['paths']!=approved or paths['images']!=970:
        raise ValueError('Approved positive legacy membership differs')
    actual=read(training/'native/retention_audit.json')
    checks=actual['checks'];batches=actual['batches']
    if len(checks)!=6 or len(batches)!=1812:raise ValueError('Incomplete retention audit')
    for index,row in enumerate(checks,1):
        if (row['stage']!='epoch_end' or row['epoch']!=index or row['batches']!=302*index
                or row['eligible_images']!=970*index or not row['teacher_unchanged']
                or not row['teacher_gradients_absent'] or not row['student_second_pass_bn_unchanged']):
            raise ValueError('Teacher or second-forward audit differs')
    for row in batches:
        if (not 0<=row['preserved_images']<=row['total_images']<=8 or row['total_images']==0
                or not row['bn_unchanged'] or not math.isfinite(row['cls_kl']) or not math.isfinite(row['box_kl'])):
            raise ValueError('Invalid per-batch retention record')
        if row['preserved_images']==0 and (row['cls_kl']!=0 or row['box_kl']!=0):raise ValueError('Exempt batch has retention penalty')
    if sum(r['preserved_images'] for r in batches)!=5820 or sum(r['total_images'] for r in batches)!=14454:
        raise ValueError('Actual retention exposure counts differ')
    replay=read(training/'native/scale_batches.json');control=read(parent/'native/scale_batches.json')
    if len(replay)!=1812 or len(control)!=1812:raise ValueError('Replay inventory incomplete')
    per_key={key:sum(a[key]==b[key] for a,b in zip(replay,control)) for key in ('batch','epoch','image_count','size','files_sha256','augmented_input_sha256')}
    return dict(eligible_unique_train_images=970,eligible_actual_image_uses=5820,total_actual_image_uses=14454,
                teacher_and_second_forward_epoch_checks=6,runtime_sources_verified=len(protocol['source_sha256_by_file']),
                batch_records=1812,zero_eligible_batches=sum(r['preserved_images']==0 for r in batches),
                v26_replay_matches=per_key,all_augmented_inputs_identical_to_v26=all(v==1812 for v in per_key.values()),
                control_sha256=protocol['historical_control_sha256'],
                label_clarification_sha256=sha(training/'metadata_clarification.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',type=Path,required=True)
    p.add_argument('--comparison',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result=dict(comparison=audit_comparison(args.comparison),training=audit_training(args.training),retention=check_retention(args.training))
    with args.out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))

if __name__=='__main__':main()

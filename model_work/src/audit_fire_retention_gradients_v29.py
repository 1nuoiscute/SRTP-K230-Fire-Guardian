"""Independent scalar/provenance recheck of the fixed V29 gradient diagnostic."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'model_work/runs/fire-teacher-membership-v29-r2-20261117'
EXPECTED=[1,2,3,4,5,8,13,22,302]


def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a,b):
    if a is None or b is None:
        if a is not None or b is not None:raise ValueError('Undefined angle differs')
    elif not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-8):
        raise ValueError(f'Scalar differs: {a} versus {b}')


def recompute_pair(rows):
    if len(rows)!=66 or len({r['parameter'] for r in rows})!=66:raise ValueError('Gradient parameter inventory differs')
    for r in rows:
        a,b,d=(r[k] for k in ('supervised_sq','retention_sq','dot'))
        if any(not math.isfinite(v) for v in (a,b,d)) or a<0 or b<0 or abs(d)>math.sqrt(a*b)+1e-8:
            raise ValueError('Invalid per-parameter dot product')
    a2,b2,d=[math.fsum(r[k] for r in rows) for k in ('supervised_sq','retention_sq','dot')]
    a,b=math.sqrt(a2),math.sqrt(b2);total=math.sqrt(max(a2+b2+2*d,0))
    return dict(supervised_norm=a,retention_norm=b,dot=d,cosine=d/a/b if a and b else None,
        retention_to_supervised_norm=b/a if a else None,combined_norm=total,
        combined_clip10_scale=min(1.,10/total) if total else 1.,supervised_dot_combined=a2+d,retention_dot_combined=b2+d)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=read(args.out/'diagnostic_complete.json');plan=read(args.out/'plan.json')
    capture=read(args.capture/'capture_complete.json');capture_plan=read(args.capture/'plan.json')
    if result['plan_sha256']!=sha(args.out/'plan.json') or capture['plan_sha256']!=sha(args.capture/'plan.json'):
        raise ValueError('Plan changed')
    if plan['selected']!=EXPECTED or capture_plan['selected']!=EXPECTED or result['batches']!=9 or result['image_uses']!=65:
        raise ValueError('Frozen selection differs')
    if result['optimizer_calls']!=0 or capture['optimizer_calls']!=0 or capture['training_input_forward_calls']!=0:
        raise ValueError('No-update contract differs')
    for path,digest in plan['input_sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Frozen source changed: '+path)
    historical=[r for r in read(RUN/'native/scale_batches.json') if r['epoch']==1]
    if len(capture['replay'])!=302:raise ValueError('Missing epoch-one input replay')
    for row,old in zip(capture['replay'],historical):
        if any(row[k]!=old[k] for k in row):raise ValueError('Historical input mismatch')
    members={r['image']:r for r in read(RUN/'retention_membership.json')['rows']}
    pair_counts={};zero_support=Counter();table=[];max_error=0.
    for summary in result['results']:
        path=args.out/f'batch_{summary["batch"]:03d}.json'
        if result['record_sha256'][path.name]!=sha(path):raise ValueError('Detailed gradient record changed')
        row=read(path);old=historical[row['batch']-1]
        if any(row['historical_input'][k]!=old[k] for k in row['historical_input']):raise ValueError('Measured batch differs')
        expected=[name for name in old['files'] if name in members]
        if row['eligible']!=len(expected) or [s['file'] for s in row['support']]!=expected:
            raise ValueError('Retention membership differs')
        if row['origins']!=dict(Counter(members[n]['origin'] for n in expected)):
            raise ValueError('Origin inventory differs')
        if not all(row[k] for k in ('state_restored','teacher_unchanged','parameter_grad_fields_absent')):
            raise ValueError('Model state/gradient isolation check failed')
        if row['native_bn_changed_buffers']<=0 or row['gradient_additivity_max_abs_error']>3e-5:
            raise ValueError('Native BN or gradient additivity check failed')
        max_error=max(max_error,row['gradient_additivity_max_abs_error'])
        for key,field in [('retention_classification','classification_contribution'),('retention_geometry','geometry_contribution')]:
            close(row['losses'][key],math.fsum(s[field] for s in row['support']))
        for key,field in [('blue_retention_classification','classification_contribution'),('blue_retention_geometry','geometry_contribution')]:
            close(row['losses'][key],math.fsum(s[field] for s in row['support'] if s['origin']=='commons_reviewed_blue'))
        for s in row['support']:
            if s['geometry_mass']==0:
                zero_support[s['origin']]+=1
                if s['geometry_anchors']!=0 or s['geometry_contribution']!=0:raise ValueError('Unsupported geometry has contribution')
        if summary['losses']!=row['losses'] or summary['support']!=row['support']:raise ValueError('Compact losses/support differ')
        for name,pair in row['pairs'].items():
            recomputed=recompute_pair(pair['parameters'])
            for key,value in recomputed.items():
                close(value,pair['summary'][key]);close(value,summary['pairs'][name][key])
            counter=pair_counts.setdefault(name,Counter())
            cosine=recomputed['cosine']
            counter['undefined' if cosine is None else 'negative' if cosine<0 else 'nonnegative']+=1
            if row['eligible']==0 and recomputed['retention_norm']!=0:raise ValueError('Zero-mask gradient is nonzero')
        table.append(dict(batch=row['batch'],eligible=row['eligible'],pairs=summary['pairs']))
    failed=read(ROOT/'model_work/out/fire_retention_gradient_v29_diagnostic_20261117/plan.json')
    if failed['selected']!=plan['selected'] or failed['student_snapshot_sha256']!=plan['student_snapshot_sha256']:
        raise ValueError('Selection or model changed after partial-config failure')
    audit=dict(diagnostic_sha256=sha(args.out/'diagnostic_complete.json'),capture_complete_sha256=sha(args.capture/'capture_complete.json'),
        frozen_dependencies_verified=len(plan['input_sha256']),historical_augmented_batches_verified=302,
        detailed_records_verified=9,scalar_pairs_verified=45,per_pair_parameter_records=66,
        gradient_additivity_max_abs_error=max_error,sign_counts={k:dict(v) for k,v in pair_counts.items()},
        zero_teacher_geometry_uses_by_origin=dict(zero_support),selection_and_model_unchanged_after_first_failure=True,
        all_states_restored_record=True,optimizer_calls=0,independent_test=False,on_board=False,
        limits='Scalar audit of recorded gradients and runtime invariants; no independent event accuracy or AdamW trajectory claim.')
    dest=args.out/'independent_recheck.json'
    if dest.exists():raise ValueError('Existing audit; do not overwrite')
    dest.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

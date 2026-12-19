"""Independent scalar reconstruction and provenance check for the fixed V29 diagnostic."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a,b):
    if not math.isclose(a,b,rel_tol=3e-5,abs_tol=2e-6):
        raise ValueError(f'Scalar reconstruction differs: {a} versus {b}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    plan=read(args.out/'plan.json'); result=read(args.out/'diagnostic_complete.json')
    if result['plan_sha256']!=sha(args.out/'plan.json') or result['optimizer_calls']!=0:
        raise ValueError('Plan identity or no-training contract differs')
    if len(result['rows'])!=12:
        raise ValueError('Diagnostic inventory differs')
    if sorted(Counter(r['origin'] for r in result['rows']).values())!=[3,3,3,3]:
        raise ValueError('Not three images per origin')
    if [(r['image'],r['sha256'],r['origin']) for r in result['rows']] != [(r['image'],r['sha256'],r['origin']) for r in plan['selected']]:
        raise ValueError('Output does not match frozen selection')
    for path,digest in plan['input_sha256'].items():
        if sha(Path(path))!=digest:
            raise ValueError('Frozen input changed: '+path)
    reconstructed={}
    for name in ('classification','geometry'):
        rows=[r[name] for r in result['rows']]
        denom=max(sum(r['mass'] for r in rows),1.)
        total=sum(r['numerator'] for r in rows)/denom
        equal=sum(r['numerator']/max(r['mass'],1.) for r in rows)/len(rows)
        close(denom,result['losses'][name]['denominator'])
        close(total,result['losses'][name]['global_loss'])
        close(equal,result['losses'][name]['equal_image_mean_loss'])
        for r in rows:
            if any(not math.isfinite(r[k]) for k in ('mass','numerator','per_image_loss','global_coefficient','global_contribution')):
                raise ValueError('Nonfinite response')
            close(r['per_image_loss'],r['numerator']/max(r['mass'],1.))
            close(r['global_coefficient'],max(r['mass'],1.)/denom)
            close(r['global_contribution'],r['numerator']/denom)
        for origin,groups in result['grouped'].items():
            group=[r[name] for r in result['rows'] if r['origin']==origin]
            for key,column in [('mass','mass'),('global_coefficient','global_coefficient'),('global_loss_contribution','global_contribution')]:
                close(groups[name][key],sum(r[column] for r in group))
            close(groups[name]['equal_image_loss_contribution'],sum(r['per_image_loss'] for r in group)/12)
        reconstructed[name]=dict(global_loss=total,equal_image_mean_loss=equal)
    first=ROOT/'model_work/out/fire_retention_mass_v29_diagnostic_20261117/plan.json'
    if read(first)['selected']!=plan['selected']:
        raise ValueError('Fixed selection changed after decode failure')
    blue_file=ROOT/'docs/blue_diagnostic_primary_boxes_20260930.json'
    train_files=[Path('D:/SRTP_Datasets/fire_semantic_extension_v17_20261003/build_manifest.json'),
                 Path('D:/SRTP_Datasets/fire_kitchen_source_v20_20261003/build_manifest.json')]
    blue_matches={}
    for b in read(blue_file):
        blue_matches[b['slug']]={}
        for file in train_files:
            rows=read(file)['lineage']
            hits=[r['image'] for r in rows if r['sha256']==b['sha256'] or r.get('source_page')==b['source_page'] or r.get('source_group')==b['source_page']]
            blue_matches[b['slug']][file.parent.name]=hits
    audit=dict(diagnostic_sha256=sha(args.out/'diagnostic_complete.json'),frozen_files_verified=len(plan['input_sha256']),
        scalar_reconstruction=reconstructed,selection_unchanged_after_decode_failure=True,
        blue_diagnostic_exact_train_matches=blue_matches,
        provenance_inputs_sha256={str(p):sha(p) for p in [blue_file,*train_files]},
        limits='SHA and recorded source URL matching only; does not rule out derivatives or unrecorded related scenes.',
        model_states_unchanged_record=result['model_states_unchanged'],independent_test=False,on_board=False)
    dest=args.out/'independent_recheck.json'
    if dest.exists():
        raise ValueError('Existing audit; do not overwrite')
    dest.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Independent scalar, frozen-source and provenance audit passed')


if __name__=='__main__':
    main()

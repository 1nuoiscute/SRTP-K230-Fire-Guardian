"""Recompute all fixed comparison counts and bind V30 training/AP identities."""
import argparse
import json
import math
from pathlib import Path
from data_integrity import sha256
from audit_fire_native_v26 import audit_comparison


def read(p):return json.loads(p.read_text(encoding='utf8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--comparison',type=Path,required=True)
    parser.add_argument('--ap',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise ValueError('Existing result audit')
    training=read(args.training/'independent_training_recheck.json')
    complete=read(args.training/'training_complete.json')
    if training['complete_sha256']!=sha256(args.training/'training_complete.json') or training['role']!='V30 full training audit':
        raise ValueError('Final training audit identity differs')
    if training['projection']['steps']!=1812 or not training['projection']['paired_augmented_inputs_equal']:
        raise ValueError('Training update/input audit incomplete')
    counts=audit_comparison(args.comparison)
    if counts['models']!=27:raise ValueError('Expected 23 historical plus four new configurations')
    plan=read(args.comparison/'plan.json')
    ap=read(args.ap/'legacy_ap_complete.json');ap_plan=read(args.ap/'plan.json')
    if ap['plan_sha256']!=sha256(args.ap/'plan.json') or ap['inputs']!=286 or ap['independent_test'] or ap['on_board']:
        raise ValueError('Old AP regression identity/role differs')
    for path,digest in ap_plan['input_sha256'].items():
        if sha256(Path(path))!=digest:raise ValueError('AP dependency changed: '+path)
    for name in ('best','last'):
        checkpoint=name+'.pt';digest=complete['arms']['native']['checkpoints'][checkpoint]['sha256']
        if training['checkpoints'][checkpoint]['sha256']!=digest or plan['models']['v30_'+name]['expected_sha256']!=digest or ap['models'][name]['weights_sha256']!=digest:
            raise ValueError('Training, prediction and AP model identities differ')
        if read(args.ap/name/'metrics_summary.json')!=ap['models'][name]:raise ValueError('AP summary differs')
        for field in ('precision','recall','map50','map50_95'):
            value=ap['models'][name][field]
            if not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid AP metric')
    result=dict(comparison=counts,training_audit_sha256=sha256(args.training/'independent_training_recheck.json'),
        training_projection=training['projection'],retention=training['retention'],
        old_ap=dict(complete_sha256=sha256(args.ap/'legacy_ap_complete.json'),inputs=286,model_identities_bound=True,
                    frozen_dependencies_verified=len(ap_plan['input_sha256']),metrics_recomputed_independently=False),
        independent_test=False,on_board=False,limits='Comparison counts independently recomputed; old AP metadata/identity verified, not a second AP implementation.')
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

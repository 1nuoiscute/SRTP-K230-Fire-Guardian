"""Independently check V27 state selection, artifact hashes and all comparison counts."""
import argparse
import json
from pathlib import Path
import torch
from ultralytics import YOLO
from audit_fire_native_v26 import audit_comparison
from eval_fire_resolution_20261029 import read,sha

ROOT=Path(__file__).resolve().parents[2]


def audit(folder):
    plan=read(folder/'plan.json');models=read(folder/'weights/models.json')
    base=ROOT/'model_work/runs/fire-frozen-flame-head-v18-20261003/weights/last.pt'
    adapted=ROOT/'model_work/runs/fire-native-v26-20261117/native/weights/best.pt'
    a,b=[YOLO(str(p)).model.state_dict() for p in (base,adapted)]
    checked={}
    for name,m in models.items():
        if sha(m['weights'])!=m['expected_sha256']:raise ValueError('Candidate hash differs')
        if m!=plan['models'][name]:raise ValueError('Candidate registration differs')
        if sha(base)!=m['metadata']['base_sha256'] or sha(adapted)!=m['metadata']['adapted_sha256']:
            raise ValueError('Endpoint hash differs')
        live=YOLO(m['weights']).model.state_dict();fixed_count=0;changes=0
        if live.keys()!=a.keys() or a.keys()!=b.keys():raise ValueError('State keys differ')
        for key,value in live.items():
            fixed=not key.startswith('model.23.') or '.dfl.' in key
            bn=key.startswith('model.23.') and key.rsplit('.',1)[-1] in ('running_mean','running_var','num_batches_tracked')
            spec=m['metadata']['spec']
            if fixed:
                fixed_count+=1
                if not torch.equal(a[key],b[key]):raise ValueError('Fixed endpoint differs')
                expected=a[key]
            elif spec=='v26_parameters_v18_bn':expected=a[key] if bn else b[key]
            elif spec=='v18_parameters_v26_bn':expected=b[key] if bn else a[key]
            elif spec=='head_half':
                expected=torch.lerp(a[key].float(),b[key].float(),.5).to(a[key].dtype) if a[key].is_floating_point() else a[key]
            else:raise ValueError('Unexpected state specification')
            if not torch.equal(value,expected):raise ValueError('Unexpected state selection: '+key)
            changes+=not torch.equal(value,a[key])
        checked[name]=dict(fixed_tensors=fixed_count,all_state_tensors_checked=len(live),changed_from_base=changes,expected_state_equal=True,sha256=m['expected_sha256'])
    ap=read(folder/'legacy_ap_complete.json')
    for name,row in ap['models'].items():
        if sha(row['weights'])!=row['weights_sha256']:raise ValueError('AP checkpoint differs')
        if name in models and models[name]['expected_sha256']!=row['weights_sha256']:raise ValueError('AP uses another model')
    return dict(comparison=audit_comparison(folder),state=checked,legacy_ap_models=len(ap['models']),legacy_ap_sha256=sha(folder/'legacy_ap_complete.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();result=audit(args.comparison)
    with args.out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))

if __name__=='__main__':main()

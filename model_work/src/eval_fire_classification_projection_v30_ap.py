"""Old exposed 286-image AP regression for V30; not an independent acceptance set."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from data_integrity import sha256
from eval_fire_resolution_20261029 import records

ROOT=Path(__file__).resolve().parents[2]
DATA=Path('D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927/data.yaml')


def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def main():
    import yaml
    import torch
    from ultralytics import YOLO
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise ValueError('Existing AP output')
    done=read(args.comparison/'comparison_complete.json');plan=read(args.comparison/'plan.json')
    if done['plan_sha256']!=sha256(args.comparison/'plan.json') or done['predictions_sha256']!=sha256(args.comparison/'predictions.jsonl'):
        raise ValueError('Complete comparison changed')
    source=records(args.comparison/'predictions.jsonl');legacy=[r for r in source if r['kind']=='legacy']
    config=yaml.safe_load(DATA.read_text(encoding='utf8'))
    image_dir=Path(config['path'])/config['test']
    names={str(p.resolve()) for p in image_dir.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')}
    if len(legacy)!=286 or names!={str(Path(r['image']).resolve()) for r in legacy}:
        raise ValueError('AP split does not match fixed old 286 images')
    frozen=dict(plan['input_sha256']);frozen[str(DATA)]=sha256(DATA)
    frozen[str(args.comparison/'comparison_complete.json')]=sha256(args.comparison/'comparison_complete.json')
    frozen[str(Path(__file__))]=sha256(Path(__file__))
    args.out.mkdir(parents=True)
    ap_config=dict(split='test',imgsz=640,batch=4,device=0,workers=0,plots=False,conf=.001,iou=.6,max_det=300,half=False,rect=True)
    write(args.out/'plan.json',dict(role=__doc__,input_sha256=frozen,configuration=ap_config,independent_test=False,on_board=False))
    (args.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    results={};torch.set_num_threads(2)
    for name in ('best','last'):
        meta=plan['models']['v30_'+name];weights=Path(meta['weights'])
        if sha256(weights)!=meta['expected_sha256']:raise ValueError('Model changed before AP regression')
        metric=YOLO(str(weights)).val(data=str(DATA),project=str(args.out),name=name,exist_ok=False,**ap_config)
        value=dict(weights_sha256=meta['expected_sha256'],precision=float(metric.box.mp),recall=float(metric.box.mr),
            map50=float(metric.box.map50),map50_95=float(metric.box.map))
        write(args.out/name/'metrics_summary.json',value);results[name]=value
    for path,digest in frozen.items():
        if sha256(Path(path))!=digest:raise ValueError('AP dependency changed: '+path)
    write(args.out/'legacy_ap_complete.json',dict(role=__doc__,plan_sha256=sha256(args.out/'plan.json'),
        models=results,inputs=286,independent_test=False,on_board=False,completed_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(results,ensure_ascii=False))


if __name__=='__main__':main()

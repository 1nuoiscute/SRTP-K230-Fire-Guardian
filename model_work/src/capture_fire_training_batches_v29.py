"""Replay V29 epoch-one augmentation exactly; cache nine frozen batches without updates."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

from data_integrity import sha256
from train_fire_teacher_membership_v29 import ROOT, START, START_SHA, DATA, verify_data
from teacher_positive_membership_v29 import freeze_teacher_membership

RUN=ROOT/'model_work/runs/fire-teacher-membership-v29-r2-20261117'
EXPECTED=[1,2,3,4,5,8,13,22,302]


def read(path):return json.loads(path.read_text(encoding='utf8'))
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def fingerprint(batch):
    digest=hashlib.sha256()
    for key in ('img','batch_idx','cls','bboxes'):
        value=batch[key].detach().cpu().contiguous()
        digest.update(key.encode());digest.update(str(tuple(value.shape)).encode());digest.update(value.numpy().tobytes())
    files=[str(Path(p).resolve()) for p in batch['im_file']]
    return dict(files_sha256=hashlib.sha256('\n'.join(files).encode()).hexdigest(),
                augmented_input_sha256=digest.hexdigest())


def select_batches(batches,members):
    groups={}
    for source in ('commons_reviewed_blue','reviewed_flame','reviewed_old_video','only_legacy','zero_retention'):
        hits=[]
        for row in batches:
            origins=[members[n]['origin'] for n in row['files'] if n in members]
            ok=(not origins if source=='zero_retention' else bool(origins) and set(origins)=={'legacy_train'}
                if source=='only_legacy' else source in origins)
            if ok:hits.append(row['batch'])
        count=1 if source=='zero_retention' else 2
        if len(hits)<count:raise ValueError('Missing prespecified stratum')
        groups[source]=hits[:count]
    return sorted({v for values in groups.values() for v in values}),groups


def seed_epoch(dataset,seed):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    seen=set();seeded=[]
    def reset(transform):
        if transform is None or id(transform) in seen:return
        seen.add(id(transform));setter=getattr(transform,'set_random_seed',None)
        if callable(setter):setter(seed);seeded.append(type(transform).__name__)
        children=getattr(transform,'transforms',[])
        if isinstance(children,(list,tuple)):
            for child in children:reset(child)
        reset(getattr(transform,'transform',None))
    reset(dataset.transforms)
    return seeded


def main():
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.nn.tasks import load_checkpoint
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise ValueError('Existing capture; do not overwrite')
    frozen=verify_data();membership=freeze_teacher_membership(DATA,START);frozen.update(membership['input_sha256'])
    history=read(RUN/'native/scale_batches.json');epoch=[r for r in history if r['epoch']==1]
    members={r['image']:r for r in membership['rows']}
    selected,groups=select_batches(epoch,members)
    if selected!=EXPECTED or len(epoch)!=302:raise ValueError('Frozen historical batch inventory changed')
    for path in (RUN/'protocol.json',RUN/'native/scale_batches.json',RUN/'retention_membership.json',Path(__file__),
                 ROOT/'model_work/docs/FIRE_RETENTION_GRADIENT_V29_PROTOCOL_20261117.md'):
        frozen[str(path)]=sha256(path)
    args.out.mkdir(parents=True);(args.out/'batches').mkdir();(args.out/'source_snapshot').mkdir()
    (args.out/'source_snapshot'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    plan=dict(role='Exact historical augmented-input replay, no optimizer updates',selected=selected,strata=groups,
        historical_batches=[r for r in epoch if r['batch'] in selected],input_sha256=frozen,
        source_sha256=START_SHA,training_input_forward_calls=0,optimizer_calls=0,
        independent_test=False,on_board=False,reserved_sources_used=False,quarantined_sources_used=False,
        started_utc=datetime.now(timezone.utc).isoformat())
    write(args.out/'plan.json',plan)
    torch.set_num_threads(2)
    wrapper=YOLO(str(START))
    config=dict(read(RUN/'protocol.json')['config'],model=str(START),task='detect',mode='train',
                project=str(args.out/'loader'),name='native',exist_ok=False)
    trainer=DetectionTrainer(overrides=config)
    weights,_=load_checkpoint(str(START));trainer.model=trainer.get_model(weights=weights,cfg=wrapper.model.yaml)
    trainer._setup_train()
    def forbidden(*a,**k):raise RuntimeError('Optimizer update forbidden in input replay')
    trainer.optimizer.step=forbidden
    trainer.epoch=0
    seeded=seed_epoch(trainer.train_loader.dataset,20261029)
    if seeded!=read(RUN/'native/augmentation_seed_audit.json')[0]['nested_seeded']:
        raise ValueError('Nested augmentation RNG differs')
    trainer._model_train()
    records=[];archives=[];retained=Counter()
    for index,raw in enumerate(trainer.train_loader,1):
        expected=epoch[index-1]
        image_uint8=raw['img'].clone() if index in selected else None
        batch=trainer.preprocess_batch(raw)
        actual=fingerprint(batch)
        if any(actual[k]!=expected[k] for k in actual) or [Path(p).name for p in batch['im_file']]!=expected['files']:
            write(args.out/'replay_failed.json',dict(batch=index,actual=actual,expected=expected))
            raise ValueError('Historical augmented-input replay mismatch at batch '+str(index))
        records.append(dict(batch=index,**actual))
        retained.update(members[n]['origin'] for n in expected['files'] if n in members)
        if index in selected:
            if image_uint8.dtype!=torch.uint8:raise ValueError('Expected original uint8 loader image')
            payload=dict(img_uint8=image_uint8,batch={k:batch[k].detach().cpu().clone() for k in ('batch_idx','cls','bboxes')},
                         im_file=list(batch['im_file']),historical=expected)
            path=args.out/'batches'/f'batch_{index:03d}.pt'
            with path.open('xb') as stream:torch.save(payload,stream)
            archives.append(dict(batch=index,file=path.name,sha256=sha256(path),images=len(batch['im_file'])))
            del payload
        del batch,raw,image_uint8
        if index%25==0:print(f'Replayed {index}/302 exact augmented batches',flush=True)
    if len(records)!=302 or sum(x['images'] for x in archives)!=65:
        raise ValueError('Incomplete replay/capture')
    for path,digest in frozen.items():
        if sha256(Path(path))!=digest:raise ValueError('Frozen input changed: '+path)
    write(args.out/'capture_complete.json',dict(plan_sha256=sha256(args.out/'plan.json'),replayed_batches=302,
        replayed_image_uses=2409,retained_uses_by_origin=dict(retained),selected_batches=archives,replay=records,
        optimizer_calls=0,training_input_forward_calls=0,input_files_verified=len(frozen),
        historical_augmented_pixels_and_labels_equal=True,independent_test=False,on_board=False,
        completed_utc=datetime.now(timezone.utc).isoformat()))
    print('Captured 9 batches / 65 image uses; all 302 historical augmented batches match',flush=True)


if __name__=='__main__':main()

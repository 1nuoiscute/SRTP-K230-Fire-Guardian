"""Local loss-gradient diagnostic on exact V29 augmented batches, without optimizer updates."""
import argparse
import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

from data_integrity import sha256
from train_fire_teacher_membership_v29 import ROOT, START, START_SHA
from capture_fire_training_batches_v29 import RUN, EXPECTED, fingerprint, read, write

SNAPSHOT=RUN/'native/recovery/epoch_06_pre_validation.pt'
SNAPSHOT_SHA='d3a9306d995a0ccf71ca39d679a4dfec5eb29cb0fe76c50134895b1be99d1295'


def summarize_pair(a2,b2,dot):
    if any(not math.isfinite(x) for x in (a2,b2,dot)) or a2<0 or b2<0:
        raise ValueError('Invalid gradient scalar statistics')
    a,b=math.sqrt(a2),math.sqrt(b2)
    cosine=dot/(a*b) if a and b else None
    if cosine is not None and abs(cosine)>1+1e-6:raise ValueError('Invalid cosine')
    combined=math.sqrt(max(a2+b2+2*dot,0))
    return dict(supervised_norm=a,retention_norm=b,dot=dot,cosine=cosine,
        retention_to_supervised_norm=b/a if a else None,combined_norm=combined,
        combined_clip10_scale=min(1.,10/combined) if combined else 1.,
        supervised_dot_combined=a2+dot,retention_dot_combined=b2+dot)


def subset_terms(student,teacher,indices,reg_max):
    import torch
    import torch.nn.functional as F
    target_logits=teacher['scores'].detach().float();target=target_logits.sigmoid()
    cls=(F.binary_cross_entropy_with_logits(student['scores'].float(),target,reduction='none')-
         F.binary_cross_entropy_with_logits(target_logits,target,reduction='none')).sum((1,2))
    confidence=target[:,0]*(target[:,0]>.05);b,anchors=confidence.shape
    log_p=student['boxes'].float().reshape(b,4,reg_max,anchors).log_softmax(2)
    log_q=teacher['boxes'].detach().float().reshape(b,4,reg_max,anchors).log_softmax(2)
    box=((log_q.exp()*(log_q-log_p)).sum(2).mean(1)*confidence).sum(1)
    # Preserve the ORIGINAL whole eligible-batch denominators for a true additive subset.
    return cls[indices].sum()/target.sum().clamp_min(1),box[indices].sum()/confidence.sum().clamp_min(1)


def gradient(loss,parameters,retain_graph=True):
    import torch
    if not loss.requires_grad:return [torch.zeros_like(p) for p in parameters]
    values=torch.autograd.grad(loss,parameters,allow_unused=True,retain_graph=retain_graph)
    result=[torch.zeros_like(p) if g is None else g.detach() for p,g in zip(parameters,values)]
    if any(not torch.isfinite(g).all() for g in result):raise ValueError('Nonfinite gradient')
    return result


def pair_record(names,left,right):
    rows=[]
    for name,a,b in zip(names,left,right):
        x,y=a.double(),b.double()
        rows.append(dict(parameter=name,supervised_sq=float(x.square().sum()),
            retention_sq=float(y.square().sum()),dot=float((x*y).sum())))
    values=[sum(row[k] for row in rows) for k in ('supervised_sq','retention_sq','dot')]
    return dict(summary=summarize_pair(*values),parameters=rows)


def resolved_hyperparameters(path):
    import yaml
    values=yaml.safe_load(path.read_text(encoding='utf8'))
    if any(k not in values for k in ('box','cls','dfl','cls_pw','nbs')):
        raise ValueError('Need resolved historical args, not partial launch overrides')
    if (values['box'],values['cls'],values['dfl'],values['cls_pw'],values['nbs'])!=(7.5,.5,1.5,0.,8):
        raise ValueError('Historical loss gains differ from the fixed protocol')
    return SimpleNamespace(**values)


def main():
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.loss import v8DetectionLoss
    from fire_teacher_loss import retention_terms
    from fire_cross_scale_retention_v28 import frozen_bn_forward
    from diagnose_fire_retention_mass_v29 import mass_breakdown
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise ValueError('Existing diagnostic output')
    captured=read(args.capture/'capture_complete.json');capture_plan=read(args.capture/'plan.json')
    if captured['plan_sha256']!=sha256(args.capture/'plan.json') or not captured['historical_augmented_pixels_and_labels_equal']:
        raise ValueError('Capture does not match historical inputs')
    if [r['batch'] for r in captured['selected_batches']]!=EXPECTED:
        raise ValueError('Fixed batch selection changed')
    frozen=dict(capture_plan['input_sha256'])
    for path in (SNAPSHOT,START,RUN/'native/args.yaml',args.capture/'capture_complete.json',args.capture/'plan.json',Path(__file__),
                 Path(__file__).with_name('fire_teacher_loss.py'),Path(__file__).with_name('fire_cross_scale_retention_v28.py'),
                 Path(__file__).with_name('diagnose_fire_retention_mass_v29.py')):
        frozen[str(path)]=sha256(path)
    if sha256(SNAPSHOT)!=SNAPSHOT_SHA or sha256(START)!=START_SHA:raise ValueError('Frozen model changed')
    for row in captured['selected_batches']:
        path=args.capture/'batches'/row['file']
        if sha256(path)!=row['sha256']:raise ValueError('Captured batch bytes changed')
        frozen[str(path)]=row['sha256']
    for path,digest in frozen.items():
        if sha256(Path(path))!=digest:raise ValueError('Dependency changed: '+path)
    args.out.mkdir(parents=True);(args.out/'source_snapshot').mkdir()
    for name in (Path(__file__).name,'fire_teacher_loss.py','fire_cross_scale_retention_v28.py','diagnose_fire_retention_mass_v29.py'):
        (args.out/'source_snapshot'/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    write(args.out/'plan.json',dict(role='Historical augmented batches at frozen live epoch-six endpoint; local diagnostic',
        input_sha256=frozen,selected=EXPECTED,student_snapshot_sha256=SNAPSHOT_SHA,teacher_sha256=START_SHA,
        native_bn_updates_temporarily=True,second_pass_bn_updates=False,reset_state_between_batches=True,
        optimizer_calls=0,independent_test=False,on_board=False,started_utc=datetime.now(timezone.utc).isoformat()))
    torch.set_num_threads(2)
    snapshot=torch.load(SNAPSHOT,map_location='cpu',weights_only=False)
    if snapshot['epoch']!=6 or snapshot['actual_optimizer_steps']!=1812:raise ValueError('Wrong online endpoint')
    initial={k:v.clone() for k,v in snapshot['model_state'].items()};del snapshot
    core=YOLO(str(START)).model.float().cuda()
    core.load_state_dict(initial,strict=True)
    core.args=resolved_hyperparameters(RUN/'native/args.yaml')
    if getattr(core.args,'cls_pw',0)!=0:raise ValueError('Unexpected class weighting')
    core.class_weights=None
    for name,p in core.named_parameters():p.requires_grad_(name.startswith('model.23.') and '.dfl.' not in name)
    names=[n for n,p in core.named_parameters() if p.requires_grad];parameters=[p for p in core.parameters() if p.requires_grad]
    if len(names)!=66:raise ValueError('Trainable head inventory differs')
    teacher=copy.deepcopy(YOLO(str(START)).model.model[23]).float().cuda().eval().requires_grad_(False)
    teacher_initial={k:v.cpu().clone() for k,v in teacher.state_dict().items()}
    members={r['image']:r for r in read(RUN/'retention_membership.json')['rows']}
    criterion=v8DetectionLoss(core)
    records=[]
    for row in captured['selected_batches']:
        core.load_state_dict(initial,strict=True);core.train()
        for module in core.model[:23]:
            for child in module.modules():
                if isinstance(child,torch.nn.BatchNorm2d):child.eval()
        payload=torch.load(args.capture/'batches'/row['file'],map_location='cpu',weights_only=True)
        batch={k:v.cuda() for k,v in payload['batch'].items()}
        batch.update(img=payload['img_uint8'].cuda().float()/255.,im_file=payload['im_file'])
        actual=fingerprint(batch)
        if any(actual[k]!=payload['historical'][k] for k in actual):raise ValueError('Restored input differs')
        eligible=[i for i,p in enumerate(batch['im_file']) if Path(p).name in members]
        origins=[members[Path(batch['im_file'][i]).name]['origin'] for i in eligible]
        size=len(batch['im_file'])
        native=core.predict(batch['img'])
        supervised_vector,items=criterion(native,batch)
        scls=supervised_vector[1];sbox=supervised_vector[0]+supervised_vector[2]
        zero=parameters[0].sum()*0
        rcls=rbox=blue_cls=blue_box=zero
        masses={};support=[]
        if eligible:
            images=torch.nn.functional.interpolate(batch['img'][eligible],size=(640,640),mode='bilinear',align_corners=False)
            with frozen_bn_forward(core):retained=core.predict(images)
            with torch.no_grad():target=teacher.forward_head([x.detach() for x in retained['feats']],**teacher.one2many)
            preserve=torch.ones(len(eligible),device='cuda',dtype=torch.bool)
            cls,box=retention_terms(retained,target,preserve,criterion.reg_max)
            rcls,rbox=cls*size,box*size
            masses=mass_breakdown(retained,target,criterion.reg_max)
            blue=[i for i,source in enumerate(origins) if source=='commons_reviewed_blue']
            if blue:
                bc,bb=subset_terms(retained,target,blue,criterion.reg_max);blue_cls,blue_box=bc*size,bb*size
            for i,source in enumerate(origins):
                support.append(dict(file=Path(batch['im_file'][eligible[i]]).name,origin=source,
                    classification_mass=masses['classification']['mass'][i],geometry_mass=masses['geometry']['mass'][i],
                    geometry_anchors=masses['geometry']['above_005_anchors'][i],
                    classification_contribution=masses['classification']['global_contribution'][i]*size,
                    geometry_contribution=masses['geometry']['global_contribution'][i]*size))
        gs_cls=gradient(scls,parameters);gs_box=gradient(sbox,parameters)
        gr_cls=gradient(rcls,parameters);gr_box=gradient(rbox,parameters)
        gb_cls=gradient(blue_cls,parameters);gb_box=gradient(blue_box,parameters)
        gs=[a+b for a,b in zip(gs_cls,gs_box)];gr=[a+b for a,b in zip(gr_cls,gr_box)]
        gb=[a+b for a,b in zip(gb_cls,gb_box)]
        direct=gradient(scls+sbox+rcls+rbox,parameters,retain_graph=False)
        errors=[float((a+b-c).abs().max()) for a,b,c in zip(gs,gr,direct)]
        if any(not torch.allclose(a+b,c,atol=3e-5,rtol=3e-4) for a,b,c in zip(gs,gr,direct)):
            raise ValueError('Component gradients do not sum to direct total gradient')
        changed=[k for k,v in core.state_dict().items() if not torch.equal(v.cpu(),initial[k])]
        if not changed or any(not k.startswith('model.23.') or not k.endswith(('.running_mean','.running_var','.num_batches_tracked')) for k in changed):
            raise ValueError('Unexpected native forward state mutation')
        if any(p.grad is not None for p in core.parameters()) or any(p.grad is not None for p in teacher.parameters()):
            raise ValueError('autograd.grad unexpectedly accumulated parameter gradients')
        core.load_state_dict(initial,strict=True)
        if any(not torch.equal(v.cpu(),initial[k]) for k,v in core.state_dict().items()):raise ValueError('State restore failed')
        if any(not torch.equal(v.cpu(),teacher_initial[k]) for k,v in teacher.state_dict().items()):raise ValueError('Teacher state changed')
        pairs=dict(all=pair_record(names,gs,gr),classification=pair_record(names,gs_cls,gr_cls),
            geometry=pair_record(names,gs_box,gr_box),blue_retention_vs_full_supervision=pair_record(names,gs,gb),
            blue_classification_vs_full_supervised_classification=pair_record(names,gs_cls,gb_cls))
        if not eligible and any(pairs[k]['summary']['retention_norm']!=0 for k in pairs):raise ValueError('Zero-mask retention gradient is not zero')
        record=dict(batch=row['batch'],images=size,eligible=len(eligible),origins=dict(Counter(origins)),
            historical_input=actual,losses=dict(supervised_classification=float(scls.detach()),supervised_geometry_dfl=float(sbox.detach()),
            retention_classification=float(rcls.detach()),retention_geometry=float(rbox.detach()),
            blue_retention_classification=float(blue_cls.detach()),blue_retention_geometry=float(blue_box.detach())),
            support=support,pairs=pairs,gradient_additivity_max_abs_error=max(errors),
            native_bn_changed_buffers=len(changed),state_restored=True,teacher_unchanged=True,parameter_grad_fields_absent=True)
        records.append(record);write(args.out/f'batch_{row["batch"]:03d}.json',record)
        print(json.dumps(dict(batch=row['batch'],eligible=len(eligible),all=pairs['all']['summary'],classification=pairs['classification']['summary'])),flush=True)
        del payload,batch,native,supervised_vector,scls,sbox,rcls,rbox,blue_cls,blue_box,zero
        if eligible:del images,retained,target,preserve,cls,box
        del gs_cls,gs_box,gr_cls,gr_box,gb_cls,gb_box,gs,gr,gb,direct
        torch.cuda.empty_cache()
    for path,digest in frozen.items():
        if sha256(Path(path))!=digest:raise ValueError('Frozen input changed during diagnostic')
    write(args.out/'diagnostic_complete.json',dict(plan_sha256=sha256(args.out/'plan.json'),batches=len(records),image_uses=sum(r['images'] for r in records),
        results=[dict(batch=r['batch'],images=r['images'],eligible=r['eligible'],losses=r['losses'],
            pairs={name:value['summary'] for name,value in r['pairs'].items()},support=r['support']) for r in records],
        record_sha256={f'batch_{r["batch"]:03d}.json':sha256(args.out/f'batch_{r["batch"]:03d}.json') for r in records},
        trainable_parameters=len(names),optimizer_calls=0,input_files_verified=len(frozen),
        historical_inputs_match=True,all_states_restored=True,teacher_unchanged=True,gradient_additivity_verified=True,
        independent_test=False,on_board=False,limits='Frozen online endpoint on historical augmented inputs, not historical step gradients or AdamW updates.',
        completed_utc=datetime.now(timezone.utc).isoformat()))
    print('Nine-batch local gradient diagnostic complete; no optimizer updates',flush=True)


if __name__=='__main__':main()

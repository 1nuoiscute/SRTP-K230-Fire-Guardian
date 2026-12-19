"""Project only native classification gradients that oppose classification retention."""
import hashlib
import math
from pathlib import Path
import torch
from ultralytics.utils.loss import v8DetectionLoss
from fire_cross_scale_retention_v28 import CrossScaleRetentionLoss, frozen_bn_forward
from fire_teacher_loss import retention_terms


def inner(left,right):
    return sum(float((a.detach().double()*b.detach().double()).sum()) for a,b in zip(left,right))


def projection_plan(supervised,retained):
    if len(supervised)!=len(retained) or not supervised:raise ValueError('Gradient inventories differ')
    for a,b in zip(supervised,retained):
        if a.shape!=b.shape or a.dtype!=b.dtype or not a.is_floating_point() or not b.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError('Gradient shape/dtype/nonfinite mismatch')
    s2=inner(supervised,supervised);r2=inner(retained,retained);dot=inner(supervised,retained)
    alpha=-dot/r2 if dot<0 and r2>0 else 0.
    if not math.isfinite(alpha):raise ValueError('Nonfinite projection coefficient')
    corrected=[a+b*alpha for a,b in zip(supervised,retained)]
    if any(not torch.isfinite(v).all() for v in corrected):raise ValueError('Nonfinite projected gradient')
    after_dot=inner(corrected,retained)
    tolerance=max(1e-8,3e-6*math.sqrt(s2*r2))
    if after_dot < -tolerance:raise ValueError('Projection did not remove conflicting component')
    return corrected,dict(supervised_sq=s2,retention_sq=r2,dot_before=dot,dot_after=after_dot,
        alpha=alpha,projected=alpha>0,cosine_before=dot/math.sqrt(s2*r2) if s2 and r2 else None,
        residual_tolerance=tolerance)


def gradient_state_digest(named):
    digest=hashlib.sha256()
    for name,p in named:
        digest.update(name.encode())
        if p.grad is None:digest.update(b'NONE')
        else:
            value=p.grad.detach().cpu().contiguous()
            digest.update(str(value.dtype).encode());digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def grad(loss,parameters):
    values=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
    return [torch.zeros_like(p) if v is None else v.detach() for p,v in zip(parameters,values)]


class ClassificationProjectionLoss(CrossScaleRetentionLoss):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.class_named=[(n,p) for n,p in self.core.named_parameters() if p.requires_grad and n.startswith('model.23.cv3.')]
        if len(self.class_named)!=42:raise ValueError('Expected 42 classification parameters')
        self.parameters=[p for _,p in self.class_named]
        self.pending=None;self.projection_records=[]

    def loss(self,preds,batch):
        total,items=v8DetectionLoss.loss(self,preds,batch)
        if not self.core.training:return total,items
        if self.pending is not None:raise RuntimeError('Previous batch projection not consumed')
        chosen=[i for i,path in enumerate(batch['im_file']) if str(Path(path).resolve()) in self.paths]
        if not chosen:
            self.samples.append(dict(preserved_images=0,total_images=len(batch['im_file']),cls_kl=0.,box_kl=0.,bn_unchanged=True))
            self.pending=dict(eligible=0)
            return total,items
        images=torch.nn.functional.interpolate(batch['img'][chosen],size=(640,640),mode='bilinear',align_corners=False)
        with frozen_bn_forward(self.core):student=self.core.predict(images)
        if not isinstance(student,dict) or student['scores'].shape[0]!=len(chosen):raise RuntimeError('Raw-output contract differs')
        with torch.no_grad():teacher=self.teacher.forward_head([x.detach() for x in student['feats']],**self.teacher.one2many)
        preserve=torch.ones(len(chosen),device=images.device,dtype=torch.bool)
        cls,box=retention_terms(student,teacher,preserve,self.reg_max)
        if not torch.isfinite(cls) or not torch.isfinite(box):raise RuntimeError('Nonfinite retention loss')
        batch_size=batch['img'].shape[0]
        supervised=grad(total[1],self.parameters)
        retained=grad(cls*self.cls_gain*batch_size,self.parameters)
        corrected,info=projection_plan(supervised,retained)
        self.pending=dict(eligible=len(chosen),supervised=supervised,retained=retained,corrected=corrected,info=info)
        addition=torch.stack((box*self.box_gain,cls*self.cls_gain,box*0))
        total=total+addition*batch_size;items=items+addition.detach()
        self.samples.append(dict(preserved_images=len(chosen),total_images=len(batch['im_file']),
            cls_kl=float(cls.detach()),box_kl=float(box.detach()),bn_unchanged=True))
        return total,items

    def apply_projection(self,trainer):
        if trainer.amp or trainer.accumulate!=1 or trainer.scaler.is_enabled():
            raise RuntimeError('Projection requires AMP=false and one batch per update')
        if self.pending is None:raise RuntimeError('No pending projection batch')
        value=self.pending
        others=[(n,p) for n,p in self.core.named_parameters() if p.requires_grad and not n.startswith('model.23.cv3.')]
        if len(others)!=24:raise RuntimeError('Nonclassification parameter inventory differs')
        before_other=gradient_state_digest(others)
        all_parameters=[p for p in self.core.parameters() if p.requires_grad]
        total_before=sum(float(p.grad.detach().double().square().sum()) for p in all_parameters if p.grad is not None)
        if value['eligible']:
            supervised,retained,corrected,info=[value[k] for k in ('supervised','retained','corrected','info')]
        else:
            supervised=[p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in self.parameters]
            retained=[torch.zeros_like(p) for p in self.parameters]
            corrected,info=projection_plan(supervised,retained)
        details=[];max_error=0.
        for (name,p),s,r,c in zip(self.class_named,supervised,retained,corrected):
            if p.grad is None or not torch.isfinite(p.grad).all():raise RuntimeError('Missing/nonfinite actual classification gradient')
            expected=s+r;error=float((p.grad-expected).abs().max());max_error=max(max_error,error)
            if not torch.allclose(p.grad,expected,atol=3e-5,rtol=3e-4):
                raise RuntimeError('Actual .grad differs from supervised plus retention before projection')
            before=p.grad.detach().clone()
            if info['projected']:p.grad.add_(r,alpha=info['alpha'])
            desired=c+r
            if not torch.allclose(p.grad,desired,atol=3e-5,rtol=3e-4):raise RuntimeError('Applied gradient differs from prescription')
            delta=p.grad-before
            details.append(dict(parameter=name,supervised_sq=float(s.double().square().sum()),retention_sq=float(r.double().square().sum()),
                dot_before=float((s.double()*r.double()).sum()),dot_after=float(((p.grad-r).double()*r.double()).sum()),
                correction_sq=float(delta.double().square().sum()),actual_before_sq=float(before.double().square().sum()),
                actual_after_sq=float(p.grad.double().square().sum()),unchanged=torch.equal(before,p.grad)))
        actual_after_dot=sum(row['dot_after'] for row in details)
        if actual_after_dot < -info['residual_tolerance']:raise RuntimeError('Actual projected gradient still conflicts')
        info=dict(info,dot_after=actual_after_dot)
        if gradient_state_digest(others)!=before_other:raise RuntimeError('Projection changed a nonclassification gradient')
        total_after=sum(float(p.grad.detach().double().square().sum()) for p in all_parameters if p.grad is not None)
        record=dict(batch=len(self.projection_records)+1,epoch=trainer.epoch+1,eligible_images=value['eligible'],
            **info,actual_gradient_additivity_max_abs_error=max_error,nonclassification_gradients_unchanged=True,
            nonclassification_gradient_sha256=before_other,total_preclip_norm_before=math.sqrt(total_before),
            total_preclip_norm_after=math.sqrt(total_after),clip10_scale=min(1.,10/math.sqrt(total_after)) if total_after else 1.,
            parameters=details)
        self.projection_records.append(record);self.pending=None
        return record

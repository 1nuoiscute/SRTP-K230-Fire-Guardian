"""Retain v18 predictions at 640 while supervising approved native-960 inputs."""
from contextlib import contextmanager
from pathlib import Path
import torch
from ultralytics.utils.loss import v8DetectionLoss
from fire_teacher_loss import retention_terms


def preserve_paths(data,rows):
    paths=[]
    for row in rows:
        if (row.get('teacher_preserve') is not True or row.get('origin')!='legacy_train'
                or row.get('label_revised') or row.get('visible_flame_train_revision')):
            continue
        image=Path(data)/'images/train'/row['image']
        label=Path(data)/'labels/train'/(image.stem+'.txt')
        if label.read_text(encoding='utf8').strip():paths.append(str(image.resolve()))
    return sorted(paths)


@contextmanager
def frozen_bn_forward(core):
    """Second-size consistency pass must not perform extra BN updates."""
    modules=[m for m in core.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    flags=[m.training for m in modules]
    state=[(m.running_mean.clone(),m.running_var.clone(),m.num_batches_tracked.clone()) for m in modules]
    try:
        for m in modules:m.eval()
        yield
    finally:
        for m,flag in zip(modules,flags):m.train(flag)
        for m,before in zip(modules,state):
            after=(m.running_mean,m.running_var,m.num_batches_tracked)
            if any(not torch.equal(a,b) for a,b in zip(before,after)):
                raise RuntimeError('Consistency forward altered BN buffers')


class CrossScaleRetentionLoss(v8DetectionLoss):
    def __init__(self,core,teacher_head,approved_paths,cls_gain=1.,box_gain=1.):
        super().__init__(core)
        self.core=core
        self.teacher=teacher_head.eval().requires_grad_(False)
        self.paths=set(approved_paths)
        self.cls_gain=cls_gain;self.box_gain=box_gain
        self.samples=[]

    def loss(self,preds,batch):
        total,items=super().loss(preds,batch)
        if not self.core.training:return total,items
        chosen=[i for i,path in enumerate(batch['im_file']) if str(Path(path).resolve()) in self.paths]
        if not chosen:
            self.samples.append(dict(preserved_images=0,total_images=len(batch['im_file']),cls_kl=0.,box_kl=0.,bn_unchanged=True))
            return total,items
        # Only already-approved unchanged positive legacy TRAIN images enter retention.
        images=torch.nn.functional.interpolate(batch['img'][chosen],size=(640,640),mode='bilinear',align_corners=False)
        with frozen_bn_forward(self.core):
            student=self.core.predict(images)
        if not isinstance(student,dict) or student['scores'].shape[0]!=len(chosen):
            raise RuntimeError('Unexpected training raw-output contract')
        with torch.no_grad():
            teacher=self.teacher.forward_head([x.detach() for x in student['feats']],**self.teacher.one2many)
        mask=torch.ones(len(chosen),dtype=torch.bool,device=images.device)
        cls,box=retention_terms(student,teacher,mask,self.reg_max)
        if not torch.isfinite(cls) or not torch.isfinite(box):raise RuntimeError('Nonfinite consistency loss')
        addition=torch.stack((box*self.box_gain,cls*self.cls_gain,box*0))
        total=total+addition*batch['img'].shape[0]
        items=items+addition.detach()
        self.samples.append(dict(preserved_images=len(chosen),total_images=len(batch['im_file']),
                                 cls_kl=float(cls.detach()),box_kl=float(box.detach()),bn_unchanged=True))
        return total,items

"""Fixed exposed-TRAIN diagnostic of global versus per-image KL normalization.

No training, threshold search, new-source ingestion, or deployment. Twelve fixed
TRAIN images are not actual augmented training batches or independent samples.
"""
import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from data_integrity import sha256
from teacher_positive_membership_v29 import freeze_teacher_membership
from train_fire_teacher_membership_v29 import DATA, DATA_SHA, START, START_SHA, ROOT

SOURCES = ('legacy_train', 'reviewed_flame', 'reviewed_old_video', 'commons_reviewed_blue')
STUDENT = ROOT / 'model_work/runs/fire-teacher-membership-v29-r2-20261117/native/weights/last.pt'
STUDENT_SHA = 'cab20df8c86a105faa0c3ad577e1e17963840a2fd15301c4bd8db44c9ada1d88'


def mass_breakdown(student, teacher, reg_max):
    import torch
    import torch.nn.functional as F
    from fire_teacher_loss import retention_terms
    scores, targets = student['scores'].float(), teacher['scores'].detach().float()
    if scores.shape != targets.shape or scores.ndim != 3 or scores.shape[1] != 1:
        raise ValueError('Expected matching nonempty single-class raw outputs')
    if scores.shape[0] == 0:
        raise ValueError('No diagnostic images')
    p = targets.sigmoid()
    cls_num = (F.binary_cross_entropy_with_logits(scores, p, reduction='none') -
               F.binary_cross_entropy_with_logits(targets, p, reduction='none')).sum((1, 2))
    cls_mass = p.sum((1, 2))
    confidence = p[:, 0] * (p[:, 0] > .05)
    b, anchors = confidence.shape
    log_p = student['boxes'].float().reshape(b, 4, reg_max, anchors).log_softmax(2)
    log_q = teacher['boxes'].detach().float().reshape(b, 4, reg_max, anchors).log_softmax(2)
    kl = (log_q.exp() * (log_q - log_p)).sum(2).mean(1)
    box_num = (kl * confidence).sum(1)
    box_mass = confidence.sum(1)
    actual = retention_terms(student, teacher, torch.ones(b, dtype=torch.bool, device=scores.device), reg_max)
    result = {}
    for name, numerator, mass, reference in zip(('classification', 'geometry'),
            (cls_num, box_num), (cls_mass, box_mass), actual):
        denom = mass.sum().clamp_min(1)
        per_image = numerator / mass.clamp_min(1)
        coefficients = mass.clamp_min(1) / denom
        reconstructed = (per_image * coefficients).sum()
        direct = numerator.sum() / denom
        if not torch.allclose(reference, direct, atol=2e-6, rtol=2e-5):
            raise ValueError('Decomposition does not match production retention loss')
        if not torch.allclose(reference, reconstructed, atol=2e-6, rtol=2e-5):
            raise ValueError('Per-image reconstruction differs')
        values = dict(numerator=numerator, mass=mass, per_image_loss=per_image,
                      global_coefficient=coefficients, global_contribution=numerator / denom)
        result[name] = {k: v.detach().cpu().tolist() for k, v in values.items()}
        result[name].update(global_loss=float(reference.detach()),
            reconstructed_global_loss=float(reconstructed.detach()),
            equal_image_mean_loss=float(per_image.mean().detach()),
            denominator=float(denom.detach()), above_005_anchors=(confidence > 0).sum(1).cpu().tolist())
    return result


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def main():
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from fire_cross_scale_retention_v28 import frozen_bn_forward
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('Existing output; inspect it instead of overwriting')
    if sha256(DATA / 'build_manifest.json') != DATA_SHA or sha256(STUDENT) != STUDENT_SHA:
        raise ValueError('Frozen dataset or student changed')
    membership = freeze_teacher_membership(DATA, START)
    selected = []
    for source in SOURCES:
        pool = sorted((r for r in membership['rows'] if r['origin'] == source), key=lambda r: r['image'])
        if len(pool) < 3:
            raise ValueError('Insufficient fixed source members')
        selected.extend(pool[:3])
    frozen = dict(membership['input_sha256'])
    for path in (DATA / 'build_manifest.json', STUDENT, Path(__file__),
                 Path(__file__).with_name('fire_teacher_loss.py'),
                 Path(__file__).with_name('fire_cross_scale_retention_v28.py'),
                 ROOT / 'model_work/docs/FIRE_RETENTION_MASS_DIAGNOSTIC_V29_20261117.md'):
        frozen[str(path)] = sha256(path)
    args.out.mkdir(parents=True)
    protocol = dict(role='Fixed exposed TRAIN twelve-image KL normalization diagnostic',
        started_utc=datetime.now(timezone.utc).isoformat(), selection='first 3 lexicographic filenames per 4 origins',
        selected=selected, input_sha256=frozen, teacher_sha256=START_SHA, student_sha256=STUDENT_SHA,
        preprocess=dict(size=640, letterbox=True, auto=False, scaleup=True, rgb=True, normalization=255,
                        augmentation=False, train_native960_interpolation_replay=False),
        independent_test=False, actual_training_batch=False, optimizer_calls=0,
        reserved_sources_used=False, quarantined_sources_used=False, on_board=False,
        environment=dict(torch=torch.__version__, ultralytics=ultralytics.__version__))
    # Freeze selection and protocol BEFORE constructing networks or observing responses.
    write(args.out / 'plan.json', protocol)
    snap = args.out / 'source_snapshot'; snap.mkdir()
    for name in ('diagnose_fire_retention_mass_v29.py', 'fire_teacher_loss.py', 'fire_cross_scale_retention_v28.py'):
        (snap / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.set_num_threads(2)
    core = YOLO(str(STUDENT)).model.float().cuda().train().requires_grad_(False)
    teacher = copy.deepcopy(YOLO(str(START)).model.model[23]).float().cuda().eval().requires_grad_(False)
    states = [{k: v.detach().cpu().clone() for k, v in model.state_dict().items()} for model in (core, teacher)]
    arrays = []
    resize = LetterBox(new_shape=(640, 640), auto=False, scaleup=True)
    for row in selected:
        im = cv2.imread(str(DATA / 'images/train' / row['image']))
        if im is None or ('width' in row and 'height' in row and list(im.shape[:2][::-1]) != [row['width'], row['height']]):
            raise ValueError('Image dimensions changed')
        arrays.append(np.ascontiguousarray(resize(image=im)[:, :, ::-1].transpose(2, 0, 1)))
    inputs = torch.from_numpy(np.stack(arrays)).float().cuda() / 255.
    with torch.no_grad(), frozen_bn_forward(core):
        student = core.predict(inputs)
        if not isinstance(student, dict) or student['scores'].shape[0] != 12:
            raise ValueError('Unexpected raw-output contract')
        targets = teacher.forward_head([x.detach() for x in student['feats']], **teacher.one2many)
        metrics = mass_breakdown(student, targets, core.model[23].reg_max)
    for model, before in zip((core, teacher), states):
        after = model.state_dict()
        if before.keys() != after.keys() or any(not torch.equal(v, after[k].cpu()) for k, v in before.items()):
            raise ValueError('Diagnostic mutated model state')
    rows = []
    for i, selected_row in enumerate(selected):
        row = dict(image=selected_row['image'], origin=selected_row['origin'], sha256=selected_row['sha256'])
        for name, m in metrics.items():
            row[name] = {k: v[i] for k, v in m.items() if isinstance(v, list)}
        rows.append(row)
    grouped = {}
    for source in SOURCES:
        group = [r for r in rows if r['origin'] == source]
        grouped[source] = {name:dict(mass=sum(r[name]['mass'] for r in group),
            global_coefficient=sum(r[name]['global_coefficient'] for r in group),
            global_loss_contribution=sum(r[name]['global_contribution'] for r in group),
            equal_image_loss_contribution=sum(r[name]['per_image_loss'] for r in group) / len(rows))
            for name in metrics}
    for path, expected in frozen.items():
        if sha256(Path(path)) != expected:
            raise ValueError('Frozen input changed during diagnostic')
    write(args.out / 'diagnostic_complete.json', dict(plan_sha256=sha256(args.out / 'plan.json'),
        rows=rows, grouped=grouped, losses={name:{k:v for k,v in m.items() if not isinstance(v,list)}
        for name,m in metrics.items()}, model_states_unchanged=True, production_loss_reconstructed=True,
        input_files_verified=len(frozen), optimizer_calls=0, independent_test=False, on_board=False,
        limits='12 deterministic exposed TRAIN examples. Not native960 augmented batches, gradients, accuracy or cause of v29 failure.',
        completed_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(grouped=grouped, losses={name:{k:v for k,v in m.items() if not isinstance(v,list)}
        for name,m in metrics.items()}), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

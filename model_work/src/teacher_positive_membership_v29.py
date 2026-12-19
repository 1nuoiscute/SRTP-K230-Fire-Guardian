"""Teacher retention membership is defined by the teacher's actual TRAIN image/label identities."""
import json
from pathlib import Path
from data_integrity import sha256

TEACHER_META_SHA='c55083533ab9019e2cd6dc42a3a16f44b08a5c54aa2fa38e11e4bae95a95547c'
TEACHER_DATA_SHA='8e70dea69f39beafa0f17b3a6d4b483c537622fdf52271755fd8f3e2447bd54d'
TEACHER_WEIGHT_SHA='2534a8c727157d0333bf7e0b785cd09e950f5e6e0192831947ba26cfe865b3ce'


def select_teacher_positives(data,current_rows,teacher_rows):
    known={(r['sha256'],r['label_sha256']) for r in teacher_rows}
    chosen=[];seen=set()
    for row in current_rows:
        name=row['image']
        if name in seen or Path(name).name!=name:raise ValueError('Invalid or duplicate training image name')
        seen.add(name)
        if (row['sha256'],row['label_sha256']) not in known:continue
        label=Path(data)/'labels/train'/(Path(name).stem+'.txt')
        if sha256(label)!=row['label_sha256']:raise ValueError('Current training label changed')
        if label.read_text(encoding='utf8').strip():chosen.append(row)
    return sorted(chosen,key=lambda r:r['image'])


def freeze_teacher_membership(data,teacher_weights):
    data=Path(data);teacher_weights=Path(teacher_weights)
    metadata=teacher_weights.parents[1]/'experiment_meta.json'
    if sha256(metadata)!=TEACHER_META_SHA or sha256(teacher_weights)!=TEACHER_WEIGHT_SHA:
        raise ValueError('Teacher source identity changed')
    meta=json.loads(metadata.read_text(encoding='utf8'))
    if meta['checkpoints'][teacher_weights.name]!=TEACHER_WEIGHT_SHA or meta['dataset']['manifest_sha256']!=TEACHER_DATA_SHA:
        raise ValueError('Teacher checkpoint and training metadata disagree')
    teacher_data=Path(meta['config']['data']).parent
    manifest=teacher_data/'build_manifest.json'
    if sha256(manifest)!=TEACHER_DATA_SHA:raise ValueError('Teacher training manifest changed')
    old=json.loads(manifest.read_text(encoding='utf8'))
    current=json.loads((data/'build_manifest.json').read_text(encoding='utf8'))
    frozen={str(metadata):TEACHER_META_SHA,str(manifest):TEACHER_DATA_SHA,str(teacher_weights):TEACHER_WEIGHT_SHA}
    for row in old['lineage']:
        for path,digest in ((teacher_data/'images/train'/row['image'],row['sha256']),
                            (teacher_data/'labels/train'/(Path(row['image']).stem+'.txt'),row['label_sha256'])):
            if sha256(path)!=digest:raise ValueError('Teacher TRAIN original changed: '+str(path))
            frozen[str(path)]=digest
    chosen=select_teacher_positives(data,current['lineage'],old['lineage'])
    if len(chosen)!=1045 or sum(r['weight'] for r in chosen)!=1525:
        raise ValueError('Teacher-matched positive inventory differs')
    for row in chosen:
        image=data/'images/train'/row['image']
        label=data/'labels/train'/(Path(row['image']).stem+'.txt')
        if sha256(image)!=row['sha256']:raise ValueError('Current retained TRAIN image changed')
        frozen[str(image)]=row['sha256'];frozen[str(label)]=row['label_sha256']
    paths=sorted(str((data/'images/train'/r['image']).resolve()) for r in chosen)
    return dict(role='Positive current TRAIN rows with exact image+label identity in v18 TRAIN; not new labels',
                teacher_checkpoint_sha256=TEACHER_WEIGHT_SHA,teacher_metadata_sha256=TEACHER_META_SHA,
                teacher_manifest_sha256=TEACHER_DATA_SHA,paths=paths,rows=chosen,images=len(paths),
                weighted_draws_per_epoch=1525,input_sha256=frozen,
                negative_images_retained=False,reserved_sources_used=False,quarantined_sources_used=False)

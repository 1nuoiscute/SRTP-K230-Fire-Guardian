"""Compare approved positive training membership against the actual v18 teacher's training labels."""
import argparse
import json
from collections import Counter
from pathlib import Path
from data_integrity import sha256

OLD=Path('D:/SRTP_Datasets/fire_semantic_extension_v17_20261003')
CURRENT=Path('D:/SRTP_Datasets/fire_kitchen_source_v20_20261003')
OLD_SHA='8e70dea69f39beafa0f17b3a6d4b483c537622fdf52271755fd8f3e2447bd54d'
CURRENT_SHA='15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa'


def read(path):return json.loads(path.read_text(encoding='utf8'))


def audit():
    if sha256(OLD/'build_manifest.json')!=OLD_SHA or sha256(CURRENT/'build_manifest.json')!=CURRENT_SHA:
        raise ValueError('Approved manifests changed')
    previous=read(OLD/'build_manifest.json');current=read(CURRENT/'build_manifest.json')
    frozen={};known=set()
    for folder,rows in ((OLD,previous['lineage']),(CURRENT,current['lineage'])):
        for row in rows:
            image=folder/'images/train'/row['image'];label=folder/'labels/train'/(Path(row['image']).stem+'.txt')
            for path,digest in ((image,row['sha256']),(label,row['label_sha256'])):
                if sha256(path)!=digest:raise ValueError('Original training bytes changed: '+str(path))
                frozen[str(path)]=digest
            if folder==OLD:known.add((row['sha256'],row['label_sha256']))
    positives=[];matched=[];old_policy=[]
    for row in current['lineage']:
        label=CURRENT/'labels/train'/(Path(row['image']).stem+'.txt')
        if not label.read_text(encoding='utf8').strip():continue
        positives.append(row)
        if (row['sha256'],row['label_sha256']) in known:matched.append(row)
        if row.get('teacher_preserve') is True and row['origin']=='legacy_train' and not row.get('label_revised') and not row.get('visible_flame_train_revision'):
            old_policy.append(row)
    old_names={r['image'] for r in old_policy};matched_names={r['image'] for r in matched}
    if not old_names<=matched_names:raise ValueError('V28 retention includes labels not known to v18')
    extra=[r for r in matched if r['image'] not in old_names]
    if (len(positives),len(matched),len(old_policy),len(extra))!=(1064,1045,970,75):
        raise ValueError('Unexpected source inventory')
    return dict(role='Approved TRAIN membership audit; prospective retention coverage, no training or prediction',
         v18_manifest_sha256=OLD_SHA,current_manifest_sha256=CURRENT_SHA,original_files_verified=len(frozen),
         positive_current_images=len(positives),v18_same_image_and_label_positive_images=len(matched),
         v28_old_policy_images=len(old_policy),additional_v18_same_label_images=len(extra),
         additional_weighted_draws=sum(r['weight'] for r in extra),
         v18_same_label_weighted_draws=sum(r['weight'] for r in matched),
         additional_by_origin=dict(Counter(r['origin'] for r in extra)),
         additional_rows=extra,prospective_retention_rows=matched,
         current_positive_unseen_or_changed_since_v18=[r for r in positives if r['image'] not in matched_names],
         reserved_sources_used=False,quarantined_sources_used=False,independent_test=False,on_board=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise ValueError('Output exists')
    result=audit()
    with a.out.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('additional_rows','prospective_retention_rows','current_positive_unseen_or_changed_since_v18')}))

if __name__=='__main__':main()

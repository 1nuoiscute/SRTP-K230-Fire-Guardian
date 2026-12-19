"""Metadata-only Commons source discovery; never fetch image URLs or admit training labels."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from fetch_kitchen_context_queue import query,known_titles,clean,license_allowed
from data_integrity import sha256

ROOT=Path(__file__).resolve().parents[2]


def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise ValueError('Existing discovery attempt')
    plan=read(args.plan)
    if plan['stage']!='metadata_before_any_new_image_download' or len(plan['candidate_titles'])!=5:raise ValueError('Wrong metadata-only scope')
    paths=[Path(p) for p in plan['known_source_manifests']]
    if not all(p.is_file() for p in paths):raise ValueError('Missing known-source registry')
    keys=known_titles(paths);protected=[]
    for p in plan['protected_role_reviews']:
        protected.extend(r for r in read(Path(p))['rows'] if r['role']!='development')
    protected_authors={clean(r['author']).strip().casefold() for r in protected}
    frozen={str(p.resolve()):sha256(p) for p in [*paths,args.plan,Path(__file__),Path(__file__).with_name('fetch_kitchen_context_queue.py')]}
    args.out.mkdir(parents=True);(args.out/'metadata').mkdir()
    (args.out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    write(args.out/'launch.json',dict(plan_sha256=sha256(args.plan),input_sha256=frozen,known_original_keys=len(keys),
        metadata_only=True,image_downloads=0,started_utc=datetime.now(timezone.utc).isoformat()))
    canonical=set(keys);known_sha1=set();requests=[];rows=[]
    try:
        for start in range(0,len(keys),40):
            raw,response=query(keys[start:start+40])
            file=args.out/'metadata'/f'known_{start:03d}.json';file.write_bytes(raw);requests.append(dict(file=file.name,sha256=sha256(file)))
            for page in response['query']['pages'].values():
                canonical.add(page['title'])
                known_sha1.update(info['sha1'] for info in page.get('imageinfo',[]))
        titles=['File:'+t for t in plan['candidate_titles']]
        raw,response=query(titles)
        file=args.out/'metadata/candidates.json';file.write_bytes(raw);requests.append(dict(file=file.name,sha256=sha256(file)))
        for page in response['query']['pages'].values():
            row=dict(title=page['title'],role='metadata_candidate_only',visible_flame_verified=False)
            if 'imageinfo' not in page:
                row['status']='missing_or_unresolved_work';rows.append(row);continue
            info=page['imageinfo'][0];ext=info['extmetadata'];value=lambda k:clean(ext.get(k,{}).get('value',''))
            row.update(original_sha1=info['sha1'],author=value('Artist'),license=value('LicenseShortName'),license_url=value('LicenseUrl'),
                mime=info['mime'],width=info['width'],height=info['height'],description=value('ImageDescription'),
                source_page='https://commons.wikimedia.org/wiki/'+__import__('urllib.parse',fromlist=['quote']).quote(page['title'].replace(' ','_')))
            if page['title'] in canonical or info['sha1'] in known_sha1:row['status']='known_original_skip'
            elif row['author'].strip().casefold() in protected_authors:row['status']='held_related_protected_author'
            elif not license_allowed(row['license'],row['license_url']):row['status']='held_license_manual_review'
            elif info['mime']!='image/jpeg':row['status']='held_non_jpeg'
            else:row['status']='metadata_eligible_pending_acquisition_plan_and_visual_review'
            rows.append(row)
    except Exception as error:
        write(args.out/'discovery_failed.json',dict(type=type(error).__name__,message=str(error),requests=requests,image_downloads=0))
        raise
    for p,d in frozen.items():
        if sha256(Path(p))!=d:raise ValueError('Frozen metadata registry changed')
    write(args.out/'discovery_complete.json',dict(plan_sha256=sha256(args.plan),rows=rows,known_original_keys=len(keys),
        known_original_sha1=len(known_sha1),api_requests=requests,image_downloads=0,training_admissions=0,
        labels_created=0,model_predictions=0,metadata_only=True,independent_test=False,
        limits='Eligibility is metadata-only. No image visibility, source independence or label truth established.',completed_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps([dict(title=r['title'],status=r['status'],license=r.get('license'),author=r.get('author')) for r in rows],ensure_ascii=False,indent=2))


if __name__=='__main__':main()

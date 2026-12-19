"""Conservative Commons/Flickr author identities for metadata-only source screening."""
import argparse
import html
import json
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin,urlsplit,unquote,parse_qs
from data_integrity import sha256
from source_exposure import commons_source_key
from fetch_kitchen_context_queue import clean

ROOT=Path(__file__).resolve().parents[2]


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':self.links.extend(v for k,v in attrs if k=='href' and v)


def normalized(value):return ' '.join(unicodedata.normalize('NFC',value).replace('_',' ').split()).casefold()


def author_keys(raw):
    parser=Links();parser.feed(raw or '');result=set();display=normalized(clean(raw or ''))
    if display not in ('','unknown','unknown author','anonymous','own work','not provided','-'):result.add('display:'+display)
    for href in parser.links:
        parts=urlsplit(urljoin('https://commons.wikimedia.org',html.unescape(href)))
        host=(parts.hostname or '').lower();path=unquote(parts.path)
        if host in ('commons.wikimedia.org','en.wikipedia.org'):
            title=path[6:] if path.startswith('/wiki/') else parse_qs(parts.query).get('title',[''])[0]
            if title.startswith('User:') and title[5:]:result.add('wikimedia-user:'+normalized(title[5:].split('#')[0]))
        elif host in ('flickr.com','www.flickr.com'):
            bits=[p for p in path.split('/') if p]
            if len(bits)>=2 and bits[0] in ('photos','people'):result.add('flickr-user:'+normalized(bits[1]))
    return result


def author_status(keys,protected,known):
    if not keys:return 'held_attribution_manual_review'
    if keys & protected:return 'held_related_protected_author'
    if keys & known:return 'related_known_author_pending_scene_review'
    return 'unmatched_author_metadata_pending_visual_review'


def read(path):return json.loads(path.read_text(encoding='utf8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--discovery',type=Path,required=True)
    args=parser.parse_args();folder=args.discovery;done=read(folder/'discovery_complete.json');launch=read(folder/'launch.json')
    for path,digest in launch['input_sha256'].items():
        if sha256(Path(path))!=digest:raise ValueError('Discovery frozen input changed')
    for r in done['api_requests']:
        if sha256(folder/'metadata'/r['file'])!=r['sha256']:raise ValueError('Saved API metadata changed')
    protected=[]
    for name in ('kitchen_context_queue3_review_20261003.json','kitchen_context_queue4_review_20261003.json'):
        protected.extend(r for r in read(ROOT/'docs'/name)['rows'] if r['role']!='development')
    protected_titles={commons_source_key(r['source_page']) for r in protected}
    protected_sha1={r['original_sha1'] for r in protected}
    protected_keys=set().union(*(author_keys(r['author']) for r in protected));known_keys=set();matched=set()
    for path in sorted((folder/'metadata').glob('known_*.json')):
        for page in read(path)['query']['pages'].values():
            for info in page.get('imageinfo',[]):
                raw=info.get('extmetadata',{}).get('Artist',{}).get('value','');keys=author_keys(raw);known_keys.update(keys)
                if page['title'] in protected_titles or info['sha1'] in protected_sha1:
                    protected_keys.update(keys);matched.add(page['title'])
    if len(matched)!=len(protected_titles):raise ValueError('Protected original metadata coverage incomplete')
    by_title={r['title']:r for r in done['rows']};rows=[]
    for page in read(folder/'metadata/candidates.json')['query']['pages'].values():
        if not page.get('imageinfo'):continue
        info=page['imageinfo'][0];raw=info.get('extmetadata',{}).get('Artist',{}).get('value','');keys=author_keys(raw)
        value=dict(title=page['title'],source_page=by_title[page['title']]['source_page'],author=clean(raw),author_identity_keys=sorted(keys),
            prior_status=by_title[page['title']]['status'],status=author_status(keys,protected_keys,known_keys),
            matched_protected_author_keys=sorted(keys & protected_keys),matched_known_author_keys=sorted(keys & known_keys),
            image_download_allowed_this_stage=False,visible_flame_verified=False)
        if value['prior_status']=='known_original_skip':value['status']='known_original_skip'
        if value['prior_status'] in ('held_license_manual_review','held_non_jpeg'):value['status']=value['prior_status']
        rows.append(value)
    target=folder/'author_screening_complete.json'
    if target.exists():raise ValueError('Existing author screen')
    result=dict(discovery_sha256=sha256(folder/'discovery_complete.json'),script_sha256=sha256(Path(__file__)),
        protected_originals_resolved=len(matched),rows=rows,metadata_only=True,image_downloads=0,training_admissions=0,
        labels_created=0,model_predictions=0,all_initial_eligible_statuses_superseded_by_this_author_screen=True,
        limits='Identity/profile-link and display-name relationships are conservative provenance signals, not proof of shared kitchen/event. No image has been reviewed.')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (folder/'author_screening_source.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps([dict(title=r['title'],status=r['status'],protected_keys=r['matched_protected_author_keys']) for r in rows],ensure_ascii=False,indent=2))


if __name__=='__main__':main()

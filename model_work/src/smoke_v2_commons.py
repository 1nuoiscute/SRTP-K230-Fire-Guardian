"""Collect Commons photographic candidates. Nothing enters training without a reviewed ID."""
import re
import sys
import time
import requests
import io
from PIL import Image
from smoke_v2_paths import POOL, save, read
from urllib.parse import unquote

CATS = ["Commercial kitchens", "Kitchen hoods", "Range hoods", "Stainless steel kitchens",
        "Boiling water", "Steam cooking", "Restaurant kitchens", "Kitchens in restaurants",
        "Extractor hoods", "Kitchen sinks", "Boiling", "Kitchens in hotels", "Stoves",
        "Industrial kitchens", "Kitchens in ships", "Gas stoves", "Stainless steel sinks",
        "Kitchens", "Kitchen stoves", "Cooking pots", "Steamers (cookware)"]
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "SRTP-Kitchen-Research/1.0 (https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian)"
ROOT = "https://commons.wikimedia.org"


def get(url, **kw):
    time.sleep(1.6)
    r = SESSION.get(url, timeout=22, **kw)
    if r.status_code == 429:
        time.sleep(max(60, int(r.headers.get("Retry-After","60"))))
    r.raise_for_status()
    return r


def members(cat):
    try:
        j = get(ROOT+"/w/api.php",params=dict(action="query",format="json",formatversion=2,
            generator="categorymembers",gcmtitle="Category:"+cat,gcmtype="file",gcmlimit=50,
            prop="imageinfo",iiprop="url|mime",iiurlwidth=960)).json()
        return [(p["title"][5:],p["imageinfo"][0]["thumburl"]) for p in j.get("query",{}).get("pages",[])
                if p.get("imageinfo") and "thumburl" in p["imageinfo"][0]]
    except Exception as e:
        print("API fallback", str(e)[:120], flush=True)
        html = get(ROOT+"/wiki/Category:"+cat.replace(" ","_")).text
        urls = re.findall(r'https://upload.wikimedia.org/wikipedia/commons/thumb/[^" ]+?/\d+px-[^" ]+',html)
        return [(unquote(u.split("/")[-2]),re.sub(r"/\d+px-", "/960px-",u)) for u in urls]


def main():
    special = "metal" in sys.argv
    cats = ["Exhaust hoods","Kitchen exhausts","Industrial exhaust hoods","Stainless steel kitchen appliances","Stainless steel kitchen sinks","Stainless steel cookware","Gas ranges"] if special else CATS
    prefix = "m" if special else "w"
    POOL.mkdir(exist_ok=True)
    manifest = POOL/("metal.json" if special else "commons.json")
    rows = read(manifest) if manifest.exists() else []
    seen = {r["name"] for r in rows}
    for cat in cats:
        if len(rows) >= 155:
            break
        try:
            files = members(cat)
        except Exception as e:
            print(cat, str(e)[:140],flush=True)
            continue
        print(cat,len(files),flush=True)
        added = 0
        for name,url in files:
            if not re.search(r"\.jpe?g$", name,re.I) or name in seen:
                continue
            if re.search("fire|candle|smok|flame|drawing|diagram",name,re.I):
                continue
            seen.add(name)
            try:
                r = get(url)
                im = Image.open(io.BytesIO(r.content))
                if min(im.size)<300:
                    continue
                im.load()
                key = f"{prefix}{len(rows):03}"
                (POOL/(key+".jpg")).write_bytes(r.content)
                rows.append(dict(key=key, name=name, url=url, category=cat))
                save(manifest,rows)
                print(key,name[:45],flush=True)
                added += 1
                if added >= 15:
                    break
            except Exception as e:
                print("image",str(e)[:100],flush=True)



def restore():
    """Restore only the frozen selection without depending on future category ordering."""
    import hashlib
    import zipfile
    from pathlib import Path
    from smoke_v2_paths import BASE, sha
    POOL.mkdir(exist_ok=True)
    pinned = read(Path(__file__).with_name("smoke_v2_sources.json"))
    with zipfile.ZipFile(BASE/"coco2017_val_raw/val2017.zip") as coco:
        for key, row in pinned.items():
            dst = POOL/(key+".jpg")
            if dst.exists():
                if sha(dst) != row["sha256"]:
                    raise ValueError(f"source changed: {key}")
                continue
            data = get(row["url"]).content if "url" in row else coco.read("val2017/"+row["name"])
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"upstream bytes changed: {key}")
            dst.write_bytes(data)


if __name__ == "__main__":
    restore() if "restore" in sys.argv else main()

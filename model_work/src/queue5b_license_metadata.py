"""Queue5b-only CC0 metadata URL normalization; historical fetchers remain frozen."""
from urllib.parse import urlsplit
from fetch_kitchen_context_queue import license_allowed as legacy_allowed,clean


def license_allowed(name,url):
    if legacy_allowed(name,url):return True
    p=urlsplit(clean(url))
    return (clean(name)=='CC0' and p.scheme in ('http','https') and p.hostname=='creativecommons.org'
            and p.netloc=='creativecommons.org' and not p.query and not p.fragment
            and p.path.rstrip('/') in ('/publicdomain/zero/1.0','/publicdomain/zero/1.0/deed.en'))

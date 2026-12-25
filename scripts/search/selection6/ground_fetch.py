"""Request public ZTF measurements near inspected TESS sources."""
import csv
from datetime import datetime, timezone
from io import StringIO
import time
import requests
from . import OUT, ROOT, dump, sha, load


AREA = OUT/'ground'
ENDPOINT = 'https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves'
SOURCES = ['1421967331295575424','1368960803433708160','1419782601691058304']


def obtain(sid):
    t = load(OUT/'targets'/(sid+'.json'))['match']
    assert t['source_id']==sid
    area = AREA/sid
    target = area/'ztf.csv'
    meta = area/'ztf.json'
    radius = .001
    query = dict(POS=f"CIRCLE {t['ra']} {t['dec']} {radius}",FORMAT='CSV')
    if meta.exists():
        assert load(meta)['sha256']==sha(target) and load(meta)['query']==query
        return
    time.sleep(1.5)
    r = requests.get(ENDPOINT,params=query,timeout=(25,360))
    r.raise_for_status()
    text = r.content.decode('utf-8-sig')
    records = csv.DictReader(StringIO(text))
    keys = records.fieldnames
    assert keys and {'mag','magerr','oid','catflags'}<=set(keys),repr(text[:150])
    rows = list(records)
    assert all(None not in x for x in rows)
    area.mkdir(exist_ok=True,parents=True)
    target.write_bytes(r.content)
    obj = dict(query=query,utc=datetime.now(timezone.utc).isoformat(),collection='default public',
               url=r.url,source_id=sid,tic_id=t['tic_id'],radius_deg=radius,rows=len(rows),columns=keys,
               path=str(target.relative_to(ROOT)),sha256=sha(target))
    dump(meta,obj)
    print(t['tic_id'],len(rows),len({x['oid'] for x in rows}),keys,flush=True)


if __name__=='__main__':
    for sid in SOURCES:
        try:
            obtain(sid)
        except requests.RequestException as error:
            print(sid,'retry',str(error)[:160],flush=True)
    assert all((AREA/s/'ztf.json').exists() for s in SOURCES)

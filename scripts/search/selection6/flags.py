"""Independent DR4 flag census for Selection 6, distinct from the six orbit tables."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import time

from astropy.table import Table
import numpy as np
import requests

from . import OUT, dump, load, sha
from .fetch import TAP
from scripts.search.selection3_review import write_table

QUERY="""SELECT u.source_id,x.non_single_star,x.has_epoch_rv,x.has_epoch_astrometry,
x.phot_variable_flag,x.phot_variable_score,x.phot_variable_best_class
FROM tap_upload.sel AS u JOIN gaiadr4.all_source_flags AS x ON u.source_id=x.source_id"""
META="https://gaia.aip.de/metadata/gaiadr4/all_source_flags/"
FOLDER=OUT/'flags'


def collect(job):
    key,ids=job
    dest=FOLDER/(key+'.csv')
    receipt=dest.with_suffix('.json')
    def read(content):
        rows=list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
        if (len(rows)!=len(ids) or {r['source_id'] for r in rows}!=set(ids)
                or any(None in r or None in r.values() or not r['non_single_star'].isdigit()
                       or r['has_epoch_rv'].lower() not in {'true','false'} for r in rows)):
            raise ValueError('Incomplete or malformed flags')
        return rows
    if receipt.exists():
        meta=load(receipt)
        assert meta['sha256']==sha(dest) and meta['query']==QUERY
        return read(dest.read_bytes())
    handle=io.BytesIO()
    Table({'source_id':np.asarray(ids,dtype=np.int64)}).write(handle,format='votable',tabledata_format='tabledata')
    for attempt in range(4):
        try:
            reply=requests.post(TAP,data=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=QUERY,
                UPLOAD='sel,param:sel',MAXREC=15000),files={'sel':('sel.xml',handle.getvalue(),
                'application/x-votable+xml')},timeout=(30,240))
            reply.raise_for_status()
            rows=read(reply.content)
            dest.write_bytes(reply.content)
            dump(receipt,dict(query=QUERY,sha256=sha(dest),rows=len(rows)))
            print(key,len(rows),flush=True)
            return rows
        except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
            print(key,str(exc)[:120],flush=True)
            if attempt==3:
                raise
            time.sleep(5*(attempt+1))


def run():
    FOLDER.mkdir(exist_ok=True,parents=True)
    with (OUT/'targets.csv').open() as stream:
        targets={r['source_id']:r for r in csv.DictReader(stream)}
    assert len(targets)==load(OUT/'selection.json')['targets']
    ids=sorted(targets,key=int)
    tasks=[(f'flags{i//5000:02d}',ids[i:i+5000]) for i in range(0,len(ids),5000)]
    with ThreadPoolExecutor(2) as pool:
        rows=[r for group in pool.map(collect,tasks) for r in group]
    assert len(rows)==len(targets)==len({r['source_id'] for r in rows})
    rows.sort(key=lambda r:int(r['source_id']))
    write_table(OUT/'flags.csv',rows)
    def count(sample):
        zero=[r for r in sample if int(r['non_single_star'])==0]
        return dict(total=len(sample),flag_zero=len(zero),
            flag_zero_by_orbit_class=Counter(targets[r['source_id']]['nss_class'] for r in zero),
            available_velocity=sum(r['has_epoch_rv'].lower()=='true' for r in sample),
            flags=Counter(r['non_single_star'] for r in sample))
    summary=dict(all=count(rows),new=count([r for r in rows if targets[r['source_id']]['prior']=='0']),
                 query=QUERY,metadata=META,sha256=sha(OUT/'flags.csv'),
                 receipts={name:sha(FOLDER/(name+'.csv')) for name,_ in tasks})
    dump(OUT/'flags.json',summary)
    print(summary['all'],summary['new'],flush=True)


if __name__=='__main__':
    run()

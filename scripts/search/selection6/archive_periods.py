"""Archive additional public DR4 periods by exact 64-bit source ID.

This is an independent check after the TESS search. In particular, Gaia's
RVS and variability tables are distinct from the NSS tables. They do not
reassign a star's frozen selection flags. Cache complete left joins only.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import time

from astropy.table import Table
import numpy as np
import requests

from . import CAT, OUT, ROOT, dump, load, sha
from .census import source
from .epoch_checks import pin
from .fetch import TAP

QUERY="""SELECT u.source_id,
v.frequency,v.frequency_error,v.global_ranking,v.reference_time,
v.derived_primary_ecl_depth,v.derived_primary_ecl_duration,
v.derived_secondary_ecl_depth,v.derived_secondary_ecl_duration,
r.period AS rvs_period,r.period_error AS rvs_period_error,
r.eccentricity AS rvs_e,r.semi_amplitude_primary AS rvs_k,
b.period AS bh_period,b.period_error AS bh_period_error,
n.solution_type AS nss_solution,n.period AS nss_period,
s.solution_type AS supp_solution,s.period AS supp_period
FROM tap_upload.sel AS u
LEFT OUTER JOIN gaiadr4.vari_eclipsing_binary AS v ON u.source_id=v.source_id
LEFT OUTER JOIN gaiadr4.rvs_two_body_orbit AS r ON u.source_id=r.source_id
LEFT OUTER JOIN gaiadr4.bh_two_body_orbit AS b ON u.source_id=b.source_id
LEFT OUTER JOIN gaiadr4.nss_two_body_orbit AS n ON u.source_id=n.source_id
LEFT OUTER JOIN gaiadr4.nss_two_body_orbit_supp AS s ON u.source_id=s.source_id"""
FIELDS='source_id frequency frequency_error global_ranking reference_time derived_primary_ecl_depth derived_primary_ecl_duration derived_secondary_ecl_depth derived_secondary_ecl_duration rvs_period rvs_period_error rvs_e rvs_k bh_period bh_period_error nss_solution nss_period supp_solution supp_period'.split()
STORE=OUT/'period_tables/queries'
SIZE=1536
MAXREC=24000


def verify(data,ids):
    reader=csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
    if reader.fieldnames!=FIELDS:
        raise ValueError('unexpected schema')
    rows=list(reader)
    if len(rows)>=MAXREC or {r['source_id'] for r in rows}!=set(ids):
        raise ValueError('wrong set of identifiers or truncated table')
    if any(None in r or None in r.values() for r in rows):
        raise ValueError('unexpected columns')
    return rows


def group(ids,fetch,pins):
    assert len(ids)==len(set(ids)) and all(str(int(k))==k for k in ids)
    key=hashlib.sha256((' '.join(ids)+'\n'+QUERY).encode()).hexdigest()
    path=STORE/(key+'.csv')
    receipt=path.with_suffix('.json')
    if receipt.exists():
        meta=load(receipt)
        assert meta['query']==QUERY and meta['url']==TAP and meta['request']==key
        pin(pins,receipt)
        pin(pins,path,meta['sha256'])
        rows=verify(path.read_bytes(),ids)
        assert meta['rows']==len(rows)
        return rows
    if not fetch:
        raise FileNotFoundError(receipt)
    stream=io.BytesIO()
    Table({'source_id':np.asarray(ids,np.int64)}).write(stream,format='votable',tabledata_format='tabledata')
    for trial in range(4 if len(ids)<=192 else 3):
        try:
            data=dict(REQUEST='doQuery',FORMAT='csv',LANG='ADQL',QUERY=QUERY,UPLOAD='sel,param:sel',MAXREC=MAXREC)
            req=requests.post(TAP,data=data,files={'sel':('sel.xml',stream.getvalue(),'application/x-votable+xml')},
                              timeout=(30,300))
            req.raise_for_status()
            rows=verify(req.content,ids)
        except (requests.RequestException,ValueError) as exc:
            print('Retry',key[:12],trial,str(exc)[:120],flush=True)
            if trial==(3 if len(ids)<=192 else 2):
                raise
            time.sleep((1+trial)*12)
        else:
            path.write_bytes(req.content)
            stamp=datetime.now(timezone.utc).isoformat()
            dump(receipt,dict(query=QUERY,url=TAP,request=key,utc=stamp,size=len(ids),
                              rows=len(rows),sha256=sha(path)))
            return group(ids,False,pins)


def partition(ids,fetch,pins):
    # Shorten the request when the sync service does not accept a large upload.
    # Partition by ID, never by response rows. Reuse an existing split.
    key=hashlib.sha256((' '.join(ids)+'\n'+QUERY).encode()).hexdigest()
    split=STORE/(key+'.split')
    mid=len(ids)//2
    if not split.exists():
        try:
            return group(ids,fetch,pins)
        except (requests.RequestException,ValueError):
            if not fetch or len(ids)<=192:
                raise
            dump(split,dict(request=key,mid=mid))
    assert load(split)==dict(request=key,mid=mid)
    pin(pins,split)
    return partition(ids[:mid],fetch,pins)+partition(ids[mid:],fetch,pins)


def collect(ids,label,pins,fetch=False):
    assert ids==sorted(set(ids),key=int)
    if fetch:
        STORE.mkdir(parents=True,exist_ok=True)
    data=defaultdict(list)
    for j in range(0,len(ids),SIZE):
        chunk=ids[j:j+SIZE]
        rows=partition(chunk,fetch,pins)
        for r in rows:
            data[r['source_id']].append(r)
        print(label,len(data),len(ids),'last',len(rows),flush=True)
    assert set(data)==set(ids)
    return data


def census_ids(pins):
    keys=[r['source_id'] for r in source(CAT/'census.csv.gz',pins)]
    assert len(keys)==len(set(keys))==74620
    return sorted(keys,key=int)


def run(mode):
    pins={}
    if mode=='targets':
        keys=census_ids(pins)
    else:
        from .period_tables import neighbors
        keys=sorted({r['member'] for r in neighbors(pins) if r['member']!=r['source_id']}
                    -set(census_ids(pins)),key=int)
    data=collect(keys,mode,pins,True)
    print(Counter(k for k in ('frequency','rvs_period','bh_period','nss_period','supp_period')
                  for records in data.values() if any(q[k] for q in records)),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['targets','neighbors'])
    run(**vars(cli.parse_args()))

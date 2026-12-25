"""Collect TESS image cubes and a proper-motion reference field for targeted checks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
from urllib.parse import urlencode
import argparse
import csv
import time

import requests
from astropy.io import fits

from scripts.common.archive import RAW, http
from . import OUT, ROOT, load, dump, sha
from .fetch import TAP

FIELDS = OUT/'imaging'
QUERY = """SELECT source_id,ra,dec,ref_epoch,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,
DISTANCE(POINT('ICRS',ra,dec),POINT('ICRS',{ra},{dec})) AS separation_deg
FROM gaiadr4.gaia_source
WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.05))
ORDER BY separation_deg"""


def field(t):
    sid=t['source_id']
    dest=FIELDS/sid
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/'field.csv'
    receipt=dest/'field.json'
    query=QUERY.format(ra=float(t['ra']),dec=float(t['dec']))
    if receipt.exists():
        record=load(receipt)
        assert record['query']==query and sha(path)==record['sha256']
        return
    response=requests.post(TAP,data=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',
                           MAXREC=30000,QUERY=query),timeout=(10,180))
    response.raise_for_status()
    rows=list(csv.DictReader(response.content.decode('utf-8-sig').splitlines()))
    assert rows and len(rows)<30000 and sum(r['source_id']==sid for r in rows)==1
    assert not any(None in r or None in r.values() for r in rows)
    assert len(rows)==len({r['source_id'] for r in rows})
    path.write_bytes(response.content)
    dump(receipt,dict(query=query,sha256=sha(path),rows=len(rows)))


def valid(path,sector):
    try:
        with fits.open(path) as h:
            return (h[1].header['SECTOR']==sector and h[1].header['TIMESYS']=='TDB' and
                    h[1].data['FLUX'].shape[1:]==(9,9) and len(h[1].data)>0)
    except (OSError,KeyError,ValueError,IndexError,TypeError):
        return False


def cube(t,sector):
    """Reuse pixel-vet ZIPs where possible. Use an ID-specific name for fresh data."""
    sid=t['source_id']
    url='https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode(
        dict(ra=t['ra'],dec=t['dec'],x=9,y=9,units='px',sector=sector))
    dest=FIELDS/sid
    info=dest/f's{sector:04d}.json'
    if info.exists():
        data=load(info)
        path=ROOT/data['path']
        if path.exists() and sha(path)==data['sha256'] and valid(path,sector):
            return data
    name=f"vet_tic{t['tic_id']}_s{sector:04d}_9x9.zip"
    path=RAW/'tesscut'/name
    reused=bool(t['tic_id'] and path.exists())
    if not reused:
        path=dest/f's{sector:04d}.zip'
        reply=http(url,path,max_time=300)
        if reply['curl_exit'] or reply['http_status']!='200':
            raise RuntimeError(reply)
    with ZipFile(path) as z:
        member=next(n for n in z.namelist() if n.endswith('.fits'))
        selected=path.parent/Path(member).name
        if not valid(selected,sector):
            selected=dest/Path(member).name
            tmp=selected.with_suffix('.part')
            tmp.write_bytes(z.read(member))
            assert valid(tmp,sector)
            tmp.replace(selected)
    data=dict(source_id=sid,sector=sector,requested=url,reused_zip=reused,
              path=str(selected.relative_to(ROOT)),sha256=sha(selected))
    dump(info,data)
    return data


def collect(sid,base=OUT,sectors=None):
    r=load(base/'targets'/(sid+'.json'))
    assert r['source_id']==sid and r['complete']
    t=r['match']
    for attempt in range(3):
        try:
            field(t)
            break
        except Exception as exc:
            if attempt==2:
                raise
            print('Retry field',sid,repr(exc)[:120],flush=True)
            time.sleep(2+5*attempt)
    if not sectors:
        sectors=[int(q.stem.split('_s')[-1]) for q in sorted((base/'sectors').glob(sid+'_s*.json')) if load(q)['complete']]
        assert len(sectors)==r['searched_sectors']
    def read(s):
        for attempt in range(3):
            try:
                result=cube(t,s)
                print('Cube',sid,s,result['reused_zip'],flush=True)
                return result
            except Exception as exc:
                if attempt==2:
                    raise
                print('Retry cube',sid,s,repr(exc)[:120],flush=True)
                time.sleep(3+attempt*6)
    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(read,sorted(set(sectors))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_id',nargs='+')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--sectors',nargs='+',type=int)
    args=parser.parse_args()
    for sid in args.source_id:
        collect(sid,OUT/'smoke' if args.smoke else OUT,args.sectors)

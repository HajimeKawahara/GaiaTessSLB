"""Retrieve public NASA long-cadence files for identified Selection 6 targets.

Use the MAST per-quarter or campaign files as listed, retaining the
directory records. Fetch serially, persist evidence of missing files,
and accept only the expected FITS product for the requested identifier.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
import io
import re
import time

import requests
from astropy.io import fits

from . import CAT,OUT,dump,sha,load
from .census import source
from .epoch_checks import pin


HOME='https://archive.stsci.edu/pub/'
DEST=OUT/'kepler_light'/'archive'
KNOWN=('3835482','12254688')


def targets(pins):
    data=[q for q in source(CAT/'kepler_targets.csv',pins) if q['matched']=='True']
    assert len(data)==1338 and len({q['source_id'] for q in data})==1236
    def priority(r):
        return (r['number'] not in KNOWN,bool(int(r['total_sectors'])),r['no_nss_solution']!='True',
                r['new_source']!='True',int(r['number']),r['campaign'])
    return sorted(data,key=priority)


def catalog(r):
    n=str(int(r['number'])).zfill(9)
    m=r['mission']
    if m=='Kepler':
        yield 'all','kepler/lightcurves/'+n[:4]+'/'+n+'/',r'kplr'+n+r'-[0-9]+_llc\.fits'
    else:
        assert m=='K2'
        camp=int(r['campaign'])
        for c in {10:[102],11:[111,112]}.get(camp,[camp]):
            path=f'k2/lightcurves/c{c}/{n[:4]}00000/{n[4:6]}000/'
            yield str(c),path,f'ktwo{n}-c{c:02d}_llc'+r'\.fits'


def product(data,r):
    assert len(data)%2880==0 and data.startswith(b'SIMPLE  =')
    with fits.open(io.BytesIO(data),memmap=False) as f:
        assert int(f[0].header['KEPLERID'])==int(r['number'])
        assert f[0].header['OBSMODE'].lower().strip()=='long cadence'
        t=f[1].header
        assert t['TIMESYS'].strip().upper()=='TDB' and t['BJDREFI']==2454833
        assert t['BJDREFF']==0 and t['NAXIS2']>0
        assert len(f[1].data['TIME'])==t['NAXIS2']
        assert {'SAP_FLUX','PDCSAP_FLUX','SAP_QUALITY'}<=set(f[1].columns.names)


def read(url,session,r=None):
    # Public listings are often shared across K2 targets. Read each once.
    assert re.fullmatch(r'[a-zA-Z0-9./_-]+',url) and '..' not in url
    p=DEST/url
    if url.endswith('/'):
        p=p/'index.html'
    meta=p.with_suffix(p.suffix+'.json')
    if p.is_file() and meta.is_file():
        info=load(meta)
        assert info['url']==HOME+url and sha(p)==info['sha256']
        return p,info['status']
    reason='no attempts'
    for j in range(4):
        time.sleep((.15,5.,20.,60.)[j])
        try:
            reply=session.get(HOME+url,timeout=(15.,70.))
            if reply.status_code!=404 or r is not None:
                reply.raise_for_status()
            raw=reply.content
            if r is not None:
                product(raw,r)
            elif reply.status_code==200:
                assert b'href=' in raw and b'Index of' in raw
            p.parent.mkdir(exist_ok=True,parents=True)
            if p.exists():
                assert not meta.exists() and p.read_bytes()==raw
            else:
                tmp=p.with_suffix(p.suffix+'.tmp')
                tmp.write_bytes(raw)
                tmp.replace(p)
            now=datetime.now(timezone.utc).isoformat()
            dump(meta,dict(url=HOME+url,status=reply.status_code,utc=now,modified=reply.headers.get('Last-Modified'),
                           bytes=len(raw),sha256=sha256(raw).hexdigest()))
            return p,reply.status_code
        except (AssertionError,OSError,KeyError,ValueError,requests.RequestException) as e:
            reason=type(e).__name__+' '+str(e)[:120]
            print('Retry',j,url,reason,flush=True)
            if '429' in reason:
                time.sleep(65.)
    raise RuntimeError(url+' '+reason)


def links(raw,pattern):
    files=re.findall(r'href="([A-Za-z0-9._-]+)"',raw)
    return sorted({f for f in files if re.fullmatch(pattern,f)})


def fetch(limit,inspect):
    pending=[]
    total=0
    jobs=targets({})
    with requests.Session() as sess:
        for i,r in enumerate(jobs[:limit],1):
            found=0
            try:
                for part,path,pattern in catalog(r):
                    file=DEST/path/'index.html'
                    if inspect:
                        if not file.is_file():
                            pending.append((i,part,'listing'))
                            continue
                    else:
                        file,_=read(path,sess)
                    for name in links(file.read_text(errors='replace'),pattern):
                        if inspect:
                            if not (DEST/path/name).is_file():
                                pending.append((i,part,'file'))
                                continue
                        else:
                            read(path+name,sess,r)
                        found+=1
            except RuntimeError as e:
                print('Incomplete',i,r['number'],str(e),flush=True)
                pending.append((i,'','retry'))
            total+=found
            if not inspect:
                print('Kepler',i,r['number'],r['campaign'],found,total,flush=True)
            if len(pending)>25 and not inspect:
                break
    print('Long cadence products',total,'pending',len(pending),Counter(r[-1] for r in pending))
    if pending and not inspect:
        raise SystemExit(1)


def record(url,pins,preview=False):
    f=DEST/url
    if url.endswith('/'):
        f=f/'index.html'
    meta=f.with_suffix(f.suffix+'.json')
    if preview and not meta.is_file():
        return None,None
    pin(pins,meta)
    info=load(meta)
    assert info['url']==HOME+url and f.stat().st_size==info['bytes']
    pin(pins,f,info['sha256'])
    assert info['status']==200 or (url.endswith('/') and info['status']==404)
    return f,info['status']


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    action=cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--check',action='store_true')
    action.add_argument('--fetch',action='store_true')
    cli.add_argument('--limit',type=int)
    args=cli.parse_args()
    fetch(args.limit,args.check)

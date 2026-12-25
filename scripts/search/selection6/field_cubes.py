"""Retrieve missing field checks in a separate cache without changing any prior selection.

Use the archive cutout at the catalog position in the interior. Near an
edge request a larger, offset stamp. The target remains at its Gaia
coordinates, and the delivered WCS determines coverage. A frozen previous
footprint answer or an absent image never counts as a negative pulse.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import time
from urllib.parse import urlencode
import zipfile

import numpy as np
import tess_stars2px as tess
from astropy.io import fits
from astropy.wcs import WCS

from scripts.common.archive import http
from . import CAT, ROOT, OUT, load, dump, sha
from .roster import records,index

AREA = OUT/'field_cubes'
CAL = OUT/'pointing/reader/tess_stars2px.py'
NONE = ('Missing sector information for input target. Cutout not performed.',
        'No FFIs found for input target. Cutout not performed.')


@lru_cache(maxsize=1)
def model():
    return tess.TESS_Spacecraft_Pointing_Data()


def aim(row,t):
    s,c,z = (int(row[k]) for k in ('sector','camera','ccd'))
    a,d = (float(t[k]) for k in ('ra','dec'))
    col,y = (float(row[k]) for k in ('col','row'))
    if float(row['margin'])>=5 and int(row['detectors'])==1 and row['reason']=='not requested':
        return a,d,7
    def world(x,y):
        return np.array(tess.tess_stars2px_reverse_function_entry(s,c,z,x,y,scInfo=model())[:2])
    # Point about three pixels into the detector, allowing a large
    # enough stamp around the star for quality and background checks.
    dx = np.clip(1040.-col,-3.,3.) if min(col-44.,2093.-col)<12 else 0.
    dy = np.clip(1024.-y,-3.,3.) if min(y,2049.-y)<12 else 0.
    da,dd = world(col+dx,y+dy)-world(col,y)
    return (a+da)%360.,d+dd,11


def field(path,source,sector):
    ra,dec = (float(source[k]) for k in ('ra','dec'))
    with fits.open(path) as h:
        head = h[1].header
        data = h[1].data
        assert int(head['SECTOR'])==sector and head['TIMESYS']=='TDB'
        cam = int(h[0].header['CAMERA'])
        ccd = int(h[0].header['CCD'])
        x,y = WCS(h[2].header).world_to_pixel_values(ra,dec)
        col = float(head['1CRV5P'])+float(x)
        r = float(head['2CRV5P'])+float(y)
        n,ny,nx = data['FLUX'].shape
        assert n>0 and (nx,ny) in [(7,7),(11,11),(7,27),(27,7),(27,27)]
        assert np.isfinite(x+y)
        inside = (45<=col<=2092 and 1<=r<=2048 and 0<=x<=nx-1 and 0<=y<=ny-1)
        return dict(camera=cam,ccd=ccd,frames=n,size=nx,**(dict(height=ny) if nx!=ny else {}),x=float(x),y=float(y),col=col,row=r,inside=bool(inside))


def plan(part):
    where = CAT/'faint' if part=='faint' else CAT
    stars = index(where/'targets.csv')
    rows = list(records(where/'field_gaps.csv'))
    assert len(rows)==len({(r['source_id'],r['sector']) for r in rows})
    def order(r):
        return (r['tic_id']!='353782850',r['searched']!='0',r['no_nss_solution']!='True',
                r['new_source']!='True',r['reason']!='not requested',-float(r['margin']))
    return [(r,stars[r['source_id']]) for r in sorted(rows,key=order)]


def location(r):
    return AREA/r['source_id']/('s%04d'%int(r['sector']))


def fetch_one(task):
    row,t = task
    sid,tic,sector = row['source_id'],row['tic_id'],int(row['sector'])
    folder = location(row)
    receipt = folder/'product.json'
    if receipt.exists():
        r = load(receipt)
        assert r['source_id']==sid and r['sector']==sector
        return r['status']
    previous = ROOT/'data/raw/tesscut'/('tic%s_s%04d.zip'%(tic or 'unmatched_gaia'+sid,sector))
    reason = row['reason']
    use_previous = (int(row['detectors'])==1 and
        ((reason.startswith('Target lies outside') and float(row['margin'])<=1.5) or
         reason.startswith('No usable TESScut')))
    folder.mkdir(exist_ok=True,parents=True)
    record = dict(source_id=sid,sector=sector,tic_id=tic,projection=row,reused=use_previous)
    if use_previous:
        path = previous
    else:
        path = folder/'cutout.zip'
        ra,dec,n = aim(row,t)
        url = 'https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode(
               dict(ra=ra,dec=dec,x=n,y=n,units='px',sector=sector))
        reply = http(url,path,max_time=420)
        record.update(request=reply)
        if reply['http_status']!='200' or reply['curl_exit']!=0:
            dump(folder/'attempt.json',record)
            return 'retry'
    record.update(archive=str(path.relative_to(ROOT)),digest=sha(path))
    if not zipfile.is_zipfile(path):
        try:
            response = load(path)
        except (ValueError,UnicodeDecodeError):
            response = {}
        if response.get('msg') in NONE or 'No data found' in response.get('msg',''):
            record.update(status='no cutout',reason=response['msg'])
            dump(receipt,record)
            return record['status']
        dump(folder/'attempt.json',record)
        return 'retry'
    candidates = []
    with zipfile.ZipFile(path) as z:
        for i,name in enumerate(s for s in z.namelist() if s.endswith('.fits')):
            f = folder/f'cube_{i}.fits'
            tmp = f.with_suffix('.part')
            tmp.write_bytes(z.read(name))
            q = field(tmp,t,sector)
            tmp.replace(f)
            q.update(path=str(f.relative_to(ROOT)),sha256=sha(f),member=name)
            candidates.append(q)
    assert candidates
    expected = (int(row['camera']),int(row['ccd']))
    chosen = max(range(len(candidates)),key=lambda i:(
        candidates[i]['inside'],(candidates[i]['camera'],candidates[i]['ccd'])==expected,
        min(candidates[i]['col']-44.,2093.-candidates[i]['col'],candidates[i]['row'],2049.-candidates[i]['row'])))
    status = 'inside' if candidates[chosen]['inside'] else 'outside'
    dump(receipt,dict(record,status=status,candidates=candidates,chosen=chosen))
    return status


def retrieve(task):
    try:
        return fetch_one(task)
    except (OSError,ValueError,IndexError,KeyError,zipfile.BadZipFile,AssertionError) as exc:
        print(task[0]['source_id'],task[0]['sector'],type(exc).__name__,str(exc)[:180],flush=True)
        return 'retry'


def run(part,workers,passes,limit):
    todo = plan(part)
    if limit:
        todo = todo[:limit]
    counts = Counter()
    print('checking',len(todo),flush=True)
    for j in range(passes):
        wait = []
        with ProcessPoolExecutor(workers) as pool:
            for i,status in enumerate(pool.map(retrieve,todo),1):
                if status=='retry':
                    wait.append(todo[i-1])
                else:
                    counts[status] += 1
                if i%50==0 or i==len(todo) or i<=5:
                    print('pass',j+1,'items',i,'retry',len(wait),dict(counts),flush=True)
        if not wait:
            return
        todo = wait
        if j+1<passes:
            time.sleep(60.)
    raise RuntimeError(f'{len(todo)} unresolved products')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=['main','faint'])
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--passes',type=int,default=3)
    cli.add_argument('--limit',type=int,default=0)
    run(**vars(cli.parse_args()))

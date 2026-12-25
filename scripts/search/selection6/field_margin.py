"""Try a narrow rectangular stamp where the near-edge cone returned no sector.

Retain the first response. Only archive replies without a cutout qualify.
Use a detector-interior pointing and keep the original Gaia sky position
for both the coverage and the photometry.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import time
from urllib.parse import urlencode
import zipfile

import numpy as np
import tess_stars2px as tess

from scripts.common.archive import http
from . import ROOT,load,dump,sha
from .field_cubes import field,model,plan,location,NONE


def shift(row,t):
    s,c,z = (int(row[k]) for k in ('sector','camera','ccd'))
    x,y = float(row['col']),float(row['row'])
    inside = np.array([np.clip(x,56.,2081.),np.clip(y,12.,2037.)])
    change = np.clip(inside-[x,y],-10.,10.)
    def sky(q):
        return np.array(tess.tess_stars2px_reverse_function_entry(s,c,z,*q,scInfo=model())[:2])
    da,dd = sky([x,y]+change)-sky([x,y])
    w,h = np.where(np.abs(change)>0,27,7)
    return ((float(t['ra'])+da)%360.,float(t['dec'])+dd,int(w),int(h))


def retrieve(item):
    r,t = item
    area = location(r)
    old,receipt = area/'product.json',area/'retry.json'
    response = load(old)
    assert r==response['projection'] and response['status']=='no cutout'
    if receipt.exists():
        assert sha(old)==load(receipt)['original_sha256']
        return load(receipt)['status']
    sector = int(r['sector'])
    a,d,w,h = shift(r,t)
    url = 'https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode(
         dict(ra=a,dec=d,x=w,y=h,units='px',sector=sector))
    path = area/'interior.zip'
    status = http(url,path,max_time=600)
    if status['http_status']!='200' or status['curl_exit']!=0:
        return 'retry'
    row = dict(source_id=r['source_id'],sector=sector,tic_id=r['tic_id'],
               original_sha256=sha(old),projection=r,archive=str(path.relative_to(ROOT)),digest=sha(path),
               request=status,reused=False)
    if not zipfile.is_zipfile(path):
        try:
            msg = load(path)['msg']
        except (KeyError,ValueError):
            return 'retry'
        if msg in NONE or 'No data found' in msg:
            dump(receipt,dict(row,status='no cutout',reason=msg))
            return 'no cutout'
        return 'retry'
    candidates = []
    with zipfile.ZipFile(path) as z:
        for i,name in enumerate(f for f in z.namelist() if f.endswith('.fits')):
            file = area/f'interior_{i}.fits'
            file.write_bytes(z.read(name))
            values = field(file,t,sector)
            values.update(member=name,path=str(file.relative_to(ROOT)),sha256=sha(file))
            candidates.append(values)
    chosen = max(range(len(candidates)),key=lambda i:(candidates[i]['inside'],
                (candidates[i]['camera'],candidates[i]['ccd'])==(int(r['camera']),int(r['ccd']))))
    outcome = 'inside' if candidates[chosen]['inside'] else 'outside'
    dump(receipt,dict(row,status=outcome,candidates=candidates,chosen=chosen))
    return outcome


def run(part,workers):
    todo = [(r,t) for r,t in plan(part) if (location(r)/'product.json').is_file()
            and load(location(r)/'product.json')['status']=='no cutout']
    values = Counter()
    print('edge cases',len(todo),flush=True)
    for j in range(4):
        again = []
        with ProcessPoolExecutor(workers) as pool:
            for pair,r in zip(todo,pool.map(retrieve,todo),strict=True):
                if r=='retry':
                    again.append(pair)
                else:
                    values[r] += 1
                print(pair[0]['tic_id'],pair[0]['sector'],r,flush=True)
        if not again:
            print(values)
            return
        todo = again
        time.sleep(45.)
    raise RuntimeError(f'{len(todo)} pending')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=['main','faint'])
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))

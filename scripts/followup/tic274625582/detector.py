"""Archive same-camera, same-CCD checks using the local Selection 6 image cache."""
import csv
import gzip
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from scripts.search.selection6 import CAT as RAW, ccd, image_ensemble, lead_detector
from measure import CAT, META, T0, PERIOD, inputs, fit, calibrate, design, mad, write
from extract import group


def choose():
    with gzip.open(RAW/'census.csv.gz','rt') as f:
        stars = {r['source_id']:dict(source_id=r['source_id'],tic_id=r['tic_id'],
                 ra=r['ra'],dec=r['dec'],xyz=ccd.vector(r)) for r in csv.DictReader(f)}
    target=stars[META['source_id']]
    keys={lead_detector.detector({'file':path,'sector':path.split('tess-s')[-1][:4]})
          for path in META['inputs'] if path.endswith('astrocut.fits')}
    assert len(keys)==17
    by=defaultdict(list)
    with gzip.open(RAW/'detector_sectors.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['status']!='measured':
                continue
            k=lead_detector.detector(r)
            if k in keys and r['source_id']!=target['source_id']:
                by[k].append(dict(stars[r['source_id']],group=k,record=r))
    for k in sorted(keys):
        peers=by[k]
        others=ccd.choose(target,peers,np.array([r['xyz'] for r in peers]))
        for star,sep in [(r,d) for r,d in others if d>=300.][:16]:
            yield star,sep


def check(item):
    star,sep=item
    s,cam,chip=star['group']
    pins={}
    a=image_ensemble.image(star,pins)
    rec=star['record']
    t,n,flux=group(a.times,a.cad,np.column_stack([a.flux,a.components[:,:4]]))
    stamps=DATA[f's{s}_time']
    if len(t)!=len(stamps) or max(abs(t-stamps))>.01:
        return []
    out=[]
    for name in ('plain','pc4'):
        y=flux[:,0].astype(float)
        pc=flux[:,1:].astype(float) if name=='pc4' else np.empty((len(y),0))
        lc=SimpleNamespace(t=stamps,y=y,cad=n.astype(float)*a.cad,pc=pc,
                           ok=np.ones(len(t),bool),white=mad(np.diff(y))/np.sqrt(2),
                           s=s,product=name)
        for label,center,edges,idx in TESTS[s]:
            m=fit(lc,center,edges,detail=True)
            if m is None:
                continue
            cal=calibrate(lc,edges,DATA['rear'][48,5],1.,1)
            z=(m.v[idx]/m.norm[idx]-cal.bias[idx])/cal.scale[idx]
            out.append(dict(event=label,sector=s,camera=cam,ccd=chip,model=name,
                            other=star['source_id'],other_tic=star['tic_id'],arcsec=sep,z=z,
                            file=rec['file'],sha256=rec['raw_sha256']))
    return out


def jobs():
    result=defaultdict(list)
    with (CAT/'quality.csv').open() as f:
        for r in csv.DictReader(f):
            s=int(r['sector'])
            name=r['event']
            t=float(r['btjd'])
            n=round((t-T0)/PERIOD)
            if name.startswith('scan'):
                h=int(name[5])
                result[s].append((name,t,np.array([[-h/48,h/48]]),0))
            elif name=='rear':
                result[s].append((name,t,design(n,DATA['rear'][48])[1],0))
            else:
                result[s].append((name,T0+n*PERIOD,design(n,DATA['rear'][48])[0],int(name=='early')))
    return result


if __name__=='__main__':
    import multiprocessing as mp
    DATA=inputs()
    TESTS=jobs()
    tasks=[job for job in choose() if job[0]['group'][0] in TESTS]
    print(len(tasks),'comparisons',flush=True)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        rows=[r for part in pool.map(check,tasks) for r in part]
    write(CAT,'detector_peers',rows)
    print(len(rows),'scores',flush=True)

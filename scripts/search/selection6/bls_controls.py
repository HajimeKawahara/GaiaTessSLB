"""Within-target controls for the short-period checks.

Every trial reselects the full original BLS grid for each sign. Reuse
the same phase shifts or segment rotations across the two photometric
products where possible. Real variability remains in these controls.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from . import bls_series as core
from .catalog import write

SEED=521964
SCHEMES=('rotate','shift')
CHUNK=32


def translate(series,rng,kind,period):
    """A common phase offset per sector, or a rotation at each continuous stretch."""
    ts=[]
    ys=[]
    for t,y,cad,s in series:
        if kind=='rotate':
            data=y.copy()
            groups=np.r_[0,np.flatnonzero(np.diff(t)>max(.07,4*cad))+1,len(t)]
            for i,j in zip(groups[:-1],groups[1:],strict=True):
                data[i:j]=np.roll(y[i:j],int((j-i)*rng.random()))
            ts.append(t)
            ys.append(data)
        else:
            assert kind=='shift'
            ts.append(t+rng.uniform(-.5,.5)*period)
            ys.append(y)
    tm=np.concatenate(ts)
    order=np.argsort(tm)
    return tm[order],np.concatenate(ys)[order]


def setup(job):
    curves=core.restore(job)
    (_,_,sigma,grid),pos,neg=core.original(job,curves)
    return curves,sigma,grid,pos,neg


class Cached:
    # Each worker retains the prepared search arrays.
    saved={}


def pack(task):
    job,kind,lo,hi=task
    r,label=job[:2]
    key=r['source_id'],label
    if key not in Cached.saved:
        Cached.saved[key]=setup(job)
    curves,sigma,grid,pos,neg=Cached.saved[key]
    p=float(r['period_days'])
    rng=np.random.default_rng([SEED,int(r['source_id']),SCHEMES.index(kind),lo])
    values=[]
    for j in range(lo,hi):
        t,y=translate(curves,rng,kind,p)
        for sign in [1,-1]:
            v=core.bls.find(t,y,sigma,grid,sign)
            values.append(dict(source_id=r['source_id'],tic_id=r['tic_id'],series=label,scheme=kind,
                             replicate=j,sign=sign,**v))
    return clean((pos,neg,values))


def summarize(obs,all_tests):
    groups=defaultdict(list)
    for r in all_tests:
        groups[r['source_id'],r['series'],r['scheme'],r['sign']].append(r)
    for (sid,series,scheme,sign),trials in groups.items():
        m=obs[sid,series,sign]
        score=m['score']
        z=np.array([v['score'] for v in trials])
        opp=np.array([v['score'] for v in groups[sid,series,scheme,-sign]])
        assert len(z)==len(opp)>0 and [r['replicate'] for r in trials]==list(range(len(z)))
        ge=np.sum(z>=score)
        ge2=np.sum(opp>=score)
        result=dict(source_id=sid,tic_id=trials[0]['tic_id'],series=series,scheme=scheme,sign=sign,**m)
        yield dict(result,n=len(z),ge=ge,opposite_ge=ge2,tail=(ge+1)/(len(z)+1),opposite_tail=(ge2+1)/(len(z)+1),
                   median=np.median(z),p90=np.quantile(z,.90),p99=np.quantile(z,.99),maximum=z.max())


def run(smoke,workers,tic,trials):
    assert smoke or (not tic and trials==4095)
    dest=(OUT/'smoke' if smoke else OUT)/'bls_controls'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(core.jobs(pins,tic,True))
    batches=[(job,method,j,min(j+CHUNK,trials)) for job in tasks
             for method in SCHEMES for j in range(0,trials,CHUNK)]
    print('Grids',len(tasks),'chunks',len(batches),'trials per test',trials,flush=True)
    fits=[]
    actual={}
    with ProcessPoolExecutor(workers) as pool:
        for j,(positive,negative,group) in enumerate(pool.map(pack,batches),1):
            fits+=group
            first=group[0]
            for sign,v in [(1,positive),(-1,negative)]:
                k=first['source_id'],first['series'],sign
                assert actual.setdefault(k,v)==v
            if j<=4 or j%64==0 or len(batches)<100:
                print('Computed',j,len(fits),first['tic_id'],first['series'],first['scheme'],flush=True)
    summary=clean(list(summarize(actual,fits)))
    assert len(summary)==4*len(tasks) and len(summary)*trials==len(fits)
    files={}
    for name,values in [('controls',summary),('maxima',fits)]:
        path=(dest if smoke else CAT)/('bls_'+name+'.csv.gz')
        write(path,values)
        files[path.name]=sha(path)
    counts=dict(stars=len({r['source_id'] for r in summary}),series=len(tasks),checks=len(summary),trials=trials,
                maxima=len(fits),by_scheme=Counter(x['scheme'] for x in summary))
    print(counts,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,summary=counts,files=files))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--trials',type=int,default=4095)
    run(**vars(cli.parse_args()))

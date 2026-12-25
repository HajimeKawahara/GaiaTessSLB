"""Refit the BLS grid outside each TESS sector and each observing season."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import bls_series as core
from .catalog import write


def trial(job):
    r,label=job[:2]
    data=core.restore(job)
    (t,y,sigma,grid),pos,neg=core.original(job,data)
    meta={k:r[k] for k in ('tic_id','source_id','sample','control_tic','no_nss_solution','new_source','flag_bits')}
    meta.update(series=label,sectors=len(data),points=len(t),noise_ppm=1.e6*sigma,grid=sum(len(q[0]) for q in grid),
                direct=len(job[4]),gaia_period=float(r['period_days']),gaia_error=float(r['period_error_days']))
    clocks={1:pos,-1:neg}
    records=[]
    for tag,idx,training,reserved in core.groups(data):
        tm,s,n,g=core.prepare(r,training)
        for sign in (1,-1):
            fit=core.bls.find(tm,s,n,g,sign)
            row=dict(meta,partition=tag,fold=idx,sign=sign,held=' '.join(str(x[3]) for x in reserved),
                     train_sectors=len(training),test_sectors=len(reserved),train_points=len(tm),grid_train=sum(
                     len(b[0]) for b in g))
            values=core.predict(reserved,fit,clocks[sign],sign)
            records.append(dict(**row,**fit,**values))
    summary=[]
    for sign in (1,-1):
        for tag in ['sector','season']:
            folds=[q for q in records if q['partition']==tag and q['sign']==sign]
            usable=[q for q in folds if q['status']=='measured']
            m=dict(meta,**clocks[sign],partition=tag,sign=sign,folds=len(folds),
                  tested=len(usable),train_pass=sum(q['score']>=6. for q in folds),
                  train_seen=sum(q['score']>=6. for q in usable),
                  same=sum(q['aligned']==q['cycles'] for q in usable),
                  correct=sum(q['snr']>0 for q in usable))
            if usable:
                z=np.array([q['snr'] for q in usable])
                limited=np.clip(z,-8.,8.)
                m.update(combined=limited.sum()/np.sqrt(len(z)),best=np.max(z),worst=np.min(z))
                if len(z)>1:
                    m['drop']=(limited.sum()-limited.max())/np.sqrt(len(z)-1)
            summary.append(m)
    return clean((summary,records))


def run(smoke,tic,workers):
    assert smoke or not tic
    pins={}
    dest=(OUT/'smoke' if smoke else OUT)/'bls_partitions'
    dest.mkdir(exist_ok=True,parents=True)
    tasks=list(core.jobs(pins,tic))
    print('Loaded',len(tasks),'light curves',len(pins),'inputs',flush=True)
    results=[]
    trials=[]
    with ProcessPoolExecutor(workers) as pool:
        for j,(m,r) in enumerate(pool.map(trial,tasks),1):
            results+=m
            trials+=r
            if j<=20 or j%20==0:
                print(j,m[0]['tic_id'],m[0]['series'],m[0]['grid'],len(r),flush=True)
    files={}
    for name,items in [('holdout',trials),('partitions',results)]:
        path=(dest if smoke else CAT)/('bls_'+name+'.csv.gz')
        write(path,items)
        files[path.name]=sha(path)
    n=dict(stars=len({r['source_id'] for r in results}),series=len(tasks),groups=len(results),
           fits=len(trials),status=Counter(v['status'] for v in trials))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=n))
    print(n,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

"""Sector rotations at higher resolution for the 40.76-day follow-up.

Recompute integrated profiles every 45 seconds. Once per sector and
replicate, shift every possible duration by the same fraction of the
available positions. Refit every physical model both with and without
each season. Use only information available in the training sectors to
choose the physical scale and timing tested for each sign on held sectors.

These empirical tails are conditional on a selected system. They do
not include a repeat of the original choice of systems or calibrate
the choice of analysis. The sector rotation assumes a stationary null
on the retained samples.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np

from scripts.search.selection3_review import clean
from . import OUT,CAT,sha,dump
from . import lead_grid as lg,lens_kernel as lk,lens_curve as lc,lens_forecast as lf
from . import rank_kernel as rk,clock_ranks
from .lead_map import SID,TIC
from .catalog import write
from .census import source
from .epoch_checks import pin

TRIALS=16383
SEED=815442


def fine(s,curve,w,mu,p,step):
    base=lc.map_times(curve,s,w,mu,p)
    centers=np.arange(curve.t[0],curve.t[-1],step)
    result=np.vstack([lc.parts(curve,centers[i:i+lc.MAX_PIECE],w,mu)
                      for i in range(0,len(centers),lc.MAX_PIECE)])
    valid=result[:,3]>0.
    a,e=result[valid,:2].T
    y=a-base.bias*e
    sigma=e*base.scatter
    assert valid.sum()>500
    return SimpleNamespace(sector=s,start=centers[0],step=step,center=centers[valid],
            scores=y/sigma,error=sigma,y=y,index=np.cumsum(valid)-1,valid=valid)


def block(job):
    lib,grid,q,rates,parts,offset,impact,step=job
    mu=np.sqrt(1.-impact**2)
    w=float(q['central_width_days'])*mu
    p=float(q['period_days'])
    maps=[fine(s,curve,w,mu,p,step) for s,curve in rates.items()]
    # training dimensions, replicate, direction, quantity
    shape=(len(parts)+1,len(next(iter(offset.values()))),2,7)
    best=np.zeros(shape)
    best[:,:,:,0]=-np.inf
    for k,label in enumerate(lk.MODELS):
        h=float(q['uniform_'+label+'_ppm'])*(.4+.6*mu)/.8
        model=[(q,grid,{},maps,lk.contrasts(maps,h))]
        for i,part in enumerate([set(),*parts]):
            train=lf.subset(model,set(rates)-part)
            test=lf.subset(model,part or set(rates))
            _,_,_,subset,values=train[0]
            lookup=rk.lookup(subset,grid)
            result=lk.maxima(lib,subset,grid,lookup,values,offset)
            assert result is not None
            for col in (0,1):
                score,index=result[:,col,1].T
                decision=np.column_stack([score,index,np.zeros(len(index))])
                total,n,peak=lf.evaluate(test,decision,offset,col)
                data=np.column_stack((score,index,np.full(len(index),impact),np.full(len(index),k),
                                      total,n,np.where(n,peak,0.)))
                take=score>best[i,:,col,0]
                best[i,take,col]=data[take]
    print('Impact',impact,'sampled positions',sum(len(g.center) for g in maps),flush=True)
    assert np.isfinite(best).all()
    return best


def summarize(best,parts,grid,original,trials,step):
    tests=[]
    details=[]
    for col,sign in enumerate((1,-1)):
        a=best[:,:,col]
        peak=np.max(np.where(a[1:,:,5]>0,a[1:,:,6],-np.inf),axis=0)
        n=a[1:,:,5].sum(axis=0)
        seasons=np.sum(a[1:,:,5]>0,axis=0)
        sums=a[1:,:,4].sum(axis=0)
        stats,_=lf.metric(sums,n,peak,seasons)
        top=a[0,:,0]
        head=dict(source_id=SID,tic_id=TIC,sign=sign,step_seconds=step*86400.,trials=trials)
        exact=original[sign,0]
        row=dict(head,score=top[0],**clock_ranks.tail(top),**stats,
                 continuous_score=exact['score'],score_offset=top[0]-float(exact['score']))
        tests.append(row)
        for j,v in enumerate(a[:,0]):
            score,index,b,model,value,num,largest=v
            ref=original[sign,j]
            p,t,d=grid[int(index)]
            if j==0:
                s=min(value,np.sqrt(2.)*(value-largest))-.5*d
                assert abs(s-score)<1.e-7
            details.append(dict(head,omitted=j,index=int(index),training_score=score,impact=b,
                     model=lk.MODELS[int(model)],period_days=p,center_btjd=t,mahalanobis2=d,
                     gain=value,count=int(num),largest=largest,
                     continuous_index=ref['index'],continuous_impact=ref['impact'],
                     continuous_model=ref['model'],continuous_score=ref['score']))
    return tests,details


def run(preview,smoke,trials,workers,step_sec):
    assert trials>=3 and 0.<step_sec<=180.
    assert smoke or (not preview and trials==TRIALS and step_sec==45.)
    folder=(OUT/'smoke' if smoke else OUT)/'lead_rotations'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    base=OUT/'smoke' if preview else OUT
    path=base/'lead_grid/clocks.npz'
    lib=base/'lens_search/lens_maxima.so'
    for f in (lib,path):
        pin(pins,f)
    q,rates,parts,_=lg.setup(preview,pins)
    data=base/'lead_grid' if preview else CAT
    original={(int(r['sign']),int(r['test_id'].split('.')[-1])):r for r in
              source(data/'lead_grid_choices.csv.gz',pins) if r['method']=='union'}
    with np.load(path) as bank:
        grid=bank['grid']
    assert len(grid)==16897 and len(original)==2*(len(parts)+1)
    rng=np.random.default_rng(SEED)
    offsets={s:np.r_[0.,rng.random(trials)] for s in sorted(rates)}
    step=step_sec/86400.
    tasks=[(lib,grid,q,rates,parts,offsets,b,step) for b in lg.IMPACTS]
    print(len(tasks),len(rates),len(parts),len(grid),trials,flush=True)
    merged=None
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(block,tasks):
            if merged is None:
                merged=result
            else:
                mask=result[...,0]>merged[...,0]
                merged[mask]=result[mask]
    rows,choices=summarize(merged,parts,grid,original,trials,step)
    files={}
    dest=folder/'controls.npz'
    np.savez_compressed(dest,decisions=merged,sectors=sorted(offsets),
                        offsets=np.stack([offsets[s] for s in sorted(offsets)]))
    files[dest.name]=sha(dest)
    for key,table in [('tests',rows),('choices',choices)]:
        f=(folder if smoke else CAT)/('lead_rotation_'+key+'.csv')
        write(f,clean(table))
        files[f.name]=sha(f)
    stats=dict(clocks=len(grid),impacts=len(tasks),directions=len(rows),trials=trials,
               splits=len(choices),ge=rows[0]['ge'],held_ge=rows[0]['gain_ge'],comparison=rows[0]['comparison'])
    dump(folder/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--step-sec',type=float,default=45.)
    run(**vars(cli.parse_args()))

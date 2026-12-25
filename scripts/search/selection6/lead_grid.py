"""Resolve the grid dependence of the TIC 274625582 photometric clock.

Calculate each profile at continuous times, including at the original
Gaia nodes. Two additional scrambled Sobol disks do not share those
nodes. Test the impact parameter separately from the sampling in time.
The omitted sectors are evaluated only after selection in the remaining
sectors. The time grids are fixed by the astrometry and velocities.

This sensitivity analysis does not set a false-alarm probability.
"""
import argparse
import math
import numpy as np
from scipy.stats import qmc
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import arc_scan,rank_kernel as rk,lens_search as ls,lens_kernel as lk,lens_curve as lc
from .catalog import write
from .census import source
from .lead_map import SID,TIC
from .transfer_math import seasons

LEVEL=13
SEEDS=(702491,925343)
IMPACTS=(0.,.2,.35,.45,.5,.55,.65,.75,.8,.85,.92)
SCANS=('search grid','more chords','disk A','disk B','union','union WD','union point','no cost','Gaussian')


def disks(q,rates,level):
    tmin=min(curve.t[0] for curve in rates.values())
    tmax=max(curve.t[-1] for curve in rates.values())
    original,_=rk.ellipse(q,tmin,tmax)
    a,t,cov,scale,p,c=[float(q[k]) for k in
         ('sigma_period','sigma_tc','covariance_pt','chi2dof','period_days','center_btjd')]
    mat=np.array([[a*a,cov],[cov,t*t]])*max(1.,scale)
    inverse=np.linalg.inv(mat)
    grids=[original]
    for seed in SEEDS:
        u,v=qmc.Sobol(2,scramble=True,seed=seed).random_base2(level).T
        polar=3.*np.sqrt(u)*np.array([np.cos(math.tau*v),np.sin(math.tau*v)])
        dt=np.linalg.cholesky(mat)@polar
        assert np.all(abs(dt[0])<=.06*p)
        grids.append(np.column_stack((p+dt[0],c+dt[1],np.sum(dt*(inverse@dt),axis=0))))
    return np.vstack(grids),np.repeat(np.arange(len(grids)),[len(x) for x in grids])


def match(curve,s,width,mu,tests):
    period,center,_=tests.T
    g=lc.map_times(curve,s,width,mu,float(np.median(period)))
    n=np.rint((np.median(curve.t)-center)/period).astype(int)
    times=center+n*period
    assert g is not None and (period>np.ptp(curve.t)+width).all()
    # The time range in a sector is shorter than one cycle. Also
    # check that rounding did not choose a different accessible cycle.
    assert np.all(times-period<curve.t[0]-width/2.)
    assert np.all(times+period>curve.t[-1]+width/2.)
    parts=np.vstack([lc.parts(curve,times[j:j+lc.MAX_PIECE],width,mu)
                     for j in range(0,len(tests),lc.MAX_PIECE)])
    amp,err,cover,valid=parts.T
    h=amp-g.bias*err
    se=err*g.scatter
    return n,times,cover,valid.astype(bool),h,se


def candidates(tests,group,valid,gain,take):
    mask=valid&take[:,None]
    total=np.sum(np.where(mask,gain,0.),axis=0)
    peak=np.max(np.where(mask,gain,-np.inf),axis=0)
    repeat=np.minimum(total,math.sqrt(2.)*(total-peak))
    repeat[mask.sum(axis=0)<2]=-np.inf
    assert np.all(np.isfinite(tests)) and len(group)==len(tests)
    return repeat


def select(tests,group,fit,q,impact,splits,best):
    n,t,c,valid,y,e=fit
    p0=float(q['central_width_days'])
    mu=math.sqrt(1.-impact**2)
    for model in ('wd','point'):
        expected=float(q['uniform_'+model+'_ppm'])*(.4+.6*mu)/.8
        for sign in (1,-1):
            amp=expected/e
            z=sign*y/e
            robust=lk.evidence(z,amp)
            for kind,value in [('mixture',robust),('normal',z*amp-.5*amp**2)]:
                for part,(label,take) in enumerate(splits):
                    score=candidates(tests,group,valid,value,take)
                    for method in SCANS:
                        if (method=='Gaussian')!=(kind=='normal'):
                            continue
                        if method=='search grid' and impact not in lk.IMPACTS:
                            continue
                        if method in ('union WD','union point') and method.split()[-1].lower()!=model:
                            continue
                        objective=score-tests[:,2]*(0. if method=='no cost' else .5)
                        if method in ('search grid','more chords'):
                            objective[group!=0]=-np.inf
                        elif method in ('disk A','disk B'):
                            objective[(group!=(1 if method=='disk A' else 2))&(np.arange(len(group))!=0)]=-np.inf
                        j=int(np.argmax(objective))
                        high=objective[j]
                        key=(method,sign,part)
                        if key in best and high<=best[key][0]:
                            continue
                        test=('rise' if sign>0 else 'dip')+'.'+method.lower().replace(' ','_')+'.'+str(part)
                        r=dict(test_id=test,method=method,sign=sign,held=label,index=j,disk=group[j],
                               period_days=tests[j,0],center_btjd=tests[j,1],mahalanobis2=tests[j,2],
                               impact=impact,model=model,expected=expected,duration_days=mu*p0,
                               training_n=int(valid[take,j].sum()),score=high)
                        values=[]
                        for k in np.flatnonzero(valid[:,j]):
                            values.append(dict(test_id=test,row=k,cycle=n[k,j],center_btjd=t[k,j],coverage=c[k,j],
                                status='measured',training=take[k],ppm=y[k,j],error=e[k,j],z=y[k,j]/e[k,j],
                                gain=value[k,j]))
                        best[key]=(high,r,values)


def setup(preview,pins):
    jobs=list(arc_scan.groups(preview,pins,0,[TIC]))
    assert len(jobs)==1 and len(jobs[0][1])==1
    q=jobs[0][1][0]
    assert q['source_id']==SID
    _,info,rates=ls.prepare(jobs[0])
    head=OUT/'smoke/lens_search' if preview else CAT
    fits={int(r['sign']):r for r in source(head/'lens_fits.csv.gz',pins)
          if r['source_id']==SID and r['rule']=='repeat'}
    splits=seasons([('lens',[(s,'lens',(r.t,)) for s,r in rates.items()])])
    return q,rates,splits,fits


def run(preview,smoke,level):
    assert smoke or not (preview or level!=LEVEL)
    root=(OUT/'smoke' if smoke else OUT)/'lead_grid'
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    q,rates,parts,original=setup(preview,pins)
    tests,group=disks(q,rates,level)
    print('Clocks',len(tests),len(rates),parts,flush=True)
    ids=sorted(rates)
    splits=[('all',np.ones(len(ids),bool))]
    for part in parts:
        splits.append((' '.join(map(str,sorted(part))),np.array([s not in part for s in ids])))
    best={}
    for b in IMPACTS:
        mu=math.sqrt(1.-b*b)
        width=float(q['central_width_days'])*mu
        subset=[match(rates[s],s,width,mu,tests) for s in ids]
        fit=[np.stack(v) for v in zip(*subset,strict=True)]
        select(tests,group,fit,q,b,splits,best)
        print(b,len(best),flush=True)
    choices=[]
    visits=[]
    summaries=[]
    assert len(best)==len(SCANS)*2*len(splits)
    for method in SCANS:
        for sign in (1,-1):
            records=[]
            full=best[method,sign,0][1]
            initial=original[sign]
            for i in range(len(splits)):
                high,r,events=best[method,sign,i]
                assert np.isfinite(high)
                for e in events:
                    e['sector']=ids[e.pop('row')]
                    n=e['cycle']
                    for k,f in [('ref',initial),('full',full)]:
                        e[k+'_days']=e['center_btjd']-float(f['center_btjd'])-n*float(f['period_days'])
                train=[e for e in events if e['training']]
                test=[e for e in events if not e['training']]
                r.update({'train_'+k:y for k,y in ls.heights(train,sign).items()})
                r.update(ls.heights(test if i else train,sign))
                choices.append(r)
                if i:
                    records+=test
                visits+=events
            assert len({e['sector'] for e in records})==len(records)
            summary=dict(method=method,sign=sign,matching=sum(abs(e['full_days'])<=full['duration_days']/2.
                         for e in records),near_original=sum(abs(e['ref_days'])<=float(initial['duration_days'])/2.
                         for e in records),seasons=len({e['test_id'] for e in records}),
                         gain=sum(e['gain'] for e in records),**ls.heights(records,sign))
            summaries.append(summary)
    products={}
    for name,data in [('choices',choices),('visits',visits),('held',summaries)]:
        path=(root if smoke else CAT)/('lead_grid_'+name+'.csv.gz')
        write(path,clean(data))
        products[path.name]=sha(path)
    path=root/'clocks.npz'
    np.savez_compressed(path,grid=tests,group=group)
    products[path.name]=sha(path)
    result=dict(hypotheses=len(tests),impacts=len(IMPACTS),seasons=len(parts),methods=len(SCANS),
                choices=len(choices),visits=len(visits),sets=len(summaries))
    dump(root/'checks.json',dict(summary=result,files=products,inputs=pins))
    print(result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--level',type=int,default=LEVEL)
    run(**vars(cli.parse_args()))

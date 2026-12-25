"""Conditional pulse and timing recovery for TIC 274625582.

The measured TESS exposures, stellar hypotheses and Gaia error ellipse
are held fixed. Add a finite-source white-dwarf signal to shifted,
standardized noise in a bank of matched filters. Use the same offsets
for every impact parameter and signal. Keep heights tied to the actual
uncertainty at the *unshifted* time. Compare recovered centers to the
injected clock and propagate the period error to two future cycles.

These are conditional experiments on a selected system. They do not
resample the astrometry, learn stellar parameters or repeat selection
of the system. They are neither confidence limits nor discovery odds.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy

import numpy as np

from . import CAT,OUT,sha,dump
from . import lead_grid as lg,lead_dynamics as ld,lead_binary as binary
from . import lead_rotations as rot,lens_curve as lc,lens_kernel as lk,rank_kernel as rk
from .catalog import write
from .census import source
from .epoch_checks import pin
from .lead_map import SID,TIC

TRIALS=2047
STEP=45./86400.
HORIZONS=(60,63)
STATES=('dense.chord','lens.chord','free.free_i','dense.free_i','dense.radius_lo','dense.radius_hi')
# Rotate the measured score map first. As a sensitivity check subtract
# the nominal dense signal before rotating for the last two experiments.
CASES=[('none',False)]+[(k,False) for k in STATES]+[('none',True),(STATES[0],True)]


def signals(fits,rates):
    vec={}
    for label,row in fits.items():
        orbit=binary.Binary(*(float(row[k]) for k in
                          ('period_days','h','k','ci','primary_mass','K','node','primary_radius')))
        center=float(row['center_btjd'])
        np.testing.assert_allclose(orbit.m2,float(row['companion_mass']),rtol=1.e-10)
        early,late=orbit.contact(orbit.nearest())
        assert abs(late-early-float(row['width']))<1.e-9
        for s,r in rates.items():
            n=round((np.median(r.t)-center)/orbit.p)
            lag=r.t-(center+n*orbit.p)
            ok=np.abs(lag)<.75
            h=np.zeros_like(lag)
            h[ok],peak=binary.exposure(orbit,lag[ok],r.cad,float(row['u']),float(row['wd_ratio']))
            assert abs(peak-float(row['expected']))<1.e-6
            vec[s,label]=ld.projected(r,h)
    return vec


def shifted_cells(grids,lookup):
    # One row per distinct (sector, local map position), no change of
    # any search clock, gap, or duplicate-cycle rule.
    offsets=np.cumsum([0]+[len(g.scores) for g in grids])
    idx=lookup[:,2].astype(np.int64)+lookup[:,5]
    assert np.all(idx<offsets[-1])
    positions,columns=np.unique(idx,return_inverse=True)
    sectors=np.searchsorted(offsets[1:],positions,side='right')
    local=positions-offsets[sectors]
    size=np.diff(offsets)[sectors]
    assert np.all((local>=0)&(local<size))
    return columns,sectors,local,size


def response(r,g,w,mu,v,idx):
    # Linear propagation at frozen detector basis, covariance and
    # robust calibration. There is no additional centering of a signal.
    view=copy(r)
    view.v=v
    t=g.center[idx]
    values=np.vstack([lc.parts(view,t[i:i+lc.MAX_PIECE],w,mu)
                      for i in range(0,len(t),lc.MAX_PIECE)])
    assert np.all(values[:,3]==1.)
    return values[:,0]/g.error[idx]


def compact(lib,grid,entries,columns,pairs):
    """Get maximum repeat statistics for the WD and point tests together.

    Use a contiguous block of cells per replicate in the existing
    signed kernel. Columns stand for two positive heights here, not signs.
    """
    n,cols,two=pairs.shape
    assert two==2 and len(entries)==len(columns) and n*cols<2**29
    assert np.all(np.isfinite(pairs)) and np.all((columns>=0)&(columns<cols))
    count=np.bincount(entries[:,0],minlength=len(grid))
    head=np.ascontiguousarray(np.r_[0,np.cumsum(count)],np.int32)
    ptr=np.zeros((len(columns),4),np.int32)
    ptr[:,0]=columns
    ptr[:,2]=n*cols
    shift=np.arange(n,dtype=np.int32)*cols
    val=np.ascontiguousarray(pairs,np.float64)
    penalty=np.ascontiguousarray(.5*grid[:,2],np.float64)
    result=np.empty((n,2,2,2))
    lk.library(lib)(val,ptr,head,penalty,shift,n,len(grid),result)
    keep=result[:,:,1,:]
    assert np.all((keep[:,:,1]>=0)&(keep[:,:,1]<len(grid)))
    k=np.argmax(keep[:,:,0],axis=1)
    return np.column_stack((keep[np.arange(n),k],k))


def check_scores(grid,entries,columns,v,chosen):
    # Check one replicate without the compiled maxima routine.
    index=entries[:,0]
    count=np.bincount(index,minlength=len(grid))
    ok=np.flatnonzero(count)
    head=np.cumsum(count[ok])-count[ok]
    data=v[columns]
    total=np.add.reduceat(data,head,axis=0)
    peak=np.maximum.reduceat(data,head,axis=0)
    score=np.minimum(total,np.sqrt(2.)*(total-peak))-.5*grid[ok,2,None]
    score[count[ok]<2]=-np.inf
    j,k=np.unravel_index(np.argmax(score),score.shape)
    assert abs(chosen[0]-score[j,k])<1.e-8 and list(chosen[1:])==[ok[j],k]


def block(job):
    lib,grid,rates,q,vec,offset,b=job
    mu=np.sqrt(1.-b*b)
    w=float(q['central_width_days'])*mu
    models=np.array([float(q['uniform_'+k+'_ppm'])*(.4+.6*mu)/.8 for k in lk.MODELS])
    maps=[rot.fine(s,r,w,mu,float(q['period_days']),STEP) for s,r in rates.items()]
    entries=rk.lookup(maps,grid)
    cols,sector,cell,size=shifted_cells(maps,entries)
    add={k:np.empty(len(cell)) for k in STATES}
    add['none']=np.zeros(len(cell))
    sigma=np.empty(len(cell))
    z=np.concatenate([g.scores for g in maps])
    clean=z.copy()
    base=np.cumsum([0]+[len(g.scores) for g in maps])
    for h,g in enumerate(maps):
        ok=sector==h
        idx=cell[ok]
        sigma[ok]=g.error[idx]
        for label in STATES:
            vec0=vec[g.sector,label]
            if label==STATES[0]:
                curve=response(rates[g.sector],g,w,mu,vec0,np.arange(len(g.center)))
                clean[base[h]:base[h+1]]-=curve
                add[label][ok]=curve[idx]
            elif ok.any():
                add[label][ok]=response(rates[g.sector],g,w,mu,vec0,idx)
    amp=models/sigma[:,None]
    assert np.isfinite(amp).all() and amp.min()>0.
    shifts=[np.floor(offset[g.sector]*len(g.scores)).astype(int) for g in maps]
    rolls=np.stack(shifts,axis=-1)
    merged=np.empty((len(CASES),len(rolls),4))
    for j in range(0,len(rolls),32):
        where=(rolls[j:j+32,sector]+cell)%size+base[sector]
        for i,(label,subtract) in enumerate(CASES):
            obs=(clean if subtract else z)[where]+add[label]
            paired=lk.evidence(obs[...,None],amp)
            out=compact(lib,grid,entries,cols,paired)
            if j==0:
                check_scores(grid,entries,cols,paired[0],out[0])
            merged[i,j:j+len(out),:3]=out
            merged[i,j:j+len(out),3]=b
    print('Impact',b,'cells',len(cell),'trials',len(rolls)-1,flush=True)
    return merged


def collect(best,grid,cycles,fits):
    # Shift zero is used only as a consistency check.
    threshold=best[0,0,0]
    for (name,removed),trials in zip(CASES,best,strict=True):
        row=fits.get(name)
        for j,(score,k,kind,b) in enumerate(trials[1:],1):
            p,t,cost=grid[int(k)]
            record=dict(tic_id=TIC,source_id=SID,signal=name,subtracted=removed,trial=j,
                        score=score,observed=threshold,strong=score>=threshold,index=int(k),
                        model=lk.MODELS[int(kind)],impact=b,period_days=p,center_btjd=t,mahalanobis2=cost)
            if row:
                record.update(injected_period=float(row['period_days']),injected_center=float(row['center_btjd']),
                              injected_width=float(row['width']),injected_ppm=float(row['expected']))
                dp=p-record['injected_period']
                dt=t-record['injected_center']
                record.update(period_error_s=dp*86400.)
                for code,n in cycles.items():
                    record['error_'+str(code)+'_h']=24.*(dt+n*dp)
            yield record


def aggregate(data,cycles):
    rows=[]
    for name,removed in CASES:
        obs=[r for r in data if (r['signal'],r['subtracted'])==(name,removed)]
        for subset in ('all','strong'):
            if subset=='strong' and name=='none':
                continue
            group=obs if subset=='all' else [r for r in obs if r['strong']]
            record=dict(tic_id=TIC,source_id=SID,signal=name,subtracted=removed,subset=subset,
                    trials=len(obs),observed=obs[0]['observed'],n=len(group),
                    strong=sum(r['strong'] for r in group),wd=sum(r['model']=='wd' for r in group))
            if group:
                cols=['score']
                if name!='none':
                    for k in ('injected_period','injected_center','injected_width','injected_ppm'):
                        record[k]=group[0][k]
                    cols+=['period_error_s']+['error_'+str(k)+'_h' for k in cycles]
                    for k,n in cycles.items():
                        key='error_'+str(k)+'_h'
                        record['cycle_'+str(k)]=n
                        for h in (1,2,4):
                            record['within_'+str(k)+'_'+str(h)+'h']=sum(abs(r[key])<=h for r in group)
                        record['in_pulse_'+str(k)]=sum(abs(r[key])<=12.*r['injected_width'] for r in group)
                for k in cols:
                    quantiles=np.quantile([r[k] for r in group],[.05,.16,.5,.84,.95])
                    for code,x in zip(('05','16','50','84','95'),quantiles,strict=True):
                        record[k+'_q'+code]=x
            rows.append(record)
    return rows


def run(smoke,trials,workers):
    assert 1<=trials<=TRIALS and (smoke or trials==TRIALS)
    path=(OUT/'smoke' if smoke else OUT)/'lead_recovery'
    path.mkdir(exist_ok=True,parents=True)
    pins={}
    q,rates,_,_=lg.setup(False,pins)
    grids=OUT/'lead_grid/clocks.npz'
    controls=OUT/'lead_rotations/controls.npz'
    lib=OUT/'lens_search/lens_maxima.so'
    for f in (grids,controls,lib):
        pin(pins,f)
    with np.load(grids) as data:
        grid=data['grid']
    with np.load(controls) as data:
        offset={s:a[:trials+1] for s,a in zip(data['sectors'],data['offsets'],strict=True)}
        observed=data['decisions'][0,0,0,:4]
    assert len(grid)==16897 and set(offset)==set(rates) and len(rates)==12
    assert all(len(x)==trials+1 and x[0]==0. and np.all((x>=0.)&(x<1.)) for x in offset.values())
    fits={r['model_id'][6:]:r for r in source(CAT/'lead_orbits.csv',pins)
          if r['model_id'].startswith('valid.') and r['model_id'][6:] in STATES}
    assert set(fits)==set(STATES)
    cycles={}
    for r in source(CAT/'lead_alternatives.csv',pins):
        k=int(r['label_cycle'])
        if k in HORIZONS and r['clock']=='dense':
            i=int(r['clock_cycle'])
            for model in fits.values():
                assert abs(float(model['center_btjd'])+i*float(model['period_days'])-float(r['btjd']))<2.
            cycles[k]=i
    assert cycles=={60:88,63:91}
    vec=signals(fits,rates)
    jobs=[(lib,grid,rates,q,vec,offset,b) for b in lg.IMPACTS]
    print(len(jobs),len(fits),len(CASES),len(rates),cycles,trials,flush=True)
    best=None
    with ProcessPoolExecutor(workers) as pool:
        for v in pool.map(block,jobs):
            if best is None:
                best=v.copy()
            else:
                use=v[...,0]>best[...,0]
                best[use]=v[use]
    np.testing.assert_allclose(best[0,0],observed[[0,1,3,2]],atol=1.e-8,rtol=0.)
    np.testing.assert_allclose(best[-1,0],best[0,0],atol=1.e-8,rtol=0.)
    records=list(collect(best,grid,cycles,fits))
    rows=aggregate(records,cycles)
    files={}
    for name,table in [('trials',records),('summary',rows)]:
        f=(path if smoke else CAT)/('lead_recovery_'+name+'.csv.gz')
        write(f,table)
        files[f.name]=sha(f)
    a,b=[r for r in rows if r['signal']==STATES[0] and not r['subtracted']]
    stats=dict(clocks=len(grid),impacts=len(jobs),signals=len(fits),cases=len(CASES),trials=trials,
               experiments=len(records),summaries=len(rows),dense_ge=int(a['strong']),
               dense_within_2h=int(a['within_63_2h']),dense_ge_within_2h=int(b.get('within_63_2h',0)))
    dump(path/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

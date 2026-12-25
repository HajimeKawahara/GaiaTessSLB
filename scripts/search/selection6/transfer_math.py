"""Estimate Gaia timing corrections on other TESS observing seasons.

The curve, duration, clock and orbital side are all selected on training
seasons. The distributions for the held-out data repeat selection on each
rotation. A single shift fraction per sector is shared across the entire
analysis. The choice of target list still used the original survey.
"""
from collections import defaultdict
import math
import numpy as np
from . import rank_kernel as rk,epoch_contrast as ec

GAP=90.


def seasons(streams):
    bounds={}
    for kind,curves in streams:
        for s,k,a in curves:
            x,y=a[0][0],a[0][-1]
            if s in bounds:
                t,u=bounds[s]
                x,y=min(t,x),max(u,y)
            bounds[s]=x,y
    out=[]
    end=-np.inf
    for s in sorted(bounds,key=lambda k:bounds[k]):
        first,last=bounds[s]
        if first-end>GAP:
            out.append(set())
        out[-1].add(s)
        end=max(end,last)
    return out


def selects(options,held,lib,rolls,trials):
    """No held score is read by the rank kernel."""
    peak=np.full((trials+1,2),-np.inf)
    picked=np.full_like(peak,-1,dtype=int)
    best=np.full_like(picked,-1)
    for j,(q,kind,factor,grid,curves,maps) in enumerate(options):
        train=[d for d in maps if d.sector not in held]
        if not train:
            continue
        winner,_,counts=rk.search(lib,train,grid,rolls)
        if winner is None:
            continue
        improve=winner[:,:,0]>peak
        peak[improve]=winner[:,:,0][improve]
        picked[improve]=j
        best[improve]=winner[:,:,1][improve].astype(int)
    if picked[0,0]<0:
        assert not np.any(picked!=-1)
        return
    assert np.all(picked>=0) and np.all(best>=0)
    return peak,picked,best


def held_values(options,held,decision,rolls,col):
    """For each rotation evaluate its single preselected ephemeris."""
    score,which,best=[x[:,col] for x in decision]
    total=np.zeros(len(score))
    n=np.zeros(len(score),int)
    top=np.full(len(score),-np.inf)
    epochs=[]
    for j in np.unique(which):
        idx=np.flatnonzero(which==j)
        q,kind,scale,grid,curves,maps=options[j]
        lookup=grid[best[idx]]
        test=[g for g in maps if g.sector in held]
        entries=rk.lookup(test,lookup)
        for h,g in enumerate(test):
            hits=entries[entries[:,3]==h]
            if not len(hits):
                continue
            trial=idx[hits[:,0]]
            roll=np.floor(rolls[g.sector][trial]*len(g.scores)).astype(int)
            u=g.scores[(hits[:,2]+roll)%len(g.scores),col]
            np.add.at(n,trial,1)
            np.add.at(total,trial,u)
            np.maximum.at(top,trial,u)
        if idx[0]==0:
            epochs.extend(rk.epochs(lookup,test,entries,0,1-2*col))
    assert len(epochs)==n[0]
    assert abs(total[0]-sum(r['rank_z'] for r in epochs))<1.e-8
    return (total,n,top),epochs


def measurements(option,held,index,full):
    q,kind,scale,grid,curves,_=option
    p,c,d2=grid[index]
    w=float(q['central_width_days'])*scale
    w0=float(full['duration_days'])
    p0,c0=map(float,(full['period_days'],full['center_btjd']))
    visits=[]
    for s,tag,data in curves:
        if s not in held:
            continue
        t=data[0]
        for n in range(math.ceil((t[0]-c)/p),math.floor((t[-1]-c)/p)+1):
            when=c+n*p
            offset=math.remainder(when-c0,p0)
            v=dict(sector=s,product=tag,cycle=n,center_btjd=when,full_offset=offset,
                   matching=abs(offset)<=.5*max(w,w0),sigma_btjd=0.,nominal_days=w)
            visits.append(dict(v,**ec.observe(data,when,p,w)))
    summary=ec.summarize(visits)
    for name in ('median_ratio','worst_ratio'):
        summary.pop(name,None)
    for v in visits:
        del v['sigma_btjd']
    return visits,summary


def metric(total,count,top,parts):
    """A Stouffer score and a check excluding each trial's single best visit."""
    score=total/np.sqrt(np.maximum(count,1))
    other=(total-np.where(count,top,0.))/np.sqrt(np.maximum(count-1,1))
    assert np.all(count>=parts)
    eligible=parts>=2
    values=dict(held_visits=int(count[0]),held_seasons=int(parts[0]),
                comparison=int(np.count_nonzero(eligible[1:])),eligible=bool(eligible[0]))
    if count[0]:
        values.update(held_z=score[0],held_peak=top[0])
    if count[0]>=2:
        values['held_other']=other[0]
    if eligible[0]:
        for k,x in [('score',score),('other',other)]:
            use=x[1:][eligible[1:]]
            ge=int(sum(use>=x[0]-1.e-10))
            values[k+'_ge']=ge
            values[k+'_tail']=(ge+1)/(len(use)+1)
    return values,np.column_stack([total,count,np.where(count,top,0.),parts])

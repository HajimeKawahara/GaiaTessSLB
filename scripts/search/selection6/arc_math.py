"""Exposure-averaged pulse ranks in native image sequences.

The nuisance basis is shared by the two extractions. The search statistic
is a sector rank of the time-filtered target projection. Calibrate using
the same time fit at every possible phase. Keep the simultaneous fit as
a diagnostic and never use it to pick a different peak.
"""
from types import SimpleNamespace

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from . import rank_kernel as rk,six_visits,difference_map as sky

LABELS=('target','native','joint')


def contrast(data,c,d,w,half):
    m=six_visits.fit(data[:,0],c,d,w,half)
    if m is None:
        return
    p=sky.op(m,data[:,3:])
    if p is None:
        return
    op,k=p
    y=data[m.sl,1:3]
    native=m.w@y[:,0]
    target,joint=op@y
    b=1./np.linalg.norm(m.w)
    return (target*k,native*b,joint*k,k,b,k,m.coverage,m.n)


def grid(s,data,cad,width,period):
    t=data[:,0]
    half=min(.39*period,max(.75,2.5*width))
    if width>=period*.12 or width<1.5*cad or t[-1]-t[0]<2.*half:
        return
    step=max(.5*cad,min(width/14.,.05))
    centers=np.arange(t[0],t[-1],step)
    samples=[contrast(data,x,cad,width,half) for x in centers]
    valid=np.array([v is not None for v in samples])
    if valid.sum()<80:
        return
    a=np.stack([v for v in samples if v is not None])
    loc=np.median(a[:,:3],axis=0)
    scale=sky.robust(a[:,:3])
    if not np.isfinite(scale).all() or (scale<=0).any():
        return
    z=ndtri((rankdata(a[:,0],method='average')-.5)/len(a))
    return SimpleNamespace(sector=s,step=step,start=t[0],valid=valid,index=np.cumsum(valid)-1,
                 center=centers[valid],scores=np.column_stack((z,-z)),
                 sampled=a,bias=loc,scale=scale,half=half,data=data,cad=cad,width=width)


def fixed(v,c,curve):
    t=np.asarray(v)
    out=dict(core=int(t[-1]),coverage=t[-2],at_btjd=c)
    for j,k in enumerate(LABELS):
        y=(t[j]-curve.bias[j])/t[j+3]
        err=curve.scale[j]/t[j+3]
        out.update({k+'_ppm':y,k+'_error':err,k+'_z':y/err})
    return out


def selected(maps,tests,index,sign):
    """Read each selected cycle and redo the pulse fit at its continuous time."""
    p,c,_=tests[index]
    items=rk.lookup(maps,tests[index:index+1])
    for _,n,i,j,num,_ in items:
        a=maps[j]
        t=c+p*n
        assert abs(t-a.center[i])<.50001*a.step and len(a.center)==num
        q=dict(sector=a.sector,cycle=n,center_btjd=t,trial_btjd=a.center[i],step=a.step,
               duration_days=a.width,windows=num,rank_z=a.scores[i,int(sign<0)],
               grid_ppm=(a.sampled[i,0]-a.bias[0])/a.sampled[i,3])
        value=contrast(a.data,t,a.cad,a.width,a.half)
        if value is None:
            yield dict(q,status='gap')
        else:
            yield dict(q,status='measured',**fixed(value,t,a))


def held(options,chosen,indices,omitted,rolls,col):
    """Apply the training decision to its own omitted sectors on each shift."""
    z=np.zeros(len(indices))
    n=np.zeros(len(indices),int)
    max_z=np.full(len(indices),-np.inf)
    for j in np.unique(chosen):
        tests=options[j][3]
        sub=[g for g in options[j][-1] if g.sector in omitted]
        draw=np.flatnonzero(chosen==j)
        spans=rk.lookup(sub,tests[indices[draw]])
        for k,g in enumerate(sub):
            rows=spans[spans[:,3]==k]
            if not len(rows):
                continue
            trials=draw[rows[:,0]]
            length=len(g.scores)
            shift=np.floor(length*rolls[g.sector][trials]).astype(int)
            val=g.scores[(rows[:,2]+shift)%length,col]
            np.add.at(z,trials,val)
            np.add.at(n,trials,1)
            np.maximum.at(max_z,trials,val)
    return z,n,max_z


def combine(events,sign):
    r=dict(measured=sum(v['status']=='measured' for v in events))
    if not r['measured']:
        return r
    use=[v for v in events if v['status']=='measured']
    assert len({(v['sector'],v['cycle']) for v in use})==len(use)
    for k in LABELS:
        y=np.array([v[k+'_ppm'] for v in use])
        e=np.array([v[k+'_error'] for v in use])
        z=sign*y/e
        m=e**-2
        norm=1./np.sqrt(sum(m))
        h=np.average(y,weights=m)
        values=dict(ppm=h,error=norm,z=h*sign/norm,agree=int(sum(z>0.)),peak=max(z),
                    chi2=sum(((y-h)/e)**2))
        idx=np.argsort(-z,kind='stable')
        s=np.array([v['sector'] for v in use])
        for a,pick in [('drop1',idx[1:]),('drop2',idx[2:]),('elsewhere',np.where(s!=s[idx[0]])[0])]:
            if len(pick):
                values[a]=sign*(m[pick]@y[pick])/np.sqrt(sum(m[pick]))
        r.update({k+'_'+t:f for t,f in values.items()})
    return r

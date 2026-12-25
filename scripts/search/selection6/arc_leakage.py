"""Test for artificial brightening next to the opposite-signed template.

The apparent response to an isolated event includes the fitted local
baseline. Shift a second template with the trial in each calibration
window. Fit its amplitude freely, without asserting two real clocks.
"""
import math
import numpy as np
from scripts.pixels.tic52869343 import pulse
from . import six_visits,difference_map as sky,prf


def condition(data,cad,center,width,half,delta,other):
    m=six_visits.fit(data[:,0],center,cad,width,half)
    if m is None:
        return
    comp=data[m.sl,3:]
    step=pulse(m.dt-delta,other,cad)
    # Remove any constant roundoff left when the second pulse is outside.
    step[abs(m.dt-delta)>.5*(other+cad)]=0.
    fit=sky.op(m,data[:,3:])
    if fit is None:
        return
    u,k=fit
    leak=u@step
    values=data[m.sl,1:3]
    base=u@values
    if np.dot(step,step)>1.e-10:
        design=np.column_stack((m.base,comp,step))
        norm=np.linalg.norm(design,axis=0)
        design=design/np.where(norm>0,norm,1.)
        h=m.h-design@np.linalg.lstsq(design,m.h,rcond=1.e-10)[0]
        if h@h<.002*(m.h@m.h):
            return
        alt=np.linalg.norm(h)
        w=h/(h@h)
        assert abs(w@step)<1.e-6 and abs(w@m.h-1.)<1.e-6
        assert alt<=1.00001*k
        corrected=w@values
    else:
        corrected=base
        alt=k
    return np.r_[base*k,corrected*alt,k,k,alt,alt,leak]


def one(data,cad,c,p,w,n,t2,p2,w2):
    center=c+p*n
    half=min(.39*p,max(.75,2.5*w))
    delta=float(-prf.offset(center,t2,p2))
    meta=dict(btjd=center,cycle=n,delta=delta,duration_days=w,reverse_width=w2,
              touches=abs(delta)<.5*(w+w2),window=abs(delta)<half+.5*w2)
    main=condition(data,cad,center,w,half,delta,w2)
    if main is None:
        return dict(meta,status='sampling or rank')
    rows=[]
    t=data[:,0]
    for test in np.arange(t[0],t[-1],max(.045,2*cad,w/5,np.ptp(t)/120)):
        if abs(prf.offset(test,c,p))<min(.25*p,half+.5*w):
            continue
        q=condition(data,cad,test,w,half,delta,w2)
        if q is not None:
            rows.append(q[:4])
    if len(rows)<20:
        return dict(meta,status='comparison',controls=len(rows))
    off=np.stack(rows)
    err=sky.robust(off)/main[4:8]
    if (err<=0.).any():
        return dict(meta,status='reference noise',controls=len(rows))
    y=(main[:4]-np.median(off,axis=0))/main[4:8]
    result=dict(meta,status='measured',controls=len(off),leak=main[8],surviving=(main[6]/main[4])**2)
    for j,key in enumerate(('plain','raw_joint','adjusted','adj_joint')):
        result.update({key+'_ppm':y[j],key+'_error':err[j],key+'_z':y[j]/err[j]})
    return result


def summarize(events,sign):
    data=[q for q in events if q['status']=='measured']
    result=dict(measured=len(data),touches=sum(v['touches'] for v in data),
                coupled=sum(abs(v['leak'])>.1 for v in data))
    if not data:
        return result
    result.update(worst_leak=max(abs(v['leak']) for v in data),
                  mean_leak=np.mean([v['leak'] for v in data]),minimum_power=min(v['surviving'] for v in data))
    for tag in ('plain','raw_joint','adjusted','adj_joint'):
        y=np.array([v[tag+'_ppm'] for v in data])
        e=np.array([v[tag+'_error'] for v in data])
        w=e**-2
        h=np.average(y,weights=w)
        err=sum(w)**-.5
        z=sign*y/e
        idx=np.argsort(-z,kind='stable')
        ratio=sign*h/err
        sect=np.array([v['sector'] for v in data])
        info=dict(ppm=h,error=err,z=ratio,valid=int(sum(z>0.)),peak=max(z),sector=int(sect[idx[0]]),
                  chi2=sum(((y-h)/e)**2))
        for label,sub in [('drop',idx[1:]),('twice',idx[2:]),('away',np.flatnonzero(sect!=sect[idx[0]]))]:
            if len(sub):
                info[label]=sign*(y[sub]@w[sub])/math.sqrt(sum(w[sub]))
        result.update({tag+'_'+k:v for k,v in info.items()})
    return result

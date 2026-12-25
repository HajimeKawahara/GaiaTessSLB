"""Compare two separate baselines with a pulse after adjacent dip removal.

The bright field fit includes proper motions. For the side comparisons
we subtract four globally fitted image components, without detrending
in time. For local profiles we fit the components simultaneously with
a quadratic and the pulse. The mask can only remove points outside
the central pulse. Translate its geometry with the template on every
control measurement. Tests use a sign convention in which the trial
template is always positive, even for the dimming controls.
"""
from types import SimpleNamespace

import numpy as np

from scripts.common.pulse_search import bin_series,robust_sigma
from scripts.pixels.tic52869343 import mad
from . import detector_series,dip_masks,local_contrasts as lc,prf,six_visits

METHODS=('original','mask','ramp')
NAMES=('native','pc4')
CUTOFF=16


def prepare(a):
    y,_=detector_series.decorrelate(a.flux,a.components)
    return np.vstack((a.times,y,a.flux))


def nearby(curve,level,c,p,w,cad,cycle,sector):
    """Detect a dimming in a sector-level detrending, before the local fit."""
    dt=max(cad,min(1./48.,w/16.))
    if dt<=cad*1.001:
        t,y=curve[0],curve[1]
    else:
        t,b=bin_series(curve[0],dict(flux=curve[1]),dt)
        y=b['flux']
    sigma=robust_sigma(np.diff(y))*1.e6/np.sqrt(2.)/level
    meta=dict(center_btjd=c,duration_days=w,cycle=cycle,sector=sector,noise_ppm=sigma)
    if not (sigma>0 and np.isfinite(sigma)):
        return dict(checked=False,masked=False)
    record,_=dip_masks.detect(t,y/level,dt,meta,p)
    return record


def sample(a,m,method,w,mask):
    dt,h,base=m.dt,m.h,m.base
    u=a.components[m.sl,:4]
    y=a.flux[m.sl]
    if method!='original' and mask['masked']:
        use=~dip_masks.exclusion(dt,w,mask['offset'],mask['span'])
        assert use[abs(dt)<=w/2].all()
        if min(np.count_nonzero((sign*dt>w/2)&use) for sign in (-1.,1.))<max(4,.1/a.cad):
            return
        dt,h,base,u,y=(v[use] for v in (dt,h,base,u,y))
    if method=='ramp':
        # Separate the pre- and post-event levels with a linear bridge.
        base=np.column_stack((base,np.clip(dt/w+.5,0.,1.)))
    design=np.column_stack((base,u/np.maximum(1.e-12,np.linalg.norm(u,axis=0))))
    measurements=[]
    for n in [base.shape[1],design.shape[1]]:
        A=design[:,:n]
        v=h-A@np.linalg.lstsq(A,h,rcond=1.e-10)[0]
        norm=np.linalg.norm(v)
        if norm**2<max(.002*(h@h),1.e-7):
            return
        weights=v/norm
        assert np.isclose(weights@h,norm) and max(abs(weights@A))<1.e-7
        measurements.append([weights@y,norm])
    return np.asarray(measurements)


def controls(a,c,p,w,half):
    t=a.times
    step=max(.04,2*a.cad,w/5,np.ptp(t)/160.)
    for tau in np.arange(t[0],t[-1],step):
        if abs(prf.offset(tau,c,p/2))<min(.18*p,half+w/2):
            continue
        q=six_visits.fit(t,tau,a.cad,w,half)
        if q is not None:
            yield q


def measure(visit,a,m,off,mode,w,mask):
    if m is None:
        return dict(visit,status='sampling')
    score=sample(a,m,mode,w,mask)
    if score is None:
        return dict(visit,status='baseline or rank')
    refs=[sample(a,v,mode,w,mask) for v in off]
    x=np.array([v[:,0] for v in refs if v is not None])
    if len(x)<CUTOFF:
        return dict(visit,status='controls',comparisons=len(x))
    result=dict(visit,status='measured',comparisons=len(x),core=m.n,coverage=m.coverage)
    for j,key in enumerate(NAMES):
        sigma=mad(x[:,j])
        if not (sigma>0 and np.isfinite(sigma)):
            return dict(visit,status='noise')
        y,h=score[j]
        b=np.median(x[:,j])
        result.update({key+'_eps':(y-b)/h,key+'_err':sigma/h,key+'_snr':(y-b)/sigma,
                       key+'_ge':int((x[:,j]>=y).sum()),key+'_inverse_noise':h})
    return result


def binned(visit,curve,level,w):
    """Keep median rates without a temporal polynomial, in nominal target ppm."""
    x=(curve[0]-visit['center_btjd'])/w
    wide=(abs(x)>=1.5)&(abs(x)<=3.)
    if wide.sum()<3:
        return
    h=curve[1:3]
    y=(h-np.median(h[:,wide],axis=1)[:,None])*1.e6/level
    select=abs(x)<3.05
    bins=np.rint(x[select]*10).astype(int)
    local=x[select]
    flux=y[:,select]
    for j in np.unique(bins):
        keep=bins==j
        yield dict(visit,phase=np.median(local[keep]),n=keep.sum(),
                   pc4_ppm=np.median(flux[0,keep]),native_ppm=np.median(flux[1,keep]))


def contrast(a,series,visit,level,p,w,origin):
    c=visit['center_btjd']
    n=visit['cycle']
    sign=visit['sign']
    assert sign in (1,-1) and abs(origin+p*n-c)<1.e-6
    curve=series*[[1.],[sign],[sign]]
    x=SimpleNamespace(times=a.times,cad=a.cad,flux=a.flux*sign,components=a.components)
    dip=nearby(curve,level,c,p,w,x.cad,n,visit['sector'])
    half=min(.39*p,max(.75,2.5*w))
    m=six_visits.fit(x.times,c,x.cad,w,half)
    off=list(controls(x,origin,p,w,half)) if m else []
    temporal=[]
    for mode in METHODS:
        if mode=='mask' and not dip['masked']:
            r=dict(temporal[0])
        else:
            r=measure(visit,x,m,off,mode,w,dip)
        r.update(mode=mode,**dip)
        temporal.append(r)
    sides=[dict(visit,mode=label,**{k:v for k,v in lc.scan(curve,level,c,p,w,origin,side).items()
                                   if k!='center_btjd'}) for label,side in [('near',lc.NEAR),('far',lc.FAR)]]
    return temporal,sides,list(binned(visit,curve,level,w))


def combine(items,level):
    choice={}
    for q in items:
        q['selected']=False
        n=q['cycle']
        if q['status']=='measured' and (n not in choice or q['pc4_err']<choice[n]['pc4_err']):
            choice[n]=q
    selected=list(choice.values())
    out=dict(visits=len(items),measured=len(selected),masked=sum(q['masked'] for q in selected))
    if not selected:
        return out
    for q in selected:
        q['selected']=True
    peak=max(selected,key=lambda x:x['pc4_snr'])
    out.update(best_cycle=peak['cycle'],best_sector=peak['sector'])
    for key in NAMES:
        y=np.array([v[key+'_eps'] for v in selected])*1.e6/level
        e=np.array([v[key+'_err'] for v in selected])*1.e6/level
        inv=1./e**2
        s=inv.sum()**-.5
        a=np.average(y,weights=inv)
        omit=np.arange(len(y))!=np.argmax(y/e)
        out.update({key+'_ppm':a,key+'_error':s,key+'_snr':a/s,key+'_positive':sum(y>0),
                    key+'_chi2':np.sum(((y-a)/e)**2),
                    key+'_other':(np.sum((y*inv)[omit])/np.sqrt(inv[omit].sum()) if omit.any() else None)})
    return out

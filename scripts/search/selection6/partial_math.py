"""Aperture tests at fixed epochs that may have incomplete image coverage.

Use the actual exposure pattern in the target interval. Translate the
same set of good frames, including any holes, onto comparison intervals.
This check does not add detections to the primary image search.
"""
import math
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.pixels.tic52869343 import mad,pulse
from . import prf

MINIMUM=.35
NEEDED=12
MODES=('raw','sky','gap')


def extract(path,ra,dec):
    """Use only persistent pixels, including the finite part of edge stamps."""
    with fits.open(path) as h:
        hdr=h[1].header
        cad=float(hdr['TIMEDEL'])
        assert hdr['TIMESYS']=='TDB'
        x,y=WCS(h[2].header).world_to_pixel_values(ra,dec)
        table=h[1].data
        good=np.isfinite(table['TIME'])&(table['QUALITY']==0)
        t=table['TIME'][good].astype(float)
        f=table['FLUX'][good].astype(float)
        dims=f.shape[1:]
        if len(t)<20:
            return None
        yy,xx=np.indices(dims)
        r=np.hypot(xx-x,yy-y)
        finite=np.mean(np.isfinite(f),axis=0)>=.995
        core=finite&(r<1.6)
        outer=finite&(r>2.5)
        if core.sum()<3 or outer.sum()<10:
            return None
        usable=np.isfinite(f[:,core|outer]).all(axis=1)
        t=t[usable]
        if len(t)<20:
            return None
        light=f[:,core][usable].sum(axis=1)
        sky=f[:,outer][usable]
        background=np.median(sky,axis=1)
        value=light-core.sum()*background
        assert np.diff(t).min()>0
    s=sky-background[:,None]
    s-=np.median(s,axis=0)
    s/=np.maximum(np.std(s,axis=0),1.)
    eig,vec=np.linalg.eigh(s.T@s)
    comps=s@vec[:,-4:]
    comps/=np.maximum(1.,np.sqrt(np.maximum(eig[-4:],0.)))
    info=dict(cadence=cad,frames=len(t),total_pixels=int(finite.size),pixels=int(finite.sum()),
              aperture=int(core.sum()),outer=int(outer.sum()),offset_x=float(x),offset_y=float(y),
              reference=float(np.median(value)))
    return SimpleNamespace(t=t,y=value-np.median(value),u=comps,cad=cad,info=info)


def design(dt,cad,width,half):
    h=pulse(dt,width,cad)
    measure=np.count_nonzero(h>.02)
    before=int(np.sum(dt<-(width+cad)/2))
    after=int(np.sum(dt>(width+cad)/2))
    covered=h.sum()*cad/(width*(.4+.15*math.pi))
    where=np.flatnonzero(np.diff(dt)>max(3.*cad,.06))
    gap=np.max(np.diff(dt),initial=0.)
    fields=dict(coverage=covered,ncore=measure,before=before,after=after,gaps=len(where),longest=gap)
    if not MINIMUM<=covered<=1.15 or measure<2:
        return fields,None,'core'
    if min(before,after)<max(4,min(.12,.4*(half-width/2))/cad):
        return fields,None,'baseline'
    A=np.vander(dt/half,3,increasing=True)
    steps=np.array([np.arange(len(dt))>i for i in where])
    B=np.column_stack((A,steps.T)) if len(steps) else A
    return fields,(A,B,h),None


def filter_flux(mat,y,u):
    """Height and information for a quadratic, sky PCs and gap offsets."""
    a,b,h=mat
    obs=[]
    for v in (a,np.column_stack((a,u)),np.column_stack((b,u))):
        v=v/np.maximum(1.e-12,np.linalg.norm(v,axis=0))
        m=h-v@np.linalg.lstsq(v,h,rcond=1.e-9)[0]
        if m@m<max(.02,.002*(h@h)):
            return
        proto=m/np.linalg.norm(m)
        k=proto@h
        assert np.isclose(k,np.linalg.norm(m)) and max(abs(proto@v))<1.e-7
        obs.append([proto@y,k])
    return np.asarray(obs)


def offsets(a,ix,c,p,w,half):
    """Require a one-to-one match within 0.25 exposures, at a whole-frame lag."""
    t=a.t
    dt=t[ix]-c
    step=max(.04,2*a.cad,w/5,np.ptp(t)/240)
    trial=np.arange(t[0]-dt[0],t[-1]-dt[-1]+a.cad/2,step)
    for offset in np.unique(np.rint((trial-c)/a.cad).astype(int)):
        shift=offset*a.cad
        if abs(shift)<=half+w/2 or abs(prf.offset(shift,0.,p/2))<min(.18*p,half+w/2):
            continue
        # A translated interval may contain extra exposures. Ignore them.
        expected=t[ix]+shift
        j=np.searchsorted(t,expected-.25*a.cad)
        if j[-1]>=len(t) or np.max(abs(t[j]-expected))>.25*a.cad:
            continue
        assert len(set(j))==len(j)
        yield c+shift,j


def fit(a,c,p,w):
    half=min(.39*p,max(.75,2.5*w))
    ix=np.arange(*np.searchsorted(a.t,[c-half,c+half]))
    dt=a.t[ix]-c
    meta,mat,failure=design(dt,a.cad,w,half)
    if failure:
        return dict(meta,status=failure),[]
    own=filter_flux(mat,a.y[ix],a.u[ix])
    if own is None:
        return dict(meta,status='rank'),[]
    comparisons=[]
    for center,j in offsets(a,ix,c,p,w,half):
        # Freeze the target template and trend offsets at the original
        # exposure coordinates, recomputing the image components at each lag.
        q=filter_flux(mat,a.y[j],a.u[j])
        if q is not None:
            comparisons.append((center,q[:,0]))
    d=dict(meta,controls=len(comparisons))
    epochs=[dict(btjd=shift,**dict(zip(MODES,x,strict=True))) for shift,x in comparisons]
    if len(comparisons)<NEEDED:
        return dict(d,status='controls'),epochs
    for i,method in enumerate(MODES):
        x=np.array([y[i] for tau,y in comparisons])
        level=np.median(x)
        noise=mad(x)
        if not (noise>0.):
            return dict(d,status='scatter'),epochs
        rate,k=own[i]
        d.update({method+'_'+h:z for h,z in dict(rate=rate,info=k,zero=level,noise=noise,
                  eps=(rate-level)/k,err=noise/k,snr=(rate-level)/noise,ge=int(np.sum(x>=rate))).items()})
    return dict(d,status='measured'),epochs

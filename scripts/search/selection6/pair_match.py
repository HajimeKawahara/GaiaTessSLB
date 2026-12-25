"""Measure the orbital compatibility of clocks selected without a phase constraint.

Score support at both anchors under the same branch and realization.
As a resolution diagnostic compare to a conditional linear prediction of
unwrapped conjunction phase at the fitted period. Keep this extrapolation
separate from a true coincidence and from signal scale. The moments use
the local Gaia draws and do not define a joint posterior.
"""
import math

import numpy as np

from . import ROOT,load
from .census import BATCH
from .roster import BATCHES
from .epoch_checks import pin
from .chord_test import U


# Near the astrometry reference time. A common phase origin for comparison.
ORIGIN=936.875


def sample_file(star,pins):
    part=star['sample']
    base=BATCHES[part] if part in BATCHES else BATCH[part][1]
    p=base/'targets'/(star['source_id']+'.json')
    pin(pins,p)
    m=load(p)
    assert m['complete'] and m['source_id']==star['source_id']
    path=ROOT/m['match']['orbit_sample_path']
    pin(pins,path,m['match']['sample_sha256'])
    return path


def wrap(x):
    return x-np.floor(x+.5)


def prepare(path):
    with np.load(path) as g:
        p,t,b=g['period'],g['t0'],g['branch']
        proposals=[]
        clocks=[]
        for k in (0,1):
            member=b==k
            cycle=(t[member]-ORIGIN)/p[member]
            vector=np.mean(np.exp(2.j*np.pi*cycle))
            cut=np.angle(vector)/(2.*np.pi)
            u=wrap(cycle-cut)
            center=np.mean(p[member])
            dx=p[member]-center
            y=u-u.mean()
            variance=np.mean(dx**2)
            slope=dx@y/(dx@dx) if variance>0 else 0.
            noise=float(np.std(y-slope*dx))
            clocks.append((center,np.sqrt(variance),cut+u.mean(),slope,noise,abs(vector)))
        for label,tag,col in [('wd','usable_wd','amplitude_wd'),
                              ('point','usable_nsbh','amplitude_point')]:
            i=np.flatnonzero(g[tag])
            y=g['impact'][i]
            height=1.e6*g[col][i]*(1.-U+U*np.sqrt(1.-y*y))/(1.-U/3.)
            proposals.append((label,i,p[i],t[i],b[i],g['duration'][i],height,g['m2'][i]))
    return clocks,proposals,len(p)


def consistency(clock,p,c,w):
    center,sigma,y,slope,noise,r=clock
    dx=p-center
    pred=y+slope*dx
    # A narrow window cannot be distinguished from nearby times in a
    # variable-width peak pair. Add a quarter of the width as a time floor.
    delta=wrap((c-ORIGIN)/p-pred)
    err=math.hypot(noise,.25*w/p)
    value=(dx/max(sigma,1.e-12))**2+(delta/err)**2
    return value,delta*p,err*p,r


def compare(model,p,c,w,height,interval):
    clocks,banks,size=model
    assert p>0. and w>0. and interval>=0
    info=dict(total_draws=size)
    for k,clock in enumerate(clocks):
        d,offset,error,r=consistency(clock,p,c,w)
        info.update({str(key)+str(k):value for key,value in
                     [('d2_',d),('lag_',offset),('err_',error),('concentration_',r)]})
    best=None
    labels=[]
    for label,index,period,t,branch,duration,peak,mass in banks:
        # Locate the first anchor and keep the same integer separation.
        delta=t-c
        dt=delta-np.rint(delta/period)*period
        future=dt+interval*(period-p)
        window=np.maximum(abs(dt),abs(future))/w
        same=window<=.5
        shape=(duration>=.5*w)&(duration<=2.*w)
        ratio=height/peak
        scale=(ratio>=.33)&(ratio<=3.)&shape
        joint=scale&same
        near=np.zeros(len(scale),bool)
        for node in (0,1):
            if info['d2_'+str(node)]<=9. and info['concentration_'+str(node)]>=.7:
                near|=branch==node
        usable=scale&near
        info.update({label+'_'+k:int(np.sum(a)) for k,a in [
            ('draws',np.ones(len(index),bool)),('timing',same),('duration',shape),
            ('scale',scale),('joint',joint),('moment',usable)]})
        if joint.any():
            labels.append(label)
        if scale.any():
            j=np.argmin(np.where(scale,window,np.inf))
            if best is None or window[j]<best['distance']:
                best=dict(nearest=label,distance=float(window[j]),branch=int(branch[j]),
                          draw=int(index[j]),mass=float(mass[j]),height=float(peak[j]),
                          width=float(duration[j]),p=float(period[j]),dt_a=float(dt[j]),dt_b=float(future[j]))
    if best:
        info.update(best)
    info.update(models=' '.join(labels),matched=bool(labels),
                moment=bool(info['wd_moment'] or info['point_moment']))
    return info

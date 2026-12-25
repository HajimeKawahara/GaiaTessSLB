"""Signed local photometry at a period, epoch and width fixed by Gaia.

Use the same center at every epoch. For the second window, match the
variance of a box convolved with the local timing error. No search over
the centroid is made. A wide box reports a mean and may dilute a pulse.
"""
from collections import defaultdict
import math
import numpy as np

from scripts.common.pulse_search import robust_sigma
from . import windows
from .rv import wrap

FLOOR=20
SHIFTS=384
METHODS=('fixed','broadened')


def forecast(q,n):
    p,epoch,sp,sc,cov,ratio=[float(q[k]) for k in ('period_days','center_btjd','sigma_period',
                            'sigma_tc','covariance_pt','chi2dof')]
    delta=sc*sc+n*n*sp*sp+2*n*cov
    assert delta>=-1.e-8
    sigma=math.sqrt(max(0.,delta))*math.sqrt(max(1.,ratio))
    w=float(q['duration_days']) or float(q['central_width_days'])
    return epoch+n*p,sigma,w,math.sqrt(w*w+12*sigma*sigma)


def series(t,y,cad):
    assert np.all(np.isfinite(t+y)) and np.all(np.diff(t)>=0.) and cad>0.
    return windows.cadence_stats(t,(y-np.median(y))*1.e6,cad)


def farther(data,c,p,w,times,info):
    """Check against a second disjoint pair of bands.

    An eclipse in a nearby flank can create a very significant positive
    local contrast. Check both slope and individual sides 1.85 to 3.30
    widths away, rejecting controls that overlap another conjunction.
    Neither band is shifted to optimize the measurements.
    """
    t,y,u,dt,sig=data
    samples=times[(times==c)|(abs(wrap(times-c,p))>3.80*w)]
    if len(samples)<=FLOOR:
        return
    bounds=np.searchsorted(t,samples[:,None]+w*np.array([-3.30,-1.85,-.5,.5,1.85,3.30]))
    lo,hi=bounds[:,::2],bounds[:,1::2]
    n=hi-lo
    ok=(n[:,0]>=max(5.,.75*w/dt)) & (n[:,2]>=max(5.,.75*w/dt))
    if not ok[0] or sum(ok)<=FLOOR:
        return
    lo,hi,n=lo[ok],hi[ok],n[ok]
    l,m,r=((u[hi]-u[lo])/n).T
    v=(m-l)/(r-l)
    left,middle,right=((y[hi]-y[lo])/n).T
    local=middle-((1.-v)*left+v*right)
    ref=np.median(local[1:])
    err=sig*np.sqrt(((1.-v)**2)/n[:,0]+1./n[:,1]+v*v/n[:,2])
    noise=max(1.,robust_sigma(((local-ref)/err)[1:]))
    val=local[0]-ref
    se=err[0]*noise
    info.update(far_controls=len(local)-1,far_ppm=val,far_error=se,far_snr=val/se)
    for k,x in [('far_left',middle-left),('far_right',middle-right)]:
        scale=robust_sigma(x[1:])
        if scale>0.:
            info[k+'_snr']=(x[0]-np.median(x[1:]))/scale


def observe(data,c,p,w):
    """A separate scale from sliding comparisons for each visit and width."""
    t,y,u,dt,sig=data
    if w>=.12*p:
        return dict(status='phase dispersion')
    if w<2.*dt:
        return dict(status='narrow')
    if not np.isfinite(sig) or sig<=0.:
        return dict(status='noise')
    minstep=max(dt,w*.08,np.ptp(t)/SHIFTS)
    trial=np.arange(t[0],t[-1],minstep)
    ref=trial[abs(wrap(trial-c,p))>2.05*w]
    times=np.r_[c,ref]
    keep,diff,err=windows.contrast(data,times,np.full(len(times),w))
    if not len(keep) or keep[0]!=0:
        return dict(status='sampling')
    counts=len(keep)-1
    info=dict(controls=counts)
    if counts<FLOOR:
        return dict(info,status='comparisons')
    # The controls include both signs and any other stellar variability.
    loc=np.median(diff[1:])
    test=(diff-loc)/err
    scale=robust_sigma(test[1:])
    lower=max(1.,scale)
    a=diff[0]-loc
    se=err[0]*lower
    diffs=np.searchsorted(t,times[keep,None]+w*np.array([-1.55,-.65,-.5,.5,.65,1.55]))
    v=(y[diffs[:,1::2]]-y[diffs[:,::2]])/(diffs[:,1::2]-diffs[:,::2])
    left,middle,right=v.T
    for label,x in [('left',middle-left),('right',middle-right)]:
        spread=robust_sigma(x[1:])
        if spread>0:
            info[label+'_snr']=(x[0]-np.median(x[1:]))/spread
    info.update(raw=diff[0],formal=err[0],offset=loc,dispersion=scale,
                above=int(sum(test[1:]>=test[0])),below=int(sum(test[1:]<=test[0])),
                core=int(diffs[0,3]-diffs[0,2]),coverage=(diffs[0,3]-diffs[0,2])*dt/w)
    farther(data,c,p,w,times[keep],info)
    return dict(info,status='measured',ppm=a,error=se,snr=a/se)


def visits(pred,curves):
    p=float(pred['period_days'])
    epoch=float(pred['center_btjd'])
    for sector,kind,data in curves:
        t=data[0]
        for n in range(math.ceil((t[0]-epoch)/p),math.floor((t[-1]-epoch)/p)+1):
            center,sigma,w,wider=forecast(pred,n)
            base=dict(sector=sector,product=kind,cycle=n,center_btjd=center,sigma_btjd=sigma,nominal_days=w)
            for mode,width in zip(METHODS,(w,wider),strict=True):
                yield dict(base,mode=mode,width_days=width,**observe(data,center,p,width))


def summarize(cases):
    # Count a conjunction once, even in overlapping sectors.
    by_cycle=defaultdict(list)
    for r in cases:
        r['used']=False
        if r['status']=='measured':
            by_cycle[r['cycle']].append(r)
    selected=[]
    for k in sorted(by_cycle):
        q=min(by_cycle[k],key=lambda r:(r['error'],r['sector']))
        q['used']=True
        selected.append(q)
    result=dict(attempted=len(cases),tested=len(selected))
    if not selected:
        return result
    x,d,z=[np.array([v[k] for v in selected]) for k in ('ppm','error','snr')]
    sectors=np.asarray([r['sector'] for r in selected])
    scales=[r['sigma_btjd']/r['nominal_days'] for r in selected]
    weights=d**-2
    mean=np.average(x,weights=weights)
    result.update(positive=int(sum(x>0)),negative=int(sum(x<0)),
                  median_ratio=np.median(scales),worst_ratio=max(scales),
                  amplitude=mean,error=weights.sum()**-.5,snr=mean*np.sqrt(weights.sum()),
                  chi2=np.sum(((x-mean)/d)**2),peak=z.max(),trough=z.min(),
                  sectors=len(set(sectors)),replaced=sum(r['product']=='direct' for r in selected))
    for side in ['left','right']:
        key=side+'_snr'
        if all(key in a for a in selected):
            result[side]=sum(a[key] for a in selected)/np.sqrt(len(selected))
    distant=[a for a in selected if 'far_snr' in a]
    result['remote_n']=len(distant)
    if distant:
        m,d,r=[np.array([v[k] for v in distant]) for k in ('far_ppm','far_error','far_snr')]
        weights2=d**-2
        avg=np.average(m,weights=weights2)
        result.update(remote_ppm=avg,remote_error=weights2.sum()**-.5,remote_positive=int(sum(m>0)),
                      remote_snr=avg*np.sqrt(weights2.sum()))
        for label in ('far_left','far_right'):
            col=label+'_snr'
            if all(col in a for a in distant):
                result[label]=sum(a[col] for a in distant)/np.sqrt(len(distant))
        if len(distant)>1:
            keep=np.arange(len(distant))!=np.argmax(r)
            result['remote_drop']=np.sum((m*weights2)[keep])/np.sqrt(weights2[keep].sum())
    for side,order in [('rise',-z),('dip',z)]:
        i=np.argsort(order,kind='stable')[0]
        result[side+'_sector']=selected[i]['sector']
        result[side+'_cycle']=selected[i]['cycle']
        for label,keep in [('drop',np.arange(len(z))!=i),('elsewhere',sectors!=sectors[i])]:
            if any(keep):
                result[side+'_'+label]=np.sum((x*weights)[keep])/np.sqrt(weights[keep].sum())
    return result

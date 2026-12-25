"""Look for repeats at a single sampled ephemeris, including periods above 50 d.

The times, sign control and grid-score thresholds are exploratory. These scores
are correlated across widths and orbit draws and have no global sigma meaning.
"""
import numpy as np

from scripts.common.pulse_search import robust_sigma
from .fast import scan


def windows(z,series):
    """Conjunctions for every sampled period and reference time in usable windows."""
    t0,p = z['t0'],z['period']
    blocks = []
    counts = np.zeros(len(p),int)
    for meta,lc in series:
        t = lc['time']
        lo,hi = t[0]+1,t[-1]-1
        if hi<=lo:
            continue
        n = np.ceil((lo-t0)/p).astype(int)
        hit = t0+n*p
        indices = []
        while (hit<hi).any():
            at = np.flatnonzero(hit<hi)
            indices.append((at,hit[at]))
            counts[at]+=1
            hit=hit+p
        blocks.append((meta,lc,indices))
    return blocks,counts


def pool(z,series,width):
    blocks,counts = windows(z,series)
    # No orbit draw can bridge two windows, even before gaps and quality cuts.
    if counts.max()<2:
        return dict(two_windows=0)
    pick = counts>=2
    geom = (z['impact']<1) & z['detached']
    choices={}
    testable=np.zeros(len(pick),bool)
    for relative in (.65,1.,1.5):
        totals=np.zeros(len(pick))
        largest=np.full(len(pick),-np.inf)
        smallest=np.full(len(pick),np.inf)
        n=np.zeros(len(pick),int)
        pos=np.zeros(len(pick),int)
        w = float(np.clip(relative*width,.06,1.5))
        for meta,lc,indices in blocks:
            if not indices or not any(pick[ix].any() for ix,_ in indices):
                continue
            dt=meta['search_bin_days']
            time,y=lc['time'],lc['search_flux']
            centers=np.arange(time[0]+1.,time[-1]-1.,dt)
            trial=scan(time,y,centers,max(4*dt,w),dt)
            trial/=max(1.,robust_sigma(trial))
            for at,times in indices:
                nearest=np.clip(np.rint((times-centers[0])/dt).astype(int),0,len(centers)-1)
                local=trial[nearest]
                ok=np.isfinite(local)&pick[at]
                idx=at[ok]
                scores=np.clip(local[ok],-8.,8.)
                totals[idx]+=scores
                n[idx]+=1
                pos[idx]+=scores>0
                largest[idx]=np.maximum(largest[idx],scores)
                smallest[idx]=np.minimum(smallest[idx],scores)
        testable |= n>=2
        for name,sign,peak,positive in [('positive',1,largest,pos),('negative',-1,-smallest,n-pos)]:
            score=sign*totals/np.sqrt(np.maximum(n,1))
            other=(sign*totals-peak)/np.sqrt(np.maximum(n-1,1))
            limit=np.where(n==2,4.5,3.)
            strength=np.minimum(score/6.,other/limit)
            # Require recurrent signals even on a light curve containing one extreme event.
            supported=(n>=2)&(positive>=np.ceil(.6*n))
            for subset,allowed in [('all',supported),('geometry',supported & geom)]:
                key=name+'_'+subset
                if not allowed.any():
                    continue
                k=np.argmax(np.where(allowed,strength,-np.inf))
                if key in choices and choices[key]['strength']>=strength[k]:
                    continue
                choices[key]=dict(score=score[k],other_snr=other[k],strength=strength[k],
                    observed=n[k],positive=positive[k],width=w,draw=k,branch=z['branch'][k],
                    period=z['period'][k],center=z['t0'][k],transits=geom[k],compact=z['usable'][k])
    return dict(two_windows=int(pick.sum()),measured=int(testable.sum()),
                geometry_measured=int((testable & geom).sum()),**choices)

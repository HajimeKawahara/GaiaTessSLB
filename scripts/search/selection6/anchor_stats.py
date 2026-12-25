"""Period refinement excluding the trigger sector, with both signs and rotations."""
from dataclasses import dataclass

import numpy as np
from scripts.common.pulse_search import robust_sigma,bin_series
from .fast import scan

LIMIT=.04
STEP=.12
MULT=4.
REPEATED=np.sqrt(2.)
NAMES=('bright','dim','repeat','eclipse')


@dataclass
class Block:
    sector:int
    periods:np.ndarray
    cycle:int
    location:np.ndarray
    scores:np.ndarray
    centers:np.ndarray
    duration:float


def period_grid(p,dp,w,baseline):
    assert p>0. and dp>=0. and w>0. and baseline>=0.
    span=min(MULT*dp,LIMIT*p)
    if span==0.:
        return np.array([p])
    cycles=max(1.,np.ceil(baseline/(p-span)))
    half=max(1,int(np.ceil(cycles*span/(STEP*w))))
    return p+np.arange(-half,half+1)*(span/half)


def filtered(curve,w):
    t,y,cad=curve
    step=max(cad,min(1./48.,w/8))
    if step>1.001*cad:
        t,b=bin_series(t,dict(flux=y),step)
        y=b['flux']
    if len(t)<25:
        return
    width=max(4*step,w)
    axis=np.arange(t[0]+.6+.5*width,t[-1]-.6-.5*width,min(step,width/10.))
    if len(axis)<40:
        return
    score=scan(t,y,axis,width,step)
    valid=np.isfinite(score)
    if valid.sum()<40:
        return
    arr=score[valid]
    score[valid]=np.clip((arr-np.median(arr))/max(1.,robust_sigma(arr)),-8.,8.)
    return axis,score,width


def pieces(s,c,periods,item):
    if item is None:
        return
    axis,scan_scores,width=item
    good=np.isfinite(scan_scores)
    scores=scan_scores[good]
    index=np.cumsum(good)-1
    dt=axis[1]-axis[0]
    n=np.ceil((axis[0]-c)/periods).astype(int)
    last=np.floor((axis[-1]-c)/periods).astype(int)
    for j in range(int(n.min()),int(last.max())+1):
        if j==0:
            continue
        selected=np.flatnonzero((n<=j)&(j<=last))
        if not len(selected):
            continue
        real=c+periods[selected]*j
        x=np.rint((real-axis[0])/dt).astype(int)
        usable=good[x]
        if not usable.any():
            continue
        assert max(abs(axis[x]-real))<dt*.5001
        yield Block(s,selected[usable],j,index[x[usable]],scores,axis[x[usable]],width)


def unique(blocks,size):
    """At most one exposure window at each orbit index. Earliest sector wins ties."""
    taken={}
    for b in sorted(blocks,key=lambda q:(q.sector,q.cycle)):
        first=taken.setdefault(b.cycle,np.zeros(size,bool))
        use=~first[b.periods]
        first[b.periods]=True
        if use.any():
            yield Block(b.sector,b.periods[use],b.cycle,b.location[use],b.scores,b.centers[use],b.duration)


def maxima(blocks,size,rolls,count):
    """Compare the best stack and the best stack requiring survival without its top peak.

    All epochs on one sector have a common shift among valid samples.
    The identity is the first row. Coverage and event count are kept fixed.
    """
    tally=np.zeros(size,int)
    for b in blocks:
        tally[b.periods]+=1
    tested=np.flatnonzero(tally)
    if not len(tested):
        return {},{},tally
    keys=NAMES if (tally>=2).any() else NAMES[:2]
    top={k:np.full(count,-np.inf) for k in keys}
    chosen={}
    new=np.full(size,-1,int)
    new[tested]=np.arange(len(tested))
    parts=[(new[b.periods],b.location,b.scores,(rolls[b.sector]*len(b.scores)).astype(int)) for b in blocks]
    n=tally[tested]
    root=np.sqrt(n)
    denom=np.sqrt(np.maximum(1,n-1))
    for i in range(0,count,32):
        j=min(i+32,count)
        data=np.zeros((j-i,len(tested)))
        high=np.full_like(data,-np.inf)
        low=-high
        for which,at,values,shifts in parts:
            v=values[(at+shifts[i:j,None])%len(values)]
            data[:,which]+=v
            high[:,which]=np.maximum(v,high[:,which])
            low[:,which]=np.minimum(v,low[:,which])
        for name,repeat,total,peak in [('bright','repeat',data,high),('dim','eclipse',-data,-low)]:
            merit=total/root
            top[name][i:j]=merit.max(axis=1)
            if i==0:
                chosen[name]=tested[merit[0].argmax()]
            if repeat in top:
                drop=(total-peak)/denom
                merit=np.minimum(merit,REPEATED*drop)
                merit[:,n<2]=-np.inf
                top[repeat][i:j]=merit.max(axis=1)
                if i==0:
                    chosen[repeat]=tested[merit[0].argmax()]
    assert all(np.isfinite(z).all() for z in top.values())
    return chosen,top,tally


def at_peak(blocks,k,c,period):
    rows=[]
    for b in blocks:
        j=np.searchsorted(b.periods,k)
        if j>=len(b.periods) or b.periods[j]!=k:
            continue
        rows.append(dict(sector=b.sector,cycle=b.cycle,center_btjd=c+period*b.cycle,
                         sampled_btjd=b.centers[j],duration_days=b.duration,
                         observed=b.scores[b.location[j]],samples=len(b.scores)))
    assert rows and len(rows)==len({q['cycle'] for q in rows})
    return rows


def describe(label,rows):
    sign=1 if label in ('bright','repeat') else -1
    sectors=np.asarray([v['sector'] for v in rows])
    scores=np.asarray([v['observed'] for v in rows])*sign
    n=len(rows)
    score=scores.sum()/np.sqrt(n)
    result=dict(sign=sign,measured=n,measured_sectors=len(set(sectors)),positive=np.sum(scores>0),
                score=score,peak=scores.max(),floor=scores.min())
    other=None
    if n>=2:
        other=(scores.sum()-scores.max())/np.sqrt(n-1)
        result.update(drop=other)
    if len(set(sectors))>1:
        left=[scores[sectors!=s] for s in np.unique(sectors)]
        result['drop_sector']=min(z.sum()/np.sqrt(len(z)) for z in left)
    result['merit']=min(score,REPEATED*other) if label in ('repeat','eclipse') else score
    return result

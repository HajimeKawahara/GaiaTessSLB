"""Local detector contrasts independent of the quadratic pulse fit.

Compare a fixed central interval with two separate shoulders. Use the
same cadence, segments and coverage requirement on many other windows
in the sector. The noise is a local scale, not a false alarm probability.
"""
import numpy as np
from scripts.pixels.tic52869343 import mad
from .prf import offset

NEAR=(.65,1.45)
FAR=(2.8,3.6)
CORE=(-.35,.35)


def values(t,f,centers,width,core=CORE,side=NEAR):
    """Means of exposure centers. A spanning gap invalidates the region."""
    cad=np.median(np.diff(t))
    bounds=np.array([core,(-side[1],-side[0]),side])
    assert 0 < side[0] < side[1] and -side[0] < core[0] < core[1] < side[0]
    a,b=np.moveaxis(np.searchsorted(t,centers[:,None,None]+bounds*width),2,0)
    expected=np.diff(bounds).ravel()*width/cad
    # Compare every region at identical times for both detector series.
    count=b-a
    ok=np.all((count>=2)&(count>=.65*expected),axis=1)
    # Count internal separations greater than a third of the interval.
    for j,size in enumerate(expected):
        blocks=np.r_[0,np.cumsum(np.diff(t)>max(2.1,size/3)*cad)]
        span=blocks[np.maximum(b[:,j]-1,0)]-blocks[np.minimum(a[:,j],len(t)-1)]
        ok&=span<=0
    sums=np.c_[np.zeros(len(f)),np.cumsum(f,axis=1)]
    means=(sums[:,b]-sums[:,a])/np.maximum(count,1)
    left=means[:,:,0]-means[:,:,1]
    right=means[:,:,0]-means[:,:,2]
    contrasts=np.stack((left,right,(left+right)/2),axis=-1)
    assert contrasts.shape==(len(f),len(centers),3)
    return contrasts,ok,count,expected


def scan(curve,rate,c,p,w,zero,side=NEAR,core=CORE):
    t=curve[0]
    cad=float(np.median(np.diff(t)))
    info=dict(center_btjd=c,cadence_days=cad,core_lo=core[0],core_hi=core[1],
              side_lo=side[0],side_hi=side[1])
    if side[1]*w>=.49*p:
        return dict(info,status='cycle overlap')
    step=max(w*.18,1.25*cad,np.ptp(t)/360)
    grid=np.arange(t[0],t[-1],step)
    grid=grid[abs(offset(grid,zero,p))>(side[1]+.6)*w]
    data,ok,counts,sizes=values(t,curve[1:3]*1.e6/rate,np.r_[c,grid],w,core,side)
    info.update(core_count=counts[0,0],left_count=counts[0,1],right_count=counts[0,2],
                coverage=counts[0,0]/sizes[0],controls=ok[1:].sum())
    if not ok[0]:
        return dict(info,status='sampling')
    if ok[1:].sum()<16:
        return dict(info,status='comparison')
    for j,name in enumerate(('pc4','native')):
        for k,contrast in enumerate(('left','right','mean')):
            null=data[j,1:,k][ok[1:]]
            obs=data[j,0,k]
            diff=obs-np.median(null)
            err=mad(null)
            if not (np.isfinite(diff) and np.isfinite(err) and err>0):
                return dict(info,status='dispersion')
            tag=name+'_'+contrast
            info.update({tag+'_ppm':diff,tag+'_err':err,tag+'_snr':diff/err,tag+'_ge':(null>=obs).sum()})
    return dict(info,status='measured')


def combine(visits):
    """One visit per cycle. Drop the same strongest PC4 visit for both sides."""
    best={}
    for r in visits:
        r['selected']=False
        n=r['cycle']
        if r['status']=='measured' and (n not in best or r['pc4_mean_err']<best[n]['pc4_mean_err']):
            best[n]=r
    rows=list(best.values())
    result=dict(visits=len(visits),measured=len(rows))
    if not rows:
        return result
    for r in rows:
        r['selected']=True
    top=np.argmax([v['pc4_mean_snr'] for v in rows])
    result['best_cycle']=rows[top]['cycle']
    keep=np.arange(len(rows))!=top
    for mode in ('pc4','native'):
        for k in ('left','right','mean'):
            key=mode+'_'+k
            x=np.array([r[key+'_ppm'] for r in rows])
            h=np.array([r[key+'_err'] for r in rows])**-2
            value=np.average(x,weights=h)
            err=h.sum()**-.5
            z=np.sum((x*h)[keep])/np.sqrt(h[keep].sum()) if any(keep) else None
            result.update({key+'_ppm':value,key+'_err':err,key+'_snr':value/err,
                            key+'_other':z,key+'_positive':np.sum(x>0)})
        for suffix in ('snr','other'):
            a,b=[result[mode+'_'+d+'_'+suffix] for d in ('left','right')]
            result[mode+'_lower_'+suffix]=min(a,b) if a is not None else None
    return result

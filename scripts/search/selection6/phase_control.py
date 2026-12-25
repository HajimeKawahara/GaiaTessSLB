"""Within-target checks of a maximum from the full periodic discovery grid.

These empirical controls reuse the photometry, preserve its sampling and
correlation only approximately, and are not a survey false-alarm probability.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.timeseries import BoxLeastSquares

from scripts.common.pulse_search import robust_sigma
from scripts.search.selection3_review import clean
from . import OUT, dump, load, sha
from .diagnose import sectors


def grids(p,err,width,cadence,span):
    """Mirror the original capped search AND its refinement for both signs."""
    def original(p,e):
        spacing=max(width*p/(4*max(span,p)),1.e-8)
        needed=max(3,int(np.ceil(6*e/spacing))+1)
        trial=np.unique(np.r_[p,np.linspace(max(.1,p-3*e),p+3*e,min(501,needed))]) if e>0 else np.array([p])
        widths=np.unique(np.clip(np.array([.5,1,2])*width,max(2*cadence,.005),min(.2*trial.min(),3.)))
        widths=widths[(widths>0)&(widths<trial.min())]
        return trial,widths,needed>501
    blocks=[original(p,err)]
    if blocks[0][2]:
        n=max(2,int(np.ceil(24*err*max(span,p+3*err)/(width*(p-3*err)*480))))
        u=np.linspace(p-3*err,p+3*err,n+1)
        blocks.extend(original((a+b)/2,(b-a)/6) for a,b in zip(u,u[1:]))
        assert not any(z[2] for z in blocks[1:])
    return [(periods,widths) for periods,widths,_ in blocks]


def find(t,y,noise,blocks,sign=1):
    model=BoxLeastSquares(t,-sign*y,dy=noise)
    result=None
    for periods,widths in blocks:
        power=model.power(periods,widths,objective='snr')
        k=np.nanargmax(power.power)
        score=float(power.depth_snr[k])
        if result is None or score>result['score']:
            result=dict(score=score,period=power.period[k],center=power.transit_time[k],
                        width=power.duration[k],depth=power.depth[k]*1.e6)
    return result


def curves(base,sid):
    target=load(base/'targets'/(sid+'.json'))
    info=target['match']
    z=[]
    for f,d in sectors(target,base):
        meta=f['sector']
        z.append((d['time'],d['search_flux'],meta['search_bin_days'],meta['sector']))
    return info,target['periodic_result'],z


def inputs(info,e,z):
    p,dp,w=[float(info[k]) for k in ['period_days','period_error_days','duration_days']]
    t=np.concatenate([v[0] for v in z])
    y=np.concatenate([v[1] for v in z])
    cadence=np.median([v[2] for v in z])
    order=np.argsort(t)
    noise=robust_sigma(np.diff(y[order]))/np.sqrt(2)
    blocks=grids(p,dp,w,cadence,np.ptp(t))
    a=find(t[order],y[order],noise,blocks)
    assert abs(a['score']-e['formal_depth_snr'])<1.e-7*max(1.,a['score'])
    assert abs(a['period']-e['period_days'])<1.e-7*p
    return t,y,order,blocks,noise



def assess(sid,runs,base=OUT):
    info,e,z=curves(base,sid)
    t,y,order,blocks,noise=inputs(info,e,z)
    peak=find(t[order],y[order],noise,blocks)
    neg=find(t[order],y[order],noise,blocks,-1)
    p=float(info['period_days'])
    rng=np.random.default_rng([int(sid),20261223,3])
    stats=dict(source_id=sid,tic_id=info['tic_id'],sectors=len(z),peak=peak,negative=neg,
               noise_ppm=1.e6*noise,reference_sha256=sha(base/'targets'/(sid+'.json')),
               method='Keep the observed period grid, noise estimate and duration bank for both null schemes.')
    groups=[]
    i=0
    for time,flux,dt,sector in z:
        for q in np.split(np.arange(i,i+len(time)),np.flatnonzero(np.diff(time)>max(.07,4*dt))+1):
            if len(q)>1:
                groups.append(slice(q[0],q[-1]+1))
        i+=len(time)
    keep={}
    for kind in ['rotate_segments','shift_sectors']:
        if kind=='shift_sectors' and len(z)<2:
            continue
        maxima=np.empty(runs)
        for j in range(runs):
            if kind=='rotate_segments':
                flux=y.copy()
                for group in groups:
                    flux[group]=np.roll(y[group],rng.integers(group.stop-group.start))
                result=find(t[order],flux[order],noise,blocks)
            else:
                shifted=np.concatenate([tm+rng.uniform(-.5*p,.5*p) for tm,*_ in z])
                idx=np.argsort(shifted)
                result=find(shifted[idx],y[idx],noise,blocks)
            maxima[j]=result['score']
        keep[kind]=maxima
        stats[kind]=dict(n=runs,ge=int(sum(maxima>=peak['score'])),
                         q50_90_95_99=np.quantile(maxima,[.5,.9,.95,.99]).tolist())
    dest=base/'period_controls'
    dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/(sid+'.npz'),**keep)
    stats['samples_sha256']=sha(dest/(sid+'.npz'))
    dump(dest/(sid+'.json'),clean(stats))
    print(info['tic_id'],peak['score'],neg['score'],stats['rotate_segments'],stats.get('shift_sectors'),flush=True)


def work(task):
    return assess(*task)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source_id',nargs='+')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--runs',type=int,default=2000)
    args=cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(work,[(sid,args.runs) for sid in args.source_id]))

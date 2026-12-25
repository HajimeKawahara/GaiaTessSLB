"""Conjunction coverage and signed photometry for individual OpenOrbit draws.

This diagnostic does not condition on selecting a detection. Use a frozen
box contrast on the original binned flux, with the predicted duration varying
from draw to draw. Count both signed maxima. A permissive multi-cycle flag
triggers the older quadratic-template and phase sideband checks. The sum of
squared nominal pulse-to-noise ratios is a sensitivity proxy only.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from scripts.common.pulse_search import robust_sigma
from scripts.search.selection3_review import clean,write_table
from . import ROOT,OUT,CAT,CONTROL,load,dump,sha
from .roster import BATCHES,records
from .diagnose import sectors,periodic
from .review import repeated,flags

DEST=OUT/'windows'


def cadence_stats(t,f,dt):
    """Cumulative sums keep the cost linear in data points and trial windows."""
    sig=robust_sigma(np.diff(f))/np.sqrt(2)
    return (t,np.concatenate(([0.],np.cumsum(f))),
            np.concatenate(([0.],np.cumsum(t-t[0]))),dt,sig)


def contrast(data,c,w):
    """Two flanks estimate a local linear baseline at the mean in-transit time."""
    t,y,u,dt,sigma=data
    if not np.isfinite(sigma) or sigma<=0:
        return np.array([],int),np.empty(0),np.empty(0)
    # Leave a gap of 0.15 widths between each reference band and the pulse.
    indices=np.searchsorted(t,c[None,:]+np.array([-1.55,-.65,-.5,.5,.65,1.55])[:,None]*w[None,:])
    n=indices[1::2]-indices[::2]
    # Demand 70% of the core and 50% of each local reference band.
    ok=np.flatnonzero((n[1]>=np.maximum(3,.70*w/dt)) & (n[0]>=np.maximum(4,.45*w/dt))
                      & (n[2]>=np.maximum(4,.45*w/dt)))
    lo,hi=indices[::2,ok],indices[1::2,ok]
    n=n[:,ok]
    a,b,d=(u[hi]-u[lo])/n
    v=(b-a)/(d-a)
    left,core,right=(y[hi]-y[lo])/n
    diff=core-(1-v)*left-v*right
    err=sigma*np.sqrt(1/n[1]+(1-v)**2/n[0]+v**2/n[2])
    return ok,diff,err


def calibrate(data,w):
    """Use a robust empirical scatter floor from sliding windows on the same sector."""
    t,_,_,dt,_=data
    samples=np.arange(t[0],t[-1],max(dt,w/6))
    _,y,dy=contrast(data,samples,np.full_like(samples,w))
    return max(1.,robust_sigma(y/dy)) if len(y)>=20 else 1.


def observations(z,series):
    # Period and conjunction are already in TDB. A very long event relative to
    # the period would put a different conjunction in the comparison baseline.
    good=np.flatnonzero(z['usable'] & (z['duration']>0) & (z['duration']<.3*z['period']))
    if not len(good):
        return None
    p,epoch,w,amp=[z[k][good] for k in ('period','t0','duration','amplitude')]
    assert (amp>0).all() and (p>0).all()
    rows=[]
    for m,lc in series:
        t=lc['time']
        first=np.ceil((t[0]-epoch)/p).astype(int)
        last=np.floor((t[-1]-epoch)/p).astype(int)
        num=np.maximum(0,last+1-first)
        if not num.any():
            continue
        idx=np.repeat(np.arange(len(good)),num)
        cycle=first[idx]+np.arange(len(idx))-np.repeat(np.cumsum(num)-num,num)
        c=epoch[idx]+cycle*p[idx]
        data=cadence_stats(t,lc['flux'],m['search_bin_days'])
        j,y,err=contrast(data,c,w[idx])
        if not len(j):
            continue
        k=idx[j]
        ref=np.unique(np.quantile(w[k],[.1,.5,.9]))
        scale=np.interp(w[k],ref,[calibrate(data,width) for width in ref])
        # Sum the expected S/N in quadrature, separately from the measured sign.
        sig=err*scale
        rows.append((good[k],cycle[j],y,sig,np.full(len(k),m['sector'])))
    if not rows:
        return None
    k,n,y,err,s=[np.concatenate(x) for x in zip(*rows)]
    # One datum per orbit cycle even if two nearby sectors see its center.
    order=np.lexsort((err,n,k))
    keep=order[np.r_[True,(np.diff(k[order])!=0)|(np.diff(n[order])!=0)]]
    return tuple(x[keep] for x in (k,n,y,err,s))


def score(z,obs):
    """Record visits, simulated strength, and the most recurrent signal of each sign."""
    total=len(z['t0'])
    count=np.sum(z['usable'])
    summary=dict(draws=total,positive_draws=count,
                 observable_draws=0,repeat_draws=0,three_draws=0,
                 strength6_draws=0,repeat6_draws=0,p90_covered=None,
                 pos_pass=False,neg_pass=False)
    best={}
    if obs is None:
        return summary,best
    k,n,y,err,s=obs
    j,loc,v=np.unique(k,return_index=True,return_counts=True)
    # The predicted local contrast uses the nominal pulse height and a box.
    # It is optimistic for a limb-darkened pulse. Do not infer detection rates.
    pred=z['amplitude'][k]/err
    sensitivity=np.sqrt(np.add.reduceat(pred**2,loc))
    summary.update(observable_draws=len(j),repeat_draws=sum(v>=2),three_draws=sum(v>=3),
                   strength6_draws=sum(sensitivity>=6),repeat6_draws=sum((sensitivity>=6)&(v>=2)),
                   p90_covered=np.quantile(sensitivity,.9))
    clipped=np.clip(y/err,-8,8)
    for sign,name in [(1,'pos'),(-1,'neg')]:
        signed=sign*clipped
        sums=np.add.reduceat(signed,loc)
        top=np.maximum.reduceat(signed,loc)
        passed=np.add.reduceat((signed>0).astype(int),loc)
        snr=sums/np.sqrt(v)
        other=(sums-top)/np.sqrt(np.maximum(1,v-1))
        strength=np.minimum(snr/6,other/np.where(v==2,4.5,3.))
        allowed=(v>=2)&(passed>=.6*v)
        if not allowed.any():
            continue
        a=np.argmax(np.where(allowed,strength,-np.inf))
        d=j[a]
        summary.update({name+'_pass':strength[a]>=1,name+'_score':snr[a],
                        name+'_after':other[a],name+'_cycles':v[a],
                        name+'_agree':passed[a],name+'_draw':d})
        sl=slice(loc[a],loc[a]+v[a])
        best[name]=dict(draw=d,center=z['t0'][d],period=z['period'][d],
                        width=z['duration'][d],height_ppm=1.e6*z['amplitude'][d],
                        impact=z['impact'][d],branch=z['branch'][d],
                        snr=snr[a],other=other[a],strength=strength[a],
                        cycles=n[sl].tolist(),sectors=s[sl].tolist(),
                        ppm=(1.e6*y[sl]).tolist(),err=(1.e6*err[sl]).tolist())
    return summary,best


def evaluate(task):
    part,sid=task
    base=BATCHES[part]
    path=base/'targets'/(sid+'.json')
    output=DEST/'targets'/path.name
    if output.exists() and load(output)['signature']==sha(path):
        return
    survey=load(path)
    assert survey['complete'] and survey['source_id']==sid
    t=survey['match']
    data=ROOT/t['orbit_sample_path']
    assert sha(data)==t['sample_sha256']
    keys=('usable','duration','period','t0','amplitude','impact','branch')
    with np.load(data) as file:
        z={k:file[k] for k in keys}
    series=[]
    if z['usable'].any() and survey['searched_sectors']:
        series=[(r['sector'],lc) for r,lc in sectors(survey,base)]
        assert len(series)==survey['searched_sectors']
    obs=observations(z,series)
    counts,best=score(z,obs)
    stats=dict(source_id=sid,tic_id=t['tic_id'],sample=part,
               sectors=survey['searched_sectors'],**counts)
    item=dict(signature=sha(path),counts=stats,best=best)
    if counts['pos_pass']:
        b=best['pos']
        # Reference the first actually sampled conjunction for the public epoch.
        first=b['center']+min(b['cycles'])*b['period']
        e=dict(event_id=sid+'_window',period_days=b['period'],center_btjd=first,
               duration_days=b['width'],formal_depth_snr=b['snr'])
        with np.load(data) as file:
            z=dict(file)
        event,detail=periodic(t,series,z,e,'window')
        measure=repeated(t,event,series)
        item.update(event=event,detail=detail,review={**measure,**flags(event,measure)})
    dump(output,clean(item))


def collect():
    tally=Counter()
    outcomes=[]
    inputs={}
    selected=[]
    for t in records(CAT/'targets.csv'):
        sid=t['source_id']
        path=DEST/'targets'/(sid+'.json')
        assert sid not in inputs
        inputs[sid]=sha(path)
        a=load(path)
        assert a['signature']==sha(BATCHES[t['sample']]/'targets'/path.name)
        r=a['counts']
        assert r['source_id']==sid and r['sample']==t['sample']
        assert r['draws']>=r['positive_draws']>=r['observable_draws']>=r['repeat_draws']>=r['three_draws']>=0
        assert r['observable_draws']>=r['strength6_draws']>=r['repeat6_draws']
        assert r['pos_pass']==('event' in a)
        outcomes.append(r)
        tally['all']+=1
        for k in ('sectors','positive_draws','observable_draws','repeat_draws',
                  'three_draws','strength6_draws','repeat6_draws','pos_pass','neg_pass'):
            tally[k]+=int(r[k]>0)
        if 'event' in a:
            event=a['event']
            x=a['review']
            tally['shared']+=int(event['shared'])
            tally['focus']+=int(x['focus'])
            selected.append({k:v for k,v in {**event,**x}.items()
                             if not isinstance(v,(dict,list))})
    assert len(inputs)==len(list((DEST/'targets').glob('*.json')))
    write_table(DEST/'opportunities.csv',outcomes)
    write_table(DEST/'window_events.csv',selected)
    dump(DEST/'signatures.json',inputs)
    dump(DEST/'summary.json',dict(sources=tally))
    print('Complete',tally,flush=True)


def run(workers,watch,smoke):
    global DEST
    if smoke:
        DEST=OUT/'smoke/windows'
    (DEST/'targets').mkdir(exist_ok=True,parents=True)
    inputs=[Path(__file__),*[Path(__file__).with_name(k+'.py') for k in
              ('diagnose','review','roster')],CAT/'targets.csv',
             *[v/'run_manifest.json' for v in BATCHES.values()]]
    state={str(f.relative_to(ROOT)):sha(f) for f in inputs}
    marker=DEST/'manifest.json'
    if marker.exists() and not smoke:
        assert state==load(marker)
    else:
        dump(marker,state)
    seen=set()
    with ProcessPoolExecutor(workers) as pool:
        while True:
            final=all(load(d/'progress.json')['stage']=='complete' for d in BATCHES.values())
            for part,d in BATCHES.items():
                todo=[(part,p.stem) for p in sorted((d/'targets').glob('*.json'))
                      if p.stem not in seen and load(p)['complete']]
                if smoke:
                    todo=sorted(todo,key=lambda r:int(r[1]) not in CONTROL)[:smoke]
                for i,_ in enumerate(pool.map(evaluate,todo,chunksize=8),1):
                    if i%500==0:
                        print('Checked',part,i,len(todo),flush=True)
                seen.update(s for _,s in todo)
                print('Checked',part,len(todo),'total',len(seen),flush=True)
            if smoke:
                return
            if final:
                break
            if not watch:
                return
            time.sleep(240)
    collect()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',type=int,default=0)
    run(**vars(cli.parse_args()))

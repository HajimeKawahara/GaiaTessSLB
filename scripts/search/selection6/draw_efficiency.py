"""Separate clock sampling and photometric sensitivity in pulse injections.

At each independent true clock evaluate the expected signal-to-noise
after the same sector model and offsets. Reconstruct which injected
visits are reachable by any original model regardless of flux. This is
a conditional diagnostic for the injected profiles, not a prior on
lens occurrence or an additional detection statistic.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import math

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import draw_search as ds,draw_injections as di,lens_curve as lc
from .catalog import write
from .census import source


def sensitivity(v,q):
    """Use the normalized projected precision of the unperturbed series."""
    p,c,w,mu,h=[float(q[k]) for k in ('period_days','center_btjd','duration_days','mu','peak')]
    shape=h*di.model(v.t,v.cad,p,c,w,mu)
    l,_=lc.precision(v.t,v.tau,v.ratio)
    first=lc.apply(l,v.ratio,shape)
    offset=v.a.T@shape
    raw=shape@first/v.white**2
    removed=offset@v.inv@offset/v.white**2
    assert removed>=-1.e-5 and raw-removed>=-max(1.e-7,1.e-6*raw)
    return dict(samples=len(v.t),white=v.white,tau=v.tau,ratio=v.ratio,positive=int(sum(shape>0.)),
                apparent=shape@shape/v.white**2,raw=raw,removed=removed,
                information=max(0.,raw-removed),cross=shape@v.v/v.white**2)


def nearest(actual,expected):
    k=np.searchsorted(actual,expected)
    left=np.maximum(0,k-1)
    right=np.minimum(k,len(actual)-1)
    chosen=np.where(abs(actual[left]-expected)<=abs(actual[right]-expected),left,right)
    return chosen,abs(actual[chosen]-expected)


def overlap(bank,grids,epochs,width):
    """Match time windows without requiring the search to pick the same node."""
    actual=np.sort(np.array(epochs))
    n=np.zeros(len(bank.amp),int)
    hits=np.zeros(len(bank.amp),int)
    for g in grids:
        k=g.idx[g.entries[:,0]]
        t=bank.center[k]+bank.period[k]*g.entries[:,1]
        n+=np.bincount(k,minlength=len(n))
        j,err=nearest(actual,t)
        match=err<=.5*width
        if match.any():
            key=np.unique(k[match]*len(actual)+j[match])
            hits+=np.bincount(key//len(actual),minlength=len(n))
    assert np.all(hits<=n) and np.all(hits<=len(actual))
    return n,hits


def measure(item):
    job,q,events,peak=item
    meta,z,bank,curves,rates,status,rolls,grids=ds.prepare(job,3)
    sid=meta['source_id']
    basic={k:q[k] for k in ('source_id','tic_id','group','g_mag','flag_bits','model','period_days',
                             'duration_days','peak','need','events')}
    assert basic['source_id']==sid
    info=[dict(source_id=sid,tic_id=q['tic_id'],sector=s,**sensitivity(curve,q))
          for s,curve in rates.items()]
    total=sum(v['information'] for v in info)
    raw=sum(v['raw'] for v in info)
    white=sum(v['apparent'] for v in info)
    assert total<=raw+1.e-4 and raw<=white+1.e-4
    epochs=[float(v['center_btjd']) for v in events]
    counts,hits=overlap(bank,grids,epochs,float(q['duration_days']))
    denom=np.maximum(counts,len(epochs))
    eligible=counts>=int(q['need'])
    aligned=eligible&(5*hits>=4*denom)
    available=int(sum(eligible))
    best={}
    if available:
        j=int(np.argmax(np.where(eligible,hits/denom,-1.)))
        best=dict(draw=bank.draw[j],grid_model=('wd','point')[bank.model[j]],
                  grid_period=bank.period[j],grid_center=bank.center[j],grid_duration=bank.width[j],
                  offered=counts[j],hits=hits[j],best_share=hits[j]/denom[j])
    assert available==int(peak['covered_models'])
    assert bool(aligned.any()) or peak['match']=='False'
    row=dict(basic,**best,sectors=len(info),ideal_snr=math.sqrt(total),white_snr=math.sqrt(white),
             before_trends=math.sqrt(raw),data_numerator=sum(v['cross'] for v in info),
             available=available,matched=int(sum(aligned)),matched_models=int(sum(
                 aligned&(bank.model==int(q['model']=='point')))),
             matched_scales=int(sum(aligned&(abs(np.log(bank.amp/float(q['peak'])))<=math.log(2.)))),
             matched_phases=int(sum(eligible&(hits>=int(q['need'])))),
             recovered0=peak['recovered'])
    return clean((row,info))


def aggregate(detail,trials):
    for g in ('all',)+di.STRATA:
        members=[r for r in detail if g=='all' or g==r['group']]
        for scale in di.MULTIPLIERS:
            for band,lo,hi in [('all',0.,np.inf),('low',0.,3.),('mid',3.,6.),('high',6.,np.inf)]:
                active=[r for r in members if lo<=scale*r['ideal_snr']<hi and r['recovered0']=='False']
                values=[trials[r['source_id'],str(scale)] for r in active]
                assert not any(q['preexisting']=='True' for q in values)
                yield dict(group=g,scale=scale,snr_bin=band,trials=len(active),
                           same_bank_possible=sum(r['matched']>0 for r in active),
                           matching_scale=sum(r['matched_scales']>0 for r in active),
                           found_times=sum(q['match']=='True' for q in values),
                           recovered=sum(q['recovered']=='True' for q in values),
                           recovered_reachable=sum(q['recovered']=='True' and r['matched']>0
                                                   for q,r in zip(values,active,strict=True)))


def run(smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    folder=(OUT/'smoke' if smoke else OUT)/'draw_efficiency'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    def data(name):
        path=OUT/'smoke/draw_injections' if preview else CAT
        return source(path/('draw_injection_'+name+'.csv'),pins)
    truth={r['source_id']:r for r in data('cases') if r['status']=='injected'}
    trials={(r['source_id'],r['scale']):r for r in data('results')}
    events=defaultdict(list)
    for r in data('events'):
        events[r['source_id']].append(r)
    stars=[q for q in ds.population(pins) if q['source_id'] in truth]
    assert len(stars)==len(truth)==len(events)==len(trials)//4
    with patch.object(ds,'population',lambda _:stars):
        jobs=ds.tasks(pins)
    work=[(j,truth[k],events[k],trials[k,'0.0']) for j in jobs if (k:=j[0]['source_id'])]
    print('Stars',len(work),'inputs',len(pins),flush=True)
    detail=[]
    rates=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(q,v) in enumerate(pool.map(measure,work[:limit]),1):
            detail.append(q)
            rates.extend(v)
            if i%50==0:
                print('Test',i,len(rates),flush=True)
    summary=list(aggregate(detail,trials))
    files={}
    for name,data in [('efficiency',summary),('sensitivity',detail),('information',rates)]:
        f=(folder if smoke else CAT)/('draw_'+name+'.csv')
        write(f,data)
        files[f.name]=sha(f)
    stats=dict(stars=len(detail),sectors=len(rates),bins=len(summary),
               reachable=sum(r['matched']>0 for r in detail),
               expected_high=sum(r['ideal_snr']>=6. for r in detail))
    dump(folder/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)
    for r in summary:
        if r['group']=='all' and r['scale']==1.:
            print(r,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

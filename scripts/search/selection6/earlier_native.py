"""Remeasure earlier-mission clocks, with common cadences and independent fluxes.

Measure all predicted visits on the pipeline and aperture curves, including
unremarkable ones that did not trigger. For a single event also record the
measurements away from the selected event at the period of its closest
compatible draw. This extrapolation is conditional. A centroid contrast
in pixels after removing the fitted pointing motion provides a separate
check on spacecraft or blend effects. It cannot localize an emitter.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
from types import SimpleNamespace

import numpy as np

from scripts.search.selection3_review import clean
from scripts.pixels.tic52869343 import mad

from . import CAT,dump,sha
from . import earlier_panel as panel,kepler_light as kl
from . import arc_shapes as shapes,local_contrasts as lc,prf
from .catalog import write


def centered(v):
    a=np.isfinite(v)
    result=np.zeros(len(v))
    if a.sum()>=20:
        result[a]=v[a]-np.median(v[a])
    return result


def components(q):
    # Position corrections and sky light are nuisance variables.
    # Leave measurements of the stellar centroid out of this design.
    x,y,b=(centered(q[k]) for k in ('dx','dy','background'))
    raw=np.column_stack((x,y,b,centered(x*x+y*y)))
    scale=np.std(raw,axis=0)
    valid=scale>1.e-12
    u,s,_=np.linalg.svd(raw[:,valid]/scale[valid],full_matrices=False)
    return u[:,s>1.e-8]


def residual(y,u):
    ok=np.isfinite(y)
    if ok.sum()<20:
        return np.full(len(y),np.nan)
    baseline=np.column_stack((np.ones(len(y)),u))
    keep=ok
    for k in range(3):
        beta=np.linalg.lstsq(baseline[keep],y[keep],rcond=1.e-9)[0]
        r=y-baseline@beta
        a=r[ok]
        d=mad(a)
        keep=ok&(np.abs(r-np.median(a))<=5*d)
        if d<1.e-12 or sum(keep)<20:
            break
    return r


def prepare(q):
    u=components(q)
    info=dict(time=q['time'],cad=q['cad'],terms=u.shape[1])
    for band in ('pdc','sap'):
        f=(q[band]/np.median(q[band])-1.)*1.e6
        for sign in ('1','-1'):
            series=SimpleNamespace(flux=f*int(sign),components=u,times=q['time'],cad=q['cad'])
            curve=np.vstack((q['time'],residual(f,u)*int(sign),series.flux))
            info[band,sign]=series,curve
    xy=np.array([residual(q['cx'],u),residual(q['cy'],u)])
    ok=np.isfinite(xy).all(axis=0)
    info['position']=q['time'][ok],xy[:,ok]
    return info


def displacement(series,c,w,p,t0):
    t,xy=series['position']
    if len(t)<24:
        return dict(status='no centroid')
    step=max(.10*w,2*series['cad'],np.ptp(t)/300.)
    trial=np.arange(t[0],t[-1],step)
    trial=trial[abs(prf.offset(trial,t0,p))>2.2*w]
    a,ok,_,_=lc.values(t,xy,np.r_[c,trial],w)
    if not ok[0] or ok.sum()<=24:
        return dict(status='coverage')
    z=a[:,ok,2]
    delta=z-np.median(z[:,1:],axis=1)[:,None]
    error=np.array([mad(v[1:]) for v in z])
    if (error<=1.e-12).any():
        return dict(status='dispersion')
    # Supply an empirical comparison for the two-axis contrast. Do not
    # assume independent centroid axes or Gaussian tails.
    radius=np.linalg.norm(delta/error[:,None],axis=0)
    ge=np.sum(radius[1:]>=radius[0])
    return dict(status='measured',x=delta[0,0],y=delta[1,0],ex=error[0],ey=error[1],
                distance=np.linalg.norm(delta[:,0]),scaled=radius[0],trials=len(radius)-1,
                ge=ge,tail=(ge+1.)/len(radius))


def anchors(clock,sections):
    p,c,w=[float(clock[k]) for k in ('period_days','center_btjd','duration_days')]
    original={int(x) for x in clock['cycles'].split()}
    found={}
    for s,series in sections.items():
        t=series['time']
        for n in range(math.ceil((t[0]-c)/p),math.floor((t[-1]-c)/p)+1):
            time=c+p*n
            nearby=int((abs(t-time)<=.5*w).sum())
            proposal=(-nearby,abs(t-time).min(),s)
            if n not in found or proposal<found[n]:
                found[n]=proposal
    for n in sorted(found):
        count,delta,s=found[n]
        if clock['kind']=='single' and n==0:
            assert s==int(clock['seed_section'])
        yield dict(test_id=clock['test_id'],sector=s,cycle=n,center_btjd=c+p*n,
                   original=n in original,sample='full',distance_days=delta,core=-count)


def process(task):
    sid,tests,file,group=task
    series={k:prepare(q) for k,q in kl.read(file,group,True).items()}
    summaries=[]
    epochs=[]
    readings=[]
    flanks=[]
    for q in tests:
        c,p,w=[float(q[k]) for k in ('center_btjd','period_days','duration_days')]
        if w>=.12*p:
            samples=[]
        else:
            samples=list(anchors(q,series))
        ident={k:q[k] for k in ('source_id','tic_id','number','mission','sign','kind','test_id')}
        assert sid==q['source_id']
        for v in samples:
            setdata=series[v['sector']]
            chart=displacement(setdata,v['center_btjd'],w,p,c)
            epochs.append(dict(ident,**{k:x for k,x in v.items() if k!='test_id'},
                               terms=setdata['terms'],**{'centroid_'+k:x for k,x in chart.items()}))
        for name in ('pdc','sap'):
            data=[]
            bands=[]
            for v in samples:
                one,sides=shapes.per_epoch(v,q,*series[v['sector']][name,q['sign']],name)
                one.update(original=v['original'])
                data.append(one)
                bands+=sides
            unselected=[r for r in data if not r['original']]
            extra=[r for r in bands if r['cycle'] in {x['cycle'] for x in unselected}]
            other=shapes.summary(unselected,extra)
            result=shapes.summary(data,bands)
            result.update({'extra_'+k:x for k,x in other.items()})
            result.update(status='phase dispersion' if w>=.12*p else 'inside' if samples else 'outside')
            summaries.append(dict(ident,mode=name,**result))
            readings+=data
            flanks+=bands
    # The common photometry code calls its detrended columns pc4.
    # Here they use a sky and spacecraft motion basis of rank 0-4.
    def rename(data):
        return [{k.replace('pc4','adjusted'):v for k,v in r.items()} for r in data]
    return clean((rename(summaries),epochs,readings,rename(flanks)))


def run(smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    root=kl.archive('earlier_native',smoke)
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    stars,clocks=panel.inputs(pins,preview)
    phot={q['source_id']:(f,g) for q,f,g in kl.used(pins,preview) if q['source_id'] in clocks}
    assert phot.keys()==clocks.keys()
    jobs=[(s,clocks[s],*phot[s]) for s in clocks]
    data={k:[] for k in ('profiles','epochs','local','sides')}
    with ProcessPoolExecutor(workers) as pool:
        for i,result in enumerate(pool.map(process,jobs[:limit]),1):
            for k,entries in zip(data,result,strict=True):
                data[k]+=entries
            if i<=3 or i%5==0:
                print(i,stars[i-1]['tic_id'],len(data['profiles']),len(data['epochs']),flush=True)
    assert len(data['sides'])==2*len(data['local'])==4*len(data['epochs'])
    assert len(data['profiles'])==2*sum(len(t[1]) for t in jobs[:limit])
    files={}
    for k,table in data.items():
        f=(root if smoke else CAT)/('earlier_'+k+'.csv.gz')
        write(f,table)
        files[f.name]=sha(f)
    stats=dict(stars=len(jobs[:limit]),**{k:len(v) for k,v in data.items()},
               measured=Counter(q['status'] for q in data['local']),
               centroids=Counter(q['centroid_status'] for q in data['epochs']))
    dump(root/'checks.json',dict(files=files,summary=stats,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

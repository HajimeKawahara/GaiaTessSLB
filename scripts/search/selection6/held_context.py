"""Inspect raw profiles and remove large excursions *outside* the pulse.

The positive and negative clocks both come from held_location. Do not
move the centre if there is a nearby eclipse. Compute a direct robust
local contrast with and without the same exterior cut as the wide search
and retain signed flux in quarter-width intervals. Estimate a local
baseline from two separated out-of-event windows. Record the deepest
short interval near the fitted event as context only, without assigning
it the significance of a fixed-phase measurement.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean

from . import CAT,OUT,sha,dump,wide_bias as robust,wd_follow
from .catalog import write
from .census import source
from .epoch_checks import pin

CHANNELS=('projection','separate')


def context(t,y,when,w,p,cad):
    dt=t-when
    inside=abs(dt)<.5*w
    ref=(abs(dt)>2.5*w)&(abs(dt)<min(.35*p,max(.9,4.5*w)))
    core=int(inside.sum())
    n=int(ref.sum())
    result=dict(core=core,reference=n)
    if not core or n<10:
        return result,[]
    # All amplitudes use the same nominal target rate as the pixel fit.
    # Such a fraction need not equal the undiluted stellar variation.
    level=np.median(y[ref])
    result.update(reference_ppm=level,core_ppm=np.median(y[inside])-level)
    offsets=np.arange(-16,17)*.25*w
    ix=np.searchsorted(dt,offsets)
    profile=[]
    for j,(a,b) in enumerate(zip(ix[:-1],ix[1:])):
        if b>a:
            profile.append(dict(index=j-16,phase=(j-15.5)*.25,count=b-a,ppm=np.median(y[a:b])-level))
    # A robust minimum is more informative than the lowest single
    # cadence. Test an identical range around each signed hypothesis.
    radius=min(.3*p,max(2.,5.*w))
    span=max(.25*w,3.*cad)
    grid=np.arange(-radius,radius,span*.5)
    intervals=grid[(abs(grid)>.6*w+span*.5)]
    starts=np.searchsorted(dt,intervals-.5*span)
    ends=np.searchsorted(dt,intervals+.5*span)
    keep=(ends-starts)*cad>=.72*span
    if keep.any():
        bins=np.flatnonzero(keep)
        h=np.array([np.median(y[starts[j]:ends[j]])-level for j in bins])
        a=int(np.argmin(h))
        b=int(np.argmax(h))
        result.update(extent=radius,bin_days=span,bins=len(bins),trough=h[a],trough_days=intervals[bins[a]],
                      crest=h[b],crest_days=intervals[bins[b]])
    return result,profile


def measure(task):
    clocks,epochs,stamps,path=task
    with np.load(path) as f:
        raw={s:f[s] for s in {r['sector'] for r in epochs}}
    visits=[]
    bins=[]
    groups=defaultdict(list)
    for r in epochs:
        q=clocks[r['test_id']]
        s=r['sector']
        x=raw[s]
        dt=float(stamps[s]['cadence_days'])
        c=float(r['center_btjd'])
        w=float(q['duration_days'])
        p=float(q['period_days'])
        for column,mode in enumerate(CHANNELS,1):
            curve=x[:,column]
            entry=robust.visit(q,dict(r,product=mode),(x[:,0],curve,dt))
            meta,grid=context(x[:,0],curve,c,w,p,dt)
            visits.append(dict(entry,**meta))
            groups[r['test_id'],mode].append(entry)
            keys=('source_id','tic_id','sector','cycle','test_id','sign')
            base={k:r[k] for k in keys}
            bins.extend(dict(base,product=mode,**v) for v in grid)
    summary=[]
    for key,q in clocks.items():
        for product in CHANNELS:
            v=groups[key,product]
            assert len(v)==int(q['measured'])
            meta={k:q[k] for k in ('source_id','tic_id','test_id','sign','selection','layer','no_nss_solution',
                                  'control_tic','period_days','center_btjd','duration_days','expected')}
            summary.append(dict(meta,product=product,search_z=q['z'],search_ppm=q['ppm'],search_error=q['error'],
                                held_z=q['held_z'],**robust.combine(v)))
    return clean(summary),clean(visits),clean(bins)


def tasks(pins):
    stars=defaultdict(dict)
    epochs=defaultdict(list)
    for q in source(CAT/'held_location_clocks.csv.gz',pins):
        stars[q['source_id']][q['test_id']]=q
    for v in source(CAT/'held_location_epochs.csv.gz',pins):
        if v['mode']=='original':
            assert v['status']=='measured'
            epochs[v['source_id']].append(v)
    paths={}
    stamps=defaultdict(dict)
    for _,stage,stem in wd_follow.PARTS.values():
        for r in source(CAT/(stem+'.csv.gz'),pins):
            sid=r['source_id']
            if sid not in stars:
                continue
            path=OUT/stage/'series'/(sid+'.npz')
            if paths.setdefault(sid,path)!=path:
                continue
            assert r['sector'] not in stamps[sid]
            stamps[sid][r['sector']]=r
    assert paths.keys()==stars.keys()
    for sid,clocks in stars.items():
        pin(pins,paths[sid])
        assert all(stamps[sid][v['sector']]['status']=='measured' for v in epochs[sid])
        yield clocks,epochs[sid],stamps[sid],paths[sid]


def run(smoke,limit,workers):
    assert not limit or smoke
    root=(OUT/'smoke' if smoke else OUT)/'held_context'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    work=list(tasks(pins))[:limit]
    visits=[]
    tests=[]
    profiles=[]
    with ProcessPoolExecutor(workers) as pool:
        for j,(qs,vs,ps) in enumerate(pool.map(measure,work),1):
            visits.extend(vs)
            tests.extend(qs)
            profiles.extend(ps)
            if j%10==0:
                print(j,len(vs),len(visits),len(profiles),flush=True)
    files={}
    for key,data in [('tests',tests),('visits',visits),('profiles',profiles)]:
        path=(root if smoke else CAT)/('held_context_'+key+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    info=dict(stars=len(work),tests=len(tests),visits=len(visits),profiles=len(profiles),
              status=Counter(r['status'] for r in visits),persistent=Counter(str(r['sign']) for r in tests
              if r.get('persistent') and not r['control_tic'] and r['product']=='projection'))
    dump(root/'checks.json',dict(files=files,inputs=pins,summary=info))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

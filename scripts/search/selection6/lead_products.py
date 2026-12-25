"""Remeasure the TIC 274625582 physical clocks on all archived TESS reductions.

These products share exposures. Give independent estimates by reduction
and on the exact same cadences, never combine them as independent data.
At omitted-season clocks score the saved predictions without fitting a
new timing or pulse. Preserve all gaps.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,load,sha,dump
from . import lead_map as lm,lead_folds as lf,lens_curve as lc,lens_search as ls
from . import lens_kernel as lk,repeat_test
from .catalog import write
from .census import source
from .epoch_checks import pin
from .lead_map import SID,TIC


def term(r):
    return {k:float(r[k]) for k in ('center_btjd','period_days','duration_days','impact','expected')}


def forecasts(preview,pins):
    def read(stage,key):
        folder=OUT/'smoke'/stage if preview else CAT
        return source(folder/(key+'.csv.gz'),pins)
    all_plans={}
    held=defaultdict(dict)
    for r in read('lens_search','lens_fits'):
        if r['source_id']==SID and r['rule']=='repeat':
            label='search' if r['sign']=='1' else 'search_dip'
            all_plans[label]=term(r)
    for r in read('lead_grid','lead_grid_choices'):
        if r['method']!='union':
            continue
        positive=r['sign']=='1'
        name='dense' if positive else 'dense_dip'
        if r['held']=='all':
            all_plans[name]=term(r)
        else:
            for s in map(int,r['held'].split()):
                held[s]['held_'+name]=term(r)
    assert len(all_plans)==4 and all(len(v)==2 for v in held.values())
    return all_plans,held


def calculations(task):
    support,sector,season,product,time,cadence,y,pc,forecasts=task
    raw=np.column_stack((time,y,y,pc))
    curve,model=lc.make(raw,cadence)
    meta=dict(tic_id=TIC,source_id=SID,season=season,sector=sector,support=support,product=product)
    noise=dict(meta,cadence_days=cadence,**model)
    tests=[]
    cache={}
    for name,opt in forecasts.items():
        c=opt['center_btjd']
        p=opt['period_days']
        w=opt['duration_days']
        mu=np.sqrt(1.-opt['impact']**2)
        n=round(((time[0]+time[-1])/2.-c)/p)
        t=c+p*n
        assert np.ptp(time)+w<p
        v=dict(meta,clock=name,sign=-1 if name.endswith('_dip') else 1,cycle=n,btjd=t,**opt)
        if t<time[0]-w or t>time[-1]+w:
            tests.append(dict(v,status='outside'))
            continue
        if w not in cache:
            cache[w]=lc.map_times(curve,sector,w,mu,p)
        grid=cache[w]
        if grid is None:
            tests.append(dict(v,status='no comparison'))
            continue
        values=lc.exact(grid,t)
        v.update(values,bias=grid.bias,scatter=grid.scatter,cells=len(grid.center))
        if v['status']=='measured':
            v.update(gain=lk.evidence(v['sign']*v['z'],opt['expected']/v['error']))
        tests.append(v)
    return noise,clean(tests)


def series(preview,pins,alignment):
    star,clock,_,_,field,reference,_=lm.inputs(preview,pins)
    seasons=lf.clocks(preview,pins,clock)
    assert reference.keys()==seasons.keys()
    plans,held=forecasts(preview,pins)
    variants=defaultdict(list)
    paths=defaultdict(dict)
    for r in source(OUT/'variants'/SID/'products.csv',pins):
        assert r['source_id']==SID
        pin(pins,ROOT/r['path'],r['sha256'])
        s=int(r['sector'])
        paths[s][r['provenance']]=r['path']
        variants[s].extend(repeat_test.reductions(r))
    assert variants.keys()==seasons.keys() and set(held)<=variants.keys()
    for s in sorted(seasons):
        path=OUT/'imaging'/SID/f's{s:04d}.json'
        pin(pins,path)
        meta=load(path)
        assert reference[s]['inputs'][meta['path']]==meta['sha256']
        pin(pins,ROOT/meta['path'],meta['sha256'])
        a=lm.df.detector(star,dict(sector=s,file=meta['path'],raw_sha256=meta['sha256']),pins)
        paths[s]['image']=meta['path']
        clocks=dict(plans,**held.get(s,{}))
        for support,t,cad,height,comp,names,lag in lf.curves(a,reference[s],field,clock,variants[s],paths[s],alignment):
            for j,product in enumerate(names):
                pc=comp if j==0 and comp is not None else np.empty((len(t),0))
                yield support,s,seasons[s][0],product,t,cad,height[:,j],pc,clocks


def run(smoke,preview,workers):
    assert smoke or not preview
    root=(OUT/'smoke' if smoke else OUT)/'lead_products'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    alignment=[]
    work=list(series(preview,pins,alignment))
    print('Tasks',len(work),flush=True)
    noise=[]
    visits=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(r,v) in enumerate(pool.map(calculations,work),1):
            noise.append(r)
            visits+=v
            if i%25==0:
                print(i,len(visits),flush=True)
    groups=defaultdict(list)
    for r in visits:
        if r['sector'] not in {v['sector'] for v in alignment}:
            raise ValueError('unexpected sector')
        groups[r['clock'],r['support'],r['product']].append(r)
    summary=[]
    for (clock,support,product),events in sorted(groups.items()):
        assert len(events)==len({r['sector'] for r in events})
        sign=events[0]['sign']
        use=[r for r in events if r['status']=='measured']
        assert len(use)==len({r['cycle'] for r in use})
        row=dict(tic_id=TIC,source_id=SID,clock=clock,sign=sign,support=support,product=product,
                 all_sectors=len(events),cycles=' '.join(str(r['cycle']) for r in use),
                 observed=' '.join(str(r['sector']) for r in use),gain=sum(r['gain'] for r in use),
                 **ls.heights(events,sign))
        summary.append(row)
    files={}
    for name,data in [('visits',visits),('noise',noise),('summary',summary)]:
        path=(root if smoke else CAT)/('lead_products_'+name+'.csv.gz')
        write(path,clean(data))
        files[path.name]=sha(path)
    stats=dict(sectors=len(alignment),series=len(noise),summaries=len(summary),
               visits=len(visits),status=Counter(r['status'] for r in visits))
    dump(root/'checks.json',dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

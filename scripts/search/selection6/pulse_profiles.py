"""Measure the selected clocks on original TESS sectors, with no timing refit.

Use the measured exposure times and the sampled impact, period, duration
and epoch. Report separate fits using the target alone and a simultaneous
fit with the surrounding field. Retain all predicted cycles falling into
the images, including ones absent from the search. Fit a local Matérn
baseline and two pairs of shoulders as a separate diagnostic. A positive
signed score favors the nominated sign. Amplitudes in ppm retain the
observed sign except in the dedicated local shape and flank tables.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
from types import SimpleNamespace

import numpy as np
from scripts.search.selection3_review import clean

from . import CAT,OUT,sha,dump
from . import pulse_panel,lens_curve as lc,arc_shapes as shape,profile_math as pm
from .catalog import write
from .census import source
from .epoch_checks import pin

SEED=895022
TRIALS=4095


def rows(r,mode,curves,cad,payload,store):
    w,p,c,b=[float(r[k]) for k in ('duration_days','period_days','center_btjd','impact')]
    chosen=set(map(int,r['cycles'].split()))
    mu=math.sqrt(1.-b*b)
    for s,y in payload.items():
        a=math.ceil((y[0,0]-c)/p)
        last=math.floor((y[-1,0]-c)/p)
        if a>last:
            continue
        grid=lc.map_times(curves[s],s,w,mu,p) if s in curves else None
        for n in range(a,last+1):
            center=c+p*n
            q=dict(source_id=r['source_id'],tic_id=r['tic_id'],test_id=r['test_id'],
                   mode=mode,sample='full',sign=r['sign'],center_btjd=center,cycle=n,
                   sector=s,cadence=cad[s],duration_days=w,original=n in chosen)
            if grid is None:
                yield dict(q,status='short or unsupported')
                continue
            measurement=lc.exact(grid,center)
            if measurement['status']=='measured':
                store[s,n]=grid
            yield dict(q,**measurement,shift=grid.bias,scale=grid.scatter)


def select(visits):
    rank={}
    for r in visits:
        # Select by usable coverage, cadence, then sector. Do not select
        # on the amplitude, its uncertainty or the observed sign.
        k=r['cycle']
        priority=(r['status']!='measured',r['cadence'],r['sector'])
        if k not in rank or priority<rank[k][0]:
            rank[k]=priority,r
    for r in visits:
        r['used']=r is rank[r['cycle']][1]
    return [rank[k][1] for k in sorted(rank)]


def summarize(test,selected,grid,moves):
    direction=int(test['sign'])
    data=[r for r in selected if r['status']=='measured']
    out=dict(attempts=len(selected),measured=len(data),new_epochs=sum(not r['original'] for r in data))
    if not data:
        return out,None
    y=np.array([r['ppm'] for r in data])
    err=np.array([r['error'] for r in data])
    w=1./err**2
    average=np.average(y,weights=w)
    error=w.sum()**-.5
    z=direction*y/err
    sector=np.array([v['sector'] for v in data])
    k=np.argsort(-z,kind='stable')
    out.update(ppm=average,error=error,z=direction*average/error,positive=sum(z>0),
               ratio=direction*average/float(test['expected']),chi2=sum(w*(y-average)**2),
               sectors=len(set(sector)),peak_sector=sector[k[0]],peak=z[k[0]])
    for label,idx in [('drop1',k[1:]),('drop2',k[2:]),('away',np.flatnonzero(sector!=sector[k[0]])),
                      ('original',np.flatnonzero([q['original'] for q in data])),
                      ('extra',np.flatnonzero([not q['original'] for q in data]))]:
        if len(idx):
            out[label]=direction*np.sum(w[idx]*y[idx])/np.sqrt(w[idx].sum())
    # Fixed-clock phase controls are descriptive, conditional on discovery.
    total=np.zeros_like(moves[sector[0]])
    weight=np.zeros_like(total)
    for v in data:
        s=v['sector']
        g=grid[s,v['cycle']]
        closest=int(np.argmin(abs(g.center-v['center_btjd'])))
        index=(closest+(moves[s]*len(g.y)).astype(int))%len(g.y)
        den=1./g.error[index]**2
        total+=g.y[index]*den
        weight+=den
    null=direction*total/np.sqrt(weight)
    ge=np.count_nonzero(null>=out['z']-1.e-10)
    out.update(ge=ge,trials=len(null),tail=(ge+1.)/(len(null)+1.))
    return out,null


def measure(task):
    sid,tests,path,cad,trials=task
    rng=np.random.default_rng([SEED,int(sid)])
    shifts={s:rng.random(trials) for s in sorted(cad)}
    with np.load(path) as f:
        assert set(f.files)==set(map(str,cad))
        data={s:f[str(s)] for s in cad}
    summary=[]
    visits=[]
    local=[]
    sides=[]
    rotations={}
    for j,mode in enumerate(shape.MODES,1):
        curves={}
        for s,y in data.items():
            x=y if j==1 else y[:,[0,2,1,*range(3,y.shape[1])]]
            try:
                curves[s]=lc.make(x,cad[s])[0]
            except (ValueError,np.linalg.LinAlgError):
                continue
        history={}
        for r in tests:
            key=r['test_id']
            sign=int(r['sign'])
            grids={}
            allrows=list(rows(r,mode,curves,cad,data,grids))
            picked=select(allrows)
            visits+=allrows
            result,null=summarize(r,picked,grids,shifts)
            if null is not None:
                rotations[key+'.'+mode]=null
            red=[]
            checks=[]
            for v in picked:
                s=v['sector']
                if (s,sign) not in history:
                    y=data[s]
                    a=SimpleNamespace(times=y[:,0],cad=cad[s],flux=sign*y[:,j],components=y[:,3:])
                    history[s,sign]=a,pm.prepare(a)
                q,left_right=shape.per_epoch(v,r,*history[s,sign],mode)
                red.append(q)
                checks+=left_right
            local+=red
            sides+=checks
            detail=shape.summary(red,checks)
            info={k:r[k] for k in ('source_id','tic_id','test_id','sign','period_days','grid','primary',
                                  'selection','methods','control_tic','expected','n_epochs')}
            summary.append(dict(info,mode=mode,**result,**{'local_'+k:v for k,v in detail.items()}))
    return clean((summary,visits,local,sides)),rotations


def tasks(pins,preview,trials,wd=False):
    if wd:
        from . import wd_clocks,wd_follow
        _,tests=wd_clocks.inputs(pins,preview)
        _,rates,paths=wd_follow.rates(preview,pins)
        for sid,group in tests.items():
            if preview and sid not in paths:
                continue
            cad={s:float(v['cadence_days']) for s,v in rates[sid].items() if v['status']=='measured'}
            yield sid,group,paths[sid],cad,trials
        return
    _,tests=pulse_panel.inputs(pins,preview)
    root=(OUT/'smoke' if preview else OUT)/'pulse_images'
    cad=defaultdict(dict)
    for q in source((root if preview else CAT)/'pulse_rates.csv.gz',pins):
        by_sector=cad[q['source_id']]
        if q['status']=='measured':
            by_sector[int(q['sector'])]=float(q['cadence_days'])
    assert cad.keys()<=tests.keys() and (preview or cad.keys()==tests.keys())
    for sid,lookup in cad.items():
        path=root/'series'/(sid+'.npz')
        pin(pins,path)
        yield sid,tests[sid],path,lookup,trials


def run(smoke,preview,limit,workers,trials,wd=False):
    prefix='wd_' if wd else 'pulse_'
    assert smoke or not (preview or limit or trials!=TRIALS)
    root=(OUT/'smoke' if smoke else OUT)/(prefix+'profiles')
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    jobs=list(tasks(pins,preview,trials,wd))[:limit]
    out={k:[] for k in ('profiles','visits','local','sides')}
    archive={}
    with ProcessPoolExecutor(workers) as pool:
        for j,(entries,controls) in enumerate(pool.map(measure,jobs),1):
            for data,rows in zip(out.values(),entries,strict=True):
                data+=rows
            assert not archive.keys()&controls.keys()
            archive.update(controls)
            print(j,entries[0][0]['tic_id'],len(entries[1]),flush=True)
    assert len(out['sides'])==2*len(out['local'])
    assert len(out['profiles'])==2*sum(len(job[1]) for job in jobs)
    path=root/'rotations.npz'
    np.savez_compressed(path,**archive)
    files={path.name:sha(path)}
    for k,data in out.items():
        path=(root if smoke else CAT)/(('wd_clock_' if wd else prefix)+k+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(jobs),**{k:len(data) for k,data in out.items()},trials=trials,
               status=Counter(q['status'] for q in out['visits']),rotations=len(archive))
    dump(root/'checks.json',dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--wd',action='store_true')
    run(**vars(cli.parse_args()))

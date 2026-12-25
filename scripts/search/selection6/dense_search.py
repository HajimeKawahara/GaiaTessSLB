"""Search the denser time model with signed physical and free pulse heights.

Selection of trial times uses a forecast S/N threshold in the unperturbed
data. Repeated models also get a signed, clipped visit score which does
not force the predicted amplitude. The same rotations apply to both
signs and all criteria within each star.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import math

import numpy as np
from scripts.search.selection3_review import clean
from . import OUT,CAT,sha,dump
from . import dense_grid as dg,draw_kernel as dk,draw_search as ds,opportunity_lens as ol
from . import rank_kernel as rk
from .catalog import write
from .census import source
from .epoch_checks import pin

SEED=883792
TRIALS=1023
CAP=7.
METHODS=('all','repeat','free')


def signed(lib,bank,opts,moves):
    result=None
    for j,g in enumerate(opts):
        maps=[]
        for h in g.grids:
            item=copy(h)
            item.scores=np.clip(h.scores,-CAP,CAP)
            maps.append(item)
        keys=g.idx
        trial=np.column_stack([bank.period[keys],bank.center[keys],np.zeros(len(keys))])
        best,entries,count=rk.search(lib,maps,trial,moves)
        assert np.array_equal(entries,g.entries)
        if best is None:
            continue
        if result is None:
            result=np.full((*best.shape[:2],3),-np.inf)
        good=best[:,:,0]>result[:,:,0]
        result[good,:2]=best[good]
        result[good,2]=j
    return result


def evaluate(physical,free,meta,bank,z,curves,series,trials,recheck=True):
    sid=meta['source_id']
    rates,info=ol.rates_for(curves,{k:meta[k] for k in ('source_id','tic_id')},series)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,int(sid)]))
    moves={s:np.r_[0.,rng.random(trials)] for s in sorted(rates)}
    opts=list(dk.prepare(bank,rates))
    out,n=dk.select(physical,opts,bank,moves)
    if recheck:
        assert np.array_equal(n,bank.count)
        # Recompute the visibility on the retained models. Removing the
        # others must leave the per-sector filter grids unchanged.
        sn2=np.zeros(len(n))
        for op in opts:
            for h,g in enumerate(op.grids):
                entries=op.entries[op.entries[:,3]==h]
                model=op.idx[entries[:,0]]
                score=(bank.amp[model]/g.error[entries[:,2]])**2
                sn2+=np.bincount(model,weights=score,minlength=len(n))
        assert np.allclose(sn2,bank.nominal**2,rtol=1.e-9,atol=1.e-9)
    peaks={}
    if out is not None:
        peaks['all']=out[:,:,0]
        if np.any(n>=2):
            peaks['repeat']=out[:,:,1]
            peaks['free']=signed(free,bank,opts,moves)
    return peaks,opts,info


def measure(item):
    job,packed,meta,physical,free,trials=item
    star,_,_,curves=ds.read(job)
    bank,z=dg.unpack(packed)
    assert len(packed)==int(meta['selected']) and star['source_id']==meta['source_id']
    star.update(group=meta['group'])
    peaks,opts,info=evaluate(physical,free,star,bank,z,curves,job[2],trials)
    assert 'all' in peaks and ('free' in peaks)==(int(meta['repeat_selected'])>0)
    data=[]
    epochs=[]
    for rule,result in peaks.items():
        for col,sign in enumerate((1,-1)):
            _,k,j=result[0,col]
            op=opts[int(j)]
            which=op.idx[int(k)]
            ident=star['source_id']+'.'+rule+('.rise' if sign>0 else '.dip')
            q,vis=ds.view(sign,ident,star,op,int(k),bank,z,curves,result[:,col,0])
            scores=[r['grid_gain'] for r in vis]
            if rule=='all':
                check=sum(scores)
            elif rule=='repeat':
                check=min(sum(scores),math.sqrt(2.)*(sum(scores)-max(scores)))
            else:
                arr=np.clip([sign*r['grid_ppm']/r['grid_error'] for r in vis],-CAP,CAP)
                check,_,_=rk.score(arr,0.)
            assert np.isclose(q['score'],check,rtol=1.e-9,atol=1.e-8)
            q.update(rule=rule,slot=which,nominal_grid=bank.nominal[which])
            data.append(q)
            epochs+=vis
    return clean((info,data,epochs)),{k:v[:,:,0].copy() for k,v in peaks.items()}


def inventory(pins,preview):
    grid=(OUT/'smoke' if preview else OUT)/'dense_grid'
    table=grid if preview else CAT
    models={q['source_id']:q for q in source(table/'dense_grid.csv.gz',pins) if int(q['selected'])}
    path=grid/'models.npz'
    pin(pins,path)
    stars=[q for q in dg.sample(pins) if q['source_id'] in models]
    assert len(stars)==len(models)
    return dg.jobs(pins,stars),path,models


def run(preview,smoke,limit,workers,trials):
    assert trials>2 and (smoke or not (preview or limit or trials!=TRIALS))
    folder=(OUT/'smoke' if smoke else OUT)/'dense_search'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,dk.SOURCE)
    pin(pins,rk.SOURCE)
    physical=dk.build(folder)
    free=rk.build(folder)
    jobs,path,models=inventory(pins,preview)
    sources=[q[0]['source_id'] for q in jobs]
    # Use the same order on reruns. The most expensive trial sets go
    # first, so that the slowest targets do not all run at the end.
    def cost(job):
        return -int(models[job[0]['source_id']]['grid_visits'])
    selected=sorted(jobs[:limit],key=cost)
    print('Prepared',len(jobs),'testing',len(selected),'inputs',len(pins),flush=True)
    info=[]
    candidates=[]
    visits=[]
    controls={k:{} for k in METHODS}
    with np.load(path) as data:
        assert list(data.files)==sources
        samples=[(job,data[sid],models[sid],physical,free,trials)
                 for job in selected if (sid:=job[0]['source_id'])]
    with ProcessPoolExecutor(workers) as pool:
        for i,((records,chosen,v),rotation) in enumerate(pool.map(measure,samples),1):
            info.extend(records)
            candidates.extend(chosen)
            visits.extend(v)
            for method,draws in rotation.items():
                controls[method][chosen[0]['source_id']]=draws
            if i<=5 or i%50==0:
                print(i,chosen[0]['tic_id'],len(candidates),len(visits),flush=True)
    assert len(candidates)==2*sum(len(q) for q in controls.values())
    assert len(visits)==sum(q['selected'] for q in candidates)
    files={k.name:sha(k) for k in (physical,free)}
    for key,null in controls.items():
        dest=folder/(key+'.npz')
        np.savez_compressed(dest,source_id=np.array(list(null),np.int64),scores=np.stack(list(null.values())))
        files[dest.name]=sha(dest)
    for key,rows in [('winners',candidates),('noise',info),('visits',visits)]:
        dest=(folder if smoke else CAT)/('dense_'+key+'.csv.gz')
        write(dest,rows)
        files[dest.name]=sha(dest)
    stats=dict(stars=len(selected),sectors=len(info),clocks=len(candidates),trials=trials,
               repeated=len(controls['repeat']),visits=len(visits),status=Counter(v['status'] for v in visits))
    dump(folder/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--workers',type=int,default=6)
    run(**vars(cli.parse_args()))

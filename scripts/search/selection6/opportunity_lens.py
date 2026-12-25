"""Test physically scaled pulses in the absence of a TESS trigger requirement.

Use the direct binned photometry where it was previously usable, otherwise
the available corrected archive series. Fix this choice before comparing
the scores. Fit a full exponential plus white covariance per sector.
The later tests reuse the existing image-search timing and shape operators.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import clock_ranks as cr,opportunity_flux as phot,predicted_flux as pf
from . import lens_kernel as lk,lens_curve as lc,lens_search as ls
from .catalog import write
from .epoch_checks import pin


def rates_for(curves,meta,series):
    rates={}
    status=[]
    selected={s:(name,data) for s,name,data in curves}
    assert len(selected)==len(curves) and selected.keys()<=series.keys()
    for s in sorted(series):
        info=dict(meta,sector=s)
        if s not in selected:
            status.append(dict(info,status='short'))
            continue
        name,(t,a,_,cad,_)=selected[s]
        y=np.diff(a)
        count=len(t)
        if np.any(np.diff(t)==0.):
            t,inv,num=np.unique(t,return_inverse=True,return_counts=True)
            y=np.bincount(inv,weights=y)/num
        info.update(product=name,cadence_days=cad,duplicates=count-len(t))
        if len(t)<42:
            status.append(dict(info,status='short'))
            continue
        try:
            rate,scale=lc.make(np.column_stack([t,y]),cad)
        except (ValueError,np.linalg.LinAlgError) as exc:
            status.append(dict(info,status=str(exc)))
        else:
            status.append(dict(info,status='measured',**scale))
            rates[s]=rate
    return rates,status


def prepare(task):
    star,group,series,chosen,extra,asteroid=task
    info={k:star[k] for k in ('source_id','tic_id','control_tic','no_nss_solution','new_source',
                               'sample','flag_bits','g_mag')}
    gaia=[q for q in group if q['velocity_mask']=='valid' and q['geometry']=='central'
          and q['node']!='opposite' and q['eligible']=='True' and float(q['delta'])<=cr.BUDGET]
    label,curves=list(pf.instruments(star,series,chosen,extra,asteroid))[-1]
    info.update(series=label)
    rates,status=rates_for(curves,info,series)
    return info,gaia,rates,status


def measure(job):
    task,library,trials=job
    meta,gaia,rates,status=prepare(task)
    sid=meta['source_id']
    rng=np.random.default_rng(np.random.SeedSequence([ls.SEED,int(sid)]))
    rolls={s:np.r_[0.,rng.random(trials)] for s in sorted(rates)}
    branches=list(ls.options(gaia,rates))
    selected=lk.winner(library,branches,rolls)
    summary=dict(meta,sectors=len(status),curves=len(rates),predictions=len(gaia),
                 branches=len(branches),tested=selected is not None)
    visits=[]
    tests=[]
    if selected is None:
        return clean((summary,status,tests,visits)),None
    for col,(sign,key) in enumerate([(1,'rise'),(-1,'dip')]):
        for k,rule in enumerate(lk.CRITERIA):
            j=int(selected[0,col,k,2])
            name=sid+'.opportunity.'+key+'.'+rule
            row,epochs=ls.summarize(selected,branches,meta,j,sign,rule,name)
            tests.append(row)
            visits.extend(epochs)
            for item in ('score','ge','tail','z','drop1','ppm','error','measured','expected','model'):
                summary[key+'_'+rule+'_'+item]=row.get(item)
    return clean((summary,status,tests,visits)),selected[...,0]


def run(smoke,preview,limit,workers,trials):
    assert trials>=3 and (smoke or (not (preview or limit) and trials==ls.TRIALS))
    root=(OUT/'smoke' if smoke else OUT)/'opportunity_lens'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,lk.SOURCE)
    lib=lk.build(root)
    tasks=phot.inputs(pins,preview)[:limit]
    print('Stars',len(tasks),'trials',trials,flush=True)
    stars=[]
    tests=[]
    noise=[]
    visits=[]
    controls={}
    with ProcessPoolExecutor(workers) as pool:
        for i,((s,c,r,e),values) in enumerate(pool.map(measure,[(j,lib,trials) for j in tasks]),1):
            stars.append(s)
            tests.extend(r)
            noise.extend(c)
            visits.extend(e)
            if values is not None:
                controls[s['source_id']]=values
            if i<=4 or i%10==0:
                print('Measured',i,s['tic_id'],s['branches'],len(e),s.get('rise_repeat_ge'),flush=True)
    assert len(tests)==4*len(controls) and len(noise)==sum(q['sectors'] for q in stars)
    assert len(visits)==sum(q['visits'] for q in tests)
    path=root/'controls.npz'
    np.savez_compressed(path,source_id=np.array(list(controls),dtype=np.int64),
                        maxima=np.stack(list(controls.values())))
    files={path.name:sha(path),lib.name:sha(lib)}
    for name,data in [('sources',stars),('fits',tests),('visits',visits),('noise',noise)]:
        path=(root if smoke else CAT)/('opportunity_lens_'+name+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(stars),sectors=len(noise),tested=len(controls),clocks=len(tests),trials=trials,
               epochs=len(visits),noise=Counter(v['status'] for v in noise),
               status=Counter(v['status'] for v in visits))
    dump(root/'checks.json',dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int,default=ls.TRIALS)
    run(**vars(cli.parse_args()))

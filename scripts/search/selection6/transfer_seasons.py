"""Predict each season of TESS data from the others at Gaia-compatible periods."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import predicted_flux as pf,rank_kernel as rk,clock_ranks as scan
from . import transfer_math as tm
from .catalog import write
from .epoch_checks import pin
from .census import source


def groups(pins,preview,tic,lib,trials):
    base=OUT/'smoke/clock_ranks' if preview else CAT
    chosen={}
    for q in source(base/'rank_peaks.csv.gz',pins):
        if q['chosen']=='True':
            chosen.setdefault(q['source_id'],{})[int(q['sign'])]=q
    for job in pf.inputs(pins,preview,tic):
        sid=job[0]['source_id']
        if sid in chosen:
            yield job,chosen[sid],lib,trials


def options(group,streams):
    samples=[d[0] for _,curves in streams for _,_,d in curves]
    first=min(t[0] for t in samples)
    last=max(t[-1] for t in samples)
    for q in group:
        if not (q['velocity_mask']=='valid' and q['geometry']=='central' and q['node']!='opposite' and
                q['eligible']=='True' and float(q['delta'])<=scan.BUDGET):
            continue
        grid,_=rk.ellipse(q,first,last)
        for kind,curves in streams:
            for factor in rk.SCALES:
                w=float(q['central_width_days'])*factor
                if w>=.12*float(q['period_days']):
                    continue
                maps=[g for s,name,data in curves if (g:=rk.mapper(s,name,data,w)) is not None]
                if maps:
                    yield q,kind,factor,grid,curves,sorted(maps,key=lambda g:g.sector)


def measure(job):
    task,chosen,lib,trials=job
    star,group,series,select,extra,asteroid=task
    sid=star['source_id']
    streams=list(pf.instruments(star,series,select,extra,asteroid))
    parts=tm.seasons(streams)
    rng=np.random.default_rng(np.random.SeedSequence([rk.SEED,int(sid)]))
    rolls={s:np.r_[0.,rng.random(trials)] for s in sorted(series)}
    opts=list(options(group,streams))
    assert opts
    info={k:star[k] for k in ('source_id','tic_id','control_tic','no_nss_solution','new_source','sample')}
    totals=np.zeros((2,trials+1))
    counts=np.zeros_like(totals,dtype=int)
    maxima=np.full_like(totals,-np.inf)
    trained=np.zeros_like(counts)
    splits=[]
    visits=[]
    ranks=[]
    join=lambda x:' '.join(map(str,sorted(x)))
    all_sectors=set.union(*parts)
    for i,held in enumerate(parts):
        pick=tm.selects(opts,held,lib,rolls,trials)
        for col,sign in enumerate([1,-1]):
            k=sid+'.'+str(sign)+'.'+str(i)
            fixed=chosen[sign]
            base=dict(info,test_id=k,sign=sign,fold=i,held=join(held),training=join(all_sectors-held),
                      original=fixed['test_id'])
            if pick is None:
                splits.append(dict(base,status='insufficient training'))
                continue
            score,j,best=[x[0,col] for x in pick]
            option=opts[j]
            q,kind,factor,grid,curves,maps=option
            p,c,d2=grid[best]
            width=float(q['central_width_days'])*factor
            data,phot=tm.measurements(option,held,best,fixed)
            visits.extend(dict(v,test_id=k) for v in data)
            (z,n,m),epochs=tm.held_values(opts,held,pick,rolls,col)
            ranks.extend(dict(v,test_id=k) for v in epochs)
            totals[col]+=z
            counts[col]+=n
            maxima[col]=np.maximum(maxima[col],m)
            trained[col]+=n>0
            result=dict(base,status='covered' if n[0] else 'rank gaps',prediction=q['prediction'],
                        period_days=p,center_btjd=c,duration_days=width,mahalanobis2=d2,
                        node=q['node'],series=kind,scale=factor,index=best,training_score=score,
                        held_visits=int(n[0]),held_sum=z[0],held_top=m[0] if n[0] else None,
                        same_node=q['node']==fixed['node'],same_series=kind==fixed['series'],
                        matching=sum(bool(v['used'] and v['matching']) for v in data))
            result.update({'fit_'+key:a for key,a in phot.items()})
            splits.append(result)
    rows=[]
    controls=[]
    for j,sign in enumerate([1,-1]):
        metrics,test=tm.metric(totals[j],counts[j],maxima[j],trained[j])
        controls.append(test)
        ones=[a for a in splits if a['sign']==sign]
        eligible=[q for q in ones if q['status']!='insufficient training']
        keys={a['test_id'] for a in ones}
        match=[v for v in visits if v['test_id'] in keys and v['used']]
        positive=sum(v['ppm']*sign>0 for v in match)
        a=dict(info,sign=sign,original=chosen[sign]['test_id'],seasons=len(parts),trials=trials,
               trained=len(eligible),fit_measured=len(match),aligned=sum(v['matching'] for v in match),
               signed_flux=positive,**metrics)
        if match:
            weights=np.array([r['error']**-2 for r in match])
            x=np.array([r['ppm'] for r in match])
            mean=np.average(x,weights=weights)
            a.update(fit_ppm=mean,fit_error=weights.sum()**-.5,fit_z=sign*mean*np.sqrt(weights.sum()))
            if len(match)>1:
                idx=np.argmax(sign*x*np.sqrt(weights))
                keep=np.arange(len(match))!=idx
                a['fit_drop']=sum((sign*x*weights)[keep])/np.sqrt(weights[keep].sum())
        rows.append(a)
    return clean((rows,splits,visits,ranks)),np.stack(controls)


def run(smoke,preview,workers,tic,trials,limit):
    assert trials>2 and (smoke or not (preview or tic or limit or trials!=scan.TRIALS))
    dest=(OUT/'smoke' if smoke else OUT)/'transfer_seasons'
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    lib=OUT/('smoke/clock_ranks' if preview else 'clock_ranks')/'rank_peaks.so'
    pin(pins,lib)
    jobs=list(groups(pins,preview,tic,lib,trials))
    print('Stars',len(jobs),'pins',len(pins),'rotations',trials,flush=True)
    groups_out=[[],[],[],[]]
    ids=[]
    controls=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(output,a) in enumerate(pool.map(measure,jobs[:limit]),1):
            for store,data in zip(groups_out,output,strict=True):
                store.extend(data)
            ids.append(output[0][0]['source_id'])
            controls.append(a)
            if i<=4 or i%25==0:
                print('Measured',i,*map(len,groups_out),flush=True)
    assert len(ids)==len(set(ids))
    rows,splits,visits,ranks=groups_out
    assert len(rows)==len(ids)*2 and len(splits)==sum(r['seasons'] for r in rows)
    assert len(visits)==sum(q.get('fit_attempted',0) for q in splits)
    assert len(ranks)==sum(r['held_visits'] for r in rows)
    sim=dest/'controls.npz'
    np.savez_compressed(sim,source_id=np.array(ids,dtype=np.int64),metrics=np.stack(controls))
    files={sim.name:sha(sim)}
    for name,data in zip(('tests','splits','flux','ranks'),groups_out,strict=True):
        path=(dest if smoke else CAT)/('transfer_'+name+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(ids),tests=len(rows),splits=len(splits),ranks=len(ranks),flux=len(visits),
               eligible=sum(r['eligible'] for r in rows),status=Counter(v['status'] for v in splits),
               rotations=trials,low=Counter(str(v['sign']) for v in rows if v.get('score_tail',1.)<=.01))
    dump(dest/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int,default=scan.TRIALS)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--tic',nargs='+')
    run(**vars(cli.parse_args()))

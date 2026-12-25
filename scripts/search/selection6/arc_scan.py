"""Search for repeats in the Gaia timing region using native detector pulses.

This stage reuses the sources selected by the earlier scans. It does
not use their preferred clocks as a prior. Fit a temporal template,
background and four field components jointly at each sample position.
Repeat the timing selection in sector rotations and in the complement
of each season. A second pulse need not be visible under the null.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import numpy as np

from scripts.search.selection3_review import clean
from . import OUT,CAT,sha,dump
from . import rank_kernel as rk,transfer_math as tm,arc_math as am,clock_ranks
from .catalog import write
from .census import source
from .epoch_checks import pin

TRIALS=4095
SEED=626103


def groups(preview,pins,trials,tics):
    def data(stage,f):
        return source((OUT/'smoke'/stage if preview else CAT)/f,pins)
    lib=OUT/('smoke/clock_ranks' if preview else 'clock_ranks')/'rank_peaks.so'
    pin(pins,lib)
    sector=defaultdict(dict)
    for v in data('arc_rates','arc_rates.csv.gz'):
        if not tics or v['tic_id'] in tics:
            sector[v['source_id']][int(v['sector'])]=v
    seeds=defaultdict(dict)
    for q in data('rank_frames','rank_clocks.csv'):
        if q['source_id'] in sector:
            seeds[q['source_id']][int(q['sign'])]=q
    gaia=defaultdict(list)
    for r in data('predict_epochs','gaia_predictions.csv.gz'):
        if (r['source_id'] in sector and r['node']!='opposite' and r['eligible']=='True' and
            r['geometry']=='central' and r['velocity_mask']=='valid' and float(r['delta'])<=16.):
            gaia[r['source_id']].append(r)
    assert sector.keys()==seeds.keys()==gaia.keys()
    for sid,stamps in sector.items():
        curves=OUT/('smoke/arc_rates' if preview else 'arc_rates')/'series'/(sid+'.npz')
        pin(pins,curves)
        yield seeds[sid],gaia[sid],stamps,curves,lib,trials


def options(gaia,series):
    if not series:
        return
    first=min(v[0][0,0] for v in series.values())
    last=max(v[0][-1,0] for v in series.values())
    for q in gaia:
        tests,meta=rk.ellipse(q,first,last)
        for factor in rk.SCALES:
            w=float(q['central_width_days'])*factor
            maps=[]
            for s,(data,cad) in sorted(series.items()):
                g=am.grid(s,data,cad,w,float(q['period_days']))
                if g is not None:
                    maps.append(g)
            if maps:
                yield q,'image',factor,tests,meta,maps


def retain(option,index,base,examine):
    q,_,factor,grid,stat,maps=option
    p,c,cost=grid[index]
    w=float(q['central_width_days'])*factor
    frames=[g for g in maps if g.sector in examine]
    events=[dict(v,test_id=base['test_id'],sample=base['sample']) for v in
            am.selected(frames,grid,index,int(base['sign']))]
    assert len({v['cycle'] for v in events})==len(events)
    head=dict(base,prediction=q['prediction'],node=q['node'],mahalanobis2=cost,period_days=p,
              center_btjd=c,duration_days=w,width_factor=factor,index=index,visits=len(events),
              expected_wd=q['uniform_wd_ppm'],expected_point=q['uniform_point_ppm'],
              **stat,**am.combine(events,int(base['sign'])))
    return head,events


def run_star(task):
    original,gaia,stamps,curves,lib,trials=task
    sid=original[1]['source_id']
    series={}
    with np.load(curves) as bundle:
        for s,v in sorted(stamps.items()):
            if v['status']=='measured':
                y=bundle[str(s)]
                assert y.shape==(int(v['n']),7)
                series[s]=(y,float(v['cadence_days']))
        assert set(series)==set(map(int,bundle.files))
    parts=tm.seasons([('image',[(s,'image',(data[:,0],)) for s,(data,_) in series.items()])])
    rng=np.random.default_rng(np.random.SeedSequence([SEED,int(sid)]))
    rolls={s:np.r_[0.,rng.random(trials)] for s in sorted(series)}
    opts=list(options(gaia,series))
    best=tm.selects(opts,set(),lib,rolls,trials)
    meta={k:original[1][k] for k in ('source_id','tic_id','control_tic','new_source','no_nss_solution')}
    star=dict(meta,files=len(stamps),sectors=len(series),seasons=len(parts),options=len(opts),eligible=best is not None)
    refs=[]
    results=[]
    epochs=[]
    if best is None:
        return clean((star,results,refs,epochs)),None
    selections=[tm.selects(opts,held,lib,rolls,trials) for held in parts]
    draws=[]
    for col,sign in enumerate((1,-1)):
        seed=original[sign]
        score,k,i=[x[0,col] for x in best]
        label=sid+('.up' if sign==1 else '.down')
        base=dict(meta,sign=sign,original=seed['test_id'])
        chosen=dict(base,sample='full',test_id=label)
        row,points=retain(opts[k],i,chosen,set(series))
        ref=best[0][:,col]
        observed=np.array([v['rank_z'] for v in points])
        value,z,leave=rk.score(observed,row['mahalanobis2'])
        assert abs(score-value)<1.e-8
        row.update(score=score,z=z,leave=leave,trials=trials,**clock_ranks.tail(ref))
        row.update(kind='arc',cycles=' '.join(map(str,sorted(v['cycle'] for v in points))),n_epochs=len(points))
        epochs.extend(points)
        refp,refc=map(float,(seed['period_days'],seed['center_btjd']))
        offsets=[abs(np.remainder(v['center_btjd']-refc+refp/2,refp)-refp/2) for v in points]
        row.update(median_shift=np.median(offsets),old_cover=sum(t<.5*float(seed['duration_days']) for t in offsets))
        total=np.zeros(trials+1)
        count=np.zeros(trials+1,int)
        top=np.full(trials+1,-np.inf)
        nseas=np.zeros(trials+1,int)
        held_points=[]
        for j,(part,pick) in enumerate(zip(parts,selections,strict=True)):
            header=dict(base,test_id=label+'.'+str(j),sample='held',group=j,
                        held=' '.join(map(str,sorted(part))),training=' '.join(map(str,sorted(set(series)-part))))
            if pick is None:
                refs.append(dict(header,status='insufficient training'))
                continue
            maxima,keys,peaks=[x[:,col] for x in pick]
            split,vis=retain(opts[keys[0]],peaks[0],header,part)
            u,n,m=am.held(opts,keys,peaks,part,rolls,col)
            assert n[0]==len(vis) and abs(sum(v['rank_z'] for v in vis)-u[0])<1.e-8
            total+=u
            count+=n
            nseas+=n>0
            top=np.maximum(top,m)
            refs.append(dict(split,status='measured' if vis else 'gap',training_score=maxima[0],held_sum=u[0]))
            epochs+=vis
            held_points+=vis
        held_stats,held_draw=tm.metric(total,count,top,nseas)
        row.update(held_stats)
        row.update({'held_'+key:val for key,val in am.combine(held_points,sign).items()})
        results.append(row)
        draws.append(np.column_stack((ref,held_draw)))
    return clean((star,results,refs,epochs)),np.stack(draws)


def run(preview,smoke,workers,tic,trials,limit):
    assert trials>2 and (smoke or not (preview or tic or limit or trials!=TRIALS))
    root=(OUT/'smoke' if smoke else OUT)/'arc_scan'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    jobs=list(groups(preview,pins,trials,tic))
    print('Tasks',len(jobs),'trials',trials,flush=True)
    stars=[]
    tests=[]
    splits=[]
    epochs=[]
    ids=[]
    controls=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,((r,p,h,v),draws) in enumerate(pool.map(run_star,jobs[:limit]),1):
            stars.append(r)
            tests+=p
            splits+=h
            epochs+=v
            if draws is not None:
                ids.append(r['source_id'])
                controls.append(draws)
            print(i,r['tic_id'],r['options'],len(v),len(epochs),flush=True)
    assert len(tests)==2*len(ids)==2*sum(r['eligible'] for r in stars)
    assert len(splits)==2*sum(r['seasons'] for r in stars if r['eligible'])
    assert len(epochs)==sum(r.get('visits',0) for r in chain(tests,splits))
    path=root/'controls.npz'
    np.savez_compressed(path,source_id=np.array(ids,dtype=np.int64),values=np.stack(controls))
    files={path.name:sha(path)}
    for tag,data in [('stars',stars),('clocks',tests),('splits',splits),('visits',epochs)]:
        path=(root if smoke else CAT)/('arc_'+tag+('.csv.gz' if tag in ('splits','visits') else '.csv'))
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(stars),tested=len(ids),clocks=len(tests),splits=len(splits),visits=len(epochs),
               shifts=trials,status=Counter(q['status'] for q in epochs),held=Counter(q['status'] for q in splits))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--tic',nargs='+')
    run(**vars(cli.parse_args()))

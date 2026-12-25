"""Period-guided repeated peaks without a constraint on orbital phase.

Apply the same search separately to TESS and Kepler/K2. Start from any
pair of high peaks in the same filter. Retain the same number of seed
peaks for each section at all shifts. Impose the OpenOrbit period range
before rescoring every visit, including unremarkable and opposite-signed
ones. Keep the two anchor epochs distinct in the fit. This test
uses TESS and Kepler photometry independently of any Gaia phase choice.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import math

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from . import kepler_light as kl,kepler_orbits as ko,pair_kernel as pk
from . import lens_curve as lc,lens_search as ls,predicted_flux as pf
from . import opportunity_lens as ol,epoch_contrast as ec
from .catalog import write
from .census import source
from .epoch_checks import pin


SEED=518251
TRIALS=1023
ALSO=('274625582','232617745','425703690')
CHECK=('382302753','167891715','416192952','35203957','14394716','272489338')
COMMON=('source_id','tic_id','total_sectors','new_source','no_nss_solution','flag_bits','primary_scale')


def prepare(pins,program,preview,limit=None):
    if program=='kepler':
        targets=list(kl.used(pins,preview))
        wanted={q['source_id'] for q,_,_ in targets}
        inventory={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in wanted}
        assert inventory.keys()==wanted
        for q,file,group in targets[:limit]:
            r=inventory[q['source_id']]
            info={k:r[k] for k in COMMON}
            info.update(reference=q['reference']=='True',mission=q['mission'],number=q['number'],
                        group='reference' if q['reference']=='True' else 'archive')
            yield info,r,(file,group)
    else:
        selected=[r for r in source(CAT/'census.csv.gz',pins) if int(r['total_sectors']) and
                  (r['control_tic'] or r['no_nss_solution']=='True' or r['tic_id'] in ALSO)]
        assert len(selected)==9802
        early=[r for r in selected if r['control_tic'] or r['tic_id'] in ALSO+CHECK]
        other=[r for r in selected if r not in early]
        if limit:
            if limit<len(early):
                early=early[:limit]
            other=[other[i] for i in np.linspace(0,len(other)-1,limit-len(early),dtype=int)]
        stars=early+other
        empty=OUT/'smoke/predict_epochs/gaia_predictions.csv.gz'
        def reader(f,store):
            return iter(stars) if f==empty else source(f,store)
        with patch.object(pf,'source',reader):
            jobs=list(pf.inputs(pins,True,None))
        assert len(jobs)==len(stars)
        for r,_,series,chosen,extras,asteroid in jobs:
            reference=bool(r['control_tic'])
            group='reference' if reference else 'without_nss' if r['no_nss_solution']=='True' else 'additional'
            info={k:r[k] for k in COMMON}
            info.update(reference=reference,mission='TESS',number=r['tic_id'],group=group)
            yield info,r,(series,chosen,extras,asteroid)


def instruments(input_data):
    info,r,job=input_data
    if info['mission']=='TESS':
        series=job[0]
        # The orbital-draw comparison already uses the hybrid series.
        # Here use the original reductions with recorded sign corrections.
        curves=next(pf.instruments(r,*job))[1]
    else:
        file,series=job
        curves=ko.curves_for(kl.read(file,series),'pdc')
    return curves,series


def describe(info,grids,sign,value,seeds,product,period,sigma):
    score,c,p,u,v,n,count,_=value
    g,i=seeds[int(u)]
    h,j=seeds[int(v)]
    first,second=sorted((grids[g].center[i],grids[h].center[j]))
    assert abs(second-first-n*p)<=.5*grids[0].width+1.e-8
    assert abs(c-first)<=.25*grids[0].width+1.e-8
    spacing=(p-period)/sigma
    assert abs(spacing)<=3.+1.e-6
    coverage=pk.visits(grids,c,p)
    assert len(coverage)==count and 0 in coverage and int(n) in coverage
    z=[sign*a.scores[k,0] for a,k in coverage.values()]
    assert abs(pk.score(z,spacing)-score)<1.e-6
    w=grids[0].width
    ident=info['test_id']
    events=[]
    local=[]
    for cycle,(a,k) in sorted(coverage.items()):
        center=c+p*cycle
        name,curve=product[a.sector]
        seed=cycle in (0,int(n))
        if seed:
            assert sign*a.scores[k,0]>=2.
        event=dict(test_id=ident,source_id=info['source_id'],tic_id=info['tic_id'],
                   cycle=cycle,sector=a.sector,product=name,anchor=seed,sign=sign,
                   center_btjd=center,grid_btjd=a.center[k],grid_ppm=a.y[k],grid_error=a.error[k],
                   step=a.step,bias=a.bias,scatter=a.scatter,grid_coverage=a.coverage[k])
        event.update(lc.exact(a,center))
        bands=ec.observe(curve,center,p,w)
        event.update({'local_'+key:s for key,s in bands.items()})
        local.append(dict(bands,sector=a.sector,cycle=cycle,product=name,sigma_btjd=0.,nominal_days=w))
        events.append(event)
    row=dict(info,score=score,center_btjd=c,period_days=p,duration_days=w,period_sigma=spacing,
             earlier=first,later=second,separation=int(n),selected=int(count))
    row.update(ls.heights(events,sign))
    row.update({'local_'+k:v for k,v in ec.summarize(local).items()})
    return row,events


def inspect(task):
    job,lib,trials=task
    meta,r,_=job
    p,sig=float(r['period_days']),float(r['period_error_days'])
    basic=dict(meta,nominal_days=p,sigma_days=sig)
    curves,series=instruments(job)
    product={s:(name,curve) for s,name,curve in curves}
    rates,status=ol.rates_for(curves,{k:r[k] for k in ('source_id','tic_id')},series)
    rng=np.random.default_rng([SEED,int(meta['source_id']),int(meta['mission']=='TESS')])
    shifts={s:np.r_[0.,rng.random(trials)] for s in sorted(rates)}
    high=np.full((trials+1,2),pk.FLOOR)
    rows=[]
    events=[]
    log=[]
    for width_id,w in enumerate(pk.WIDTHS):
        upper=min(1.5*p,p+3.*sig)
        maps=[lc.map_times(t,s,w,pk.MU,upper) for s,t in sorted(rates.items()) if 1.5*t.cad<=w<.12*upper]
        maps=[a for a in maps if a is not None]
        if not maps:
            continue
        for g in maps:
            # arange adds the nominal step to the absolute start before
            # differencing. Recover the step it used for these dates.
            g.step=float((g.start+g.step)-g.start)
        for col,sign in enumerate((1,-1)):
            seeds,eligible=pk.peaks(maps,sign)
            ident=r['source_id']+'.'+('t' if meta['mission']=='TESS' else 'k')+str(width_id)+('.up' if sign==1 else '.down')
            q=dict(source_id=meta['source_id'],tic_id=meta['tic_id'],test_id=ident,sign=sign,
                   width=w,sections=len(maps),centers=sum(len(g.center) for g in maps),
                   seeds=len(seeds),available=eligible,pairs=0,shifted=0,retained=False)
            log.append(q)
            if len(seeds)<2:
                continue
            result=pk.search(lib,maps,(p,sig),sign,shifts,seeds)
            np.maximum(high[:,col],result[:,0],out=high[:,col])
            q.update(pairs=int(result[0,7]),shifted=int(sum(result[1:,7]>0.)))
            if not result[0,7]:
                continue
            q.update(retained=True,score=result[0,0])
            info=dict(basic,sign=sign,test_id=ident,trials=trials)
            record,ev=describe(info,maps,sign,result[0],seeds,product,p,sig)
            rows.append(record)
            events.extend(ev)
    star=dict(basic,sections=len(status),used=len(rates),widths=len(log)//2,tests=len(rows),
              pairs=sum(q['pairs'] for q in log),trials=trials)
    for col,(sign,tag) in enumerate(((1,'rise'),(-1,'dip'))):
        group=[r for r in rows if r['sign']==sign]
        rotated=high[1:,col]
        supported=int(np.sum(rotated>pk.FLOOR))
        star[tag+'_support']=supported
        if not group:
            assert high[0,col]==pk.FLOOR
            continue
        best=max(group,key=lambda q:q['score'])
        assert best['score']==high[0,col]
        for q in group:
            ge=int(np.sum(rotated>=q['score']-1.e-9))
            q.update(winner=q is best,ge=ge,tail=(1.+ge)/(1.+trials),support=supported,
                     supported_tail=(1.+ge)/(1.+supported))
        for k in ('test_id','score','tail','measured','z','drop1','ppm','error'):
            star[tag+'_'+k]=best.get(k)
    return clean((star,status,log,rows,events)),high


def aggregate(stars,rows,scores):
    lookup={q['source_id']:j for j,q in enumerate(stars)}
    counts=[]
    for group in ('all','no_nss_solution','new_source','reference'):
        mask=np.array([r['reference'] if group=='reference' else (not r['reference'] and (
            group=='all' or r[group]=='True')) for r in stars],bool)
        if not mask.any():
            continue
        peaks=scores[mask].max(axis=0)
        for j,sign in enumerate((1,-1)):
            tests=[q for q in rows if q['sign']==sign and mask[lookup[q['source_id']]]]
            eligible=[q for q in tests if q['winner']]
            item=dict(group=group,sign=sign,stars=int(mask.sum()),eligible=len(eligible),
                      trials=len(peaks)-1,tests=len(tests),support=int(np.sum(peaks[1:,j]>pk.FLOOR)))
            if tests:
                for q in tests:
                    ge=int(sum(peaks[1:,j]>=q['score']-1.e-9))
                    both=int(sum(peaks[1:].max(axis=1)>=q['score']-1.e-9))
                    q.update({group+'_ge':ge,group+'_tail':(1.+ge)/len(peaks),
                              group+'_either':(1.+both)/len(peaks)})
                top=max(eligible,key=lambda q:q['score'])
                assert top['score']==peaks[0,j]
                item.update({k:top[k] for k in ('test_id','source_id','tic_id','score')})
                item.update(ge=top[group+'_ge'],tail=top[group+'_tail'])
            counts.append(item)
    return counts


def run(program,smoke,preview,limit,measure,workers,trials):
    assert program in ('tess','kepler')
    assert trials>=3 and (smoke or not (preview or limit or measure or trials!=TRIALS))
    stage='pair_'+program
    root=kl.archive(stage,smoke)
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    pin(pins,pk.SOURCE)
    lib=pk.build(root)
    queue=list(prepare(pins,program,preview,limit))
    print('Jobs',len(queue),'inputs',len(pins),flush=True)
    jobs=[(job,lib,trials) for job in queue[:measure]]
    stats=[]
    noise=[]
    details=[]
    rows=[]
    events=[]
    scores=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(data,high) in enumerate(pool.map(inspect,jobs),1):
            star,info,log,tests,visits=data
            stats.append(star)
            noise.extend(info)
            details.extend(log)
            rows.extend(tests)
            events.extend(visits)
            scores.append(high)
            if i<=4 or i%100==0:
                print(i,star['tic_id'],len(rows),len(events),flush=True)
    scores=np.stack(scores)
    counts=aggregate(stats,rows,scores)
    dest=root/'scores.npz'
    np.savez_compressed(dest,source_id=np.array([r['source_id'] for r in stats],dtype='i8'),scores=scores)
    files={f.name:sha(f) for f in (lib,dest)}
    for stem,table in [('stars',stats),('noise',noise),('filters',details),('tests',rows),
                       ('visits',events),('extremes',counts)]:
        f=(root if smoke else CAT)/(stage+'_'+stem+'.csv.gz')
        write(f,clean(table))
        files[f.name]=sha(f)
    summary=dict(stars=len(stats),sections=len(noise),used=sum(q['used'] for q in stats),
                 filters=len(details),pairs=sum(q['pairs'] for q in stats),trials=trials,
                 rise=sum(bool(q.get('rise_test_id')) for q in stats),dip=sum(bool(q.get('dip_test_id')) for q in stats),
                 tests=len(rows),visits=len(events),groups=Counter(q['group'] for q in stats))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=summary))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('program',choices=('kepler','tess'))
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--measure',type=int)
    cli.add_argument('--workers',type=int,default=5)
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))

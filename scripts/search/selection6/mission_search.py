"""A TESS search on the two-mission overlap, and a separate joint search.

Separate uses of the measurements are deliberate. Reproduce the ordinary
TESS-only pair search on the archive overlap. For the joint experiment,
require one peak in each mission and evaluate every allowed integer
separation. These measurements are correlated across the three studies.
Negative section IDs in the joint experiment are archive IDs minus 1000.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from scripts.search.selection3_review import clean
from . import OUT,CAT,sha,dump
from . import pair_search as ps,pair_kernel as pk,mission_kernel as mk
from . import predicted_flux as pf,kepler_light as kl,kepler_orbits as ko
from . import lens_curve as lc,lens_search as ls,opportunity_lens as ol
from .census import source
from .catalog import write
from .epoch_checks import pin

SEED=512024
TRIALS=1023


def common(pins,preview,limit=None):
    original={q['source_id']:(q,file,group) for q,file,group in kl.used(pins,preview)
              if group and int(q['total_sectors'])>0}
    stars={q['source_id']:q for q in source(CAT/'census.csv.gz',pins) if q['source_id'] in original}
    assert stars.keys()==original.keys()
    order=list(original)[:limit]
    empty=OUT/'smoke/predict_epochs/gaia_predictions.csv.gz'
    def reader(f,store):
        return (stars[i] for i in order) if f==empty else source(f,store)
    with patch.object(pf,'source',reader):
        loaded=list(pf.inputs(pins,True,None))
    assert [v[0]['source_id'] for v in loaded]==order
    for r,_,series,chosen,extra,asteroid in loaded:
        q,file,group=original[r['source_id']]
        assert q['tic_id']==r['tic_id'] and len(series)==int(q['total_sectors'])
        assert min(series)>=1 and min(group)>=0 and max(group)<1000
        info={k:r[k] for k in ps.COMMON}
        reference=q['reference']=='True'
        info.update(reference=reference,group='reference' if reference else 'overlap',number=q['number'],
                    early=q['mission'],archive_sections=len(group))
        yield info,r,(series,chosen,extra,asteroid),(file,group)


def tess(job):
    meta,r,series,early=job
    return dict(meta,mission='TESS'),r,series


def curves(job,side,band='pdc'):
    info,r,series,(file,group)=job
    if side=='tess':
        return ps.instruments(tess(job))
    assert side=='earlier'
    return ko.curves_for(kl.read(file,group),band),group


def together(job):
    old,group=curves(job,'earlier')
    light,sections=curves(job,'tess')
    return ([(s-1000,name,v) for s,name,v in old]+light,
            {s-1000:q for s,q in group.items()}|sections)


def join(info,maps,sign,best,seeds,product,p,sigma):
    score,c,period,i,j,n,count,tests=best
    selected=pk.visits(maps,c,period)
    early=[sign*g.scores[k,0] for g,k in selected.values() if g.sector<0]
    late=[sign*g.scores[k,0] for g,k in selected.values() if g.sector>0]
    assert selected[0][0].sector<0<selected[int(n)][0].sector
    delta=(period-p)/sigma
    assert abs(mk.score(early,late,delta)-score)<1.e-6
    # Use the original measurement function with its pooled score, then
    # report the joint statistic with the two extra signed constraints.
    pooled=pk.score(early+late,delta)
    row,events=ps.describe(info,maps,sign,(pooled,*best[1:]),seeds,product,p,sigma)
    assert score<=pooled+1.e-6
    row.update(score=score,pooled=pooled)
    for prefix,condition in [('archive',lambda s:s<0),('tess',lambda s:s>0)]:
        visits=[q for q in events if condition(q['sector'])]
        assert sum(v['anchor'] for v in visits)==1
        row[prefix+'_selected']=len(visits)
        for k,v in ls.heights(visits,sign).items():
            row[prefix+'_'+k]=v
    return row,events


def inspect(task):
    job,lib,trials=task
    meta,r,_,_=job
    meta=dict(meta,mission="joint")
    p,sig=float(r['period_days']),float(r['period_error_days'])
    basic=dict(meta,nominal_days=p,sigma_days=sig)
    curves,series=together(job)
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
            seeds,split,old,new=mk.peaks(maps,sign)
            eligible=old+new
            ident=r['source_id']+'.'+'j'+str(width_id)+('.up' if sign==1 else '.down')
            q=dict(source_id=meta['source_id'],tic_id=meta['tic_id'],test_id=ident,sign=sign,
                   width=w,sections=len(maps),centers=sum(len(g.center) for g in maps),
                   archive_available=old,tess_available=new,seeds=len(seeds),available=eligible,pairs=0,shifted=0,retained=False)
            log.append(q)
            if not (old and new):
                continue
            result=mk.search(lib,maps,(p,sig),sign,shifts,seeds,split)
            np.maximum(high[:,col],result[:,0],out=high[:,col])
            q.update(pairs=int(result[0,7]),shifted=int(sum(result[1:,7]>0.)))
            if not result[0,7]:
                continue
            q.update(retained=True,score=result[0,0])
            info=dict(basic,sign=sign,test_id=ident,trials=trials)
            record,ev=join(info,maps,sign,result[0],seeds,product,p,sig)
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


def run(program,smoke,preview,limit,measure,workers,trials):
    assert program in ('archive','joint')
    assert trials>=3 and (smoke or not (preview or limit or measure or trials!=TRIALS))
    stage='pair_'+program
    root=kl.archive(stage,smoke)
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    joint=program=='joint'
    pin(pins,mk.SOURCE if joint else pk.SOURCE)
    lib=(mk if joint else pk).build(root)
    queue=list(common(pins,preview,limit))
    if not joint:
        queue=[tess(t) for t in queue]
    print('Jobs',len(queue),'inputs',len(pins),flush=True)
    jobs=[(job,lib,trials) for job in queue[:measure]]
    stats=[]
    noise=[]
    details=[]
    rows=[]
    events=[]
    scores=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(data,high) in enumerate(pool.map(inspect if joint else ps.inspect,jobs),1):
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
    counts=ps.aggregate(stats,rows,scores)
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
    cli.add_argument('program',choices=['archive','joint'])
    cli.add_argument('--review',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--measure',type=int)
    cli.add_argument('--workers',type=int,default=5)
    cli.add_argument('--trials',type=int,default=TRIALS)
    args=vars(cli.parse_args())
    if args.pop('review'):
        from . import pair_review
        pair_review.run(*(args[k] for k in ('program','smoke','preview','workers')))
    else:
        run(**args)

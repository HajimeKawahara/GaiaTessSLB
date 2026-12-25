"""Refit the signed repeat tests with the adaptively completed WD-only bank.

Use the original and clipped free-height statistics on the same sector
rotations. Measure the unperturbed data before reading the independent
simulation for any measurement. Store the simulation fits separately and
exclude them and the reference targets from the across-star comparisons.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import wd_panel as panel,wd_grid as wg,wd_injections as wi,wd_recovery as wr
from . import draw_injections as di,draw_kernel as dk,rank_kernel as rk,draw_search as ds
from . import dense_grid as dg,dense_search as search,dense_review as review,lens_population as lp
from .catalog import write
from .census import source
from .epoch_checks import pin

METHODS=('repeat','free')


def tests(job,meta,physical,free,packed,curves,trials,simulation=False):
    bank,z=wg.unpack(packed)
    scores,options,_=search.evaluate(physical,free,meta,bank,z,curves,job[2],trials,recheck=not simulation)
    winners={}
    epochs={}
    for method in METHODS:
        if method not in scores:
            assert simulation
            continue
        fit=scores[method]
        for col,sign in enumerate((1,-1)):
            _,k,j=fit[0,col]
            g=options[int(j)]
            name='.'.join((meta['source_id'],'synthetic' if simulation else 'wd',method,'rise' if sign>0 else 'dip'))
            q,values=ds.view(sign,name,meta,g,int(k),bank,z,curves,fit[:,col,0])
            idx=q['draw']
            q.update(slot=idx,batch=packed['batch'][idx],draw=packed['draw'][idx],rule=method,
                     forecast_snr=packed['nominal'][idx])
            winners[method,sign]=q
            epochs[method,sign]=values
        for sign in (1,-1):
            r=winners[method,sign]
            r.update(review.tests(r,winners[method,-sign]))
    return winners,epochs,{k:scores[k][:,:,0].copy() for k in METHODS if k in scores},bank,options


def measure(item):
    job,packed,truth,events,physical,free,trials=item
    info,_,_,curves=ds.read(job)
    wins,times,null,bank,options=tests(job,info,physical,free,packed,curves,trials)
    visits=[r for vals in times.values() for r in vals]
    injected=[]
    fake=[]
    attempts=[]
    if truth is not None:
        signal={k:float(truth[k]) for k in ('peak','period_days','center_btjd','duration_days','mu')}
        assert not np.any((bank.period==signal['period_days'])&(bank.center==signal['center_btjd']))
        reach=wi.reach(bank,options,events,signal)
        assert reach['available']==len(packed)
        altered=di.perturb(curves,signal,1.)
        changed,epochs,_,_,_=tests(job,info,physical,free,packed,altered,trials,True)
        for method in METHODS:
            label=method,1
            before=wr.classify(wins[label],times[label],events,signal['duration_days'])
            after=wr.classify(changed.get(label),epochs.get(label,[]),events,signal['duration_days'])
            assert not before['match'] or reach['aligned']
            link=changed[label]['test_id'] if label in changed else None
            record=dict(source_id=info['source_id'],tic_id=info['tic_id'],method=method,
                        actual=wins[label]['test_id'],simulation=link,group=truth['group'],
                        ideal_snr=truth['ideal_snr'],events=len(events),**reach,
                        excluded=before['match'] and before['trigger'],
                        recovered=after['match'] and after['trigger'],
                        selected=after['match'] and after['review'],**after,
                        **{'old_'+k:v for k,v in before.items()})
            attempts.append(record)
        injected=list(changed.values())
        fake=[r for v in epochs.values() for r in v]
    return clean((list(wins.values()),visits,injected,fake,attempts)),null


def jobs(pins,preview,limit):
    path=(OUT/'smoke' if preview else OUT)/'wd_grid'
    grid={r['source_id']:r for r in source((path if preview else CAT)/'wd_grid.csv.gz',pins)}
    truth={r['source_id']:r for r in source(CAT/'wd_injection_cases.csv',pins) if r['status']=='ready'}
    events=defaultdict(list)
    for q in source(CAT/'wd_injection_epochs.csv',pins):
        events[q['source_id']].append(dict(q,center_btjd=float(q['center_btjd'])))
    stars,_=panel.inputs(pins)
    chosen=[r for r in stars if r['source_id'] in grid]
    assert len(chosen)==len(grid) and (preview or len(chosen)==282)
    data=dg.jobs(pins,chosen)
    path=path/'models.npz'
    pin(pins,path)
    if limit:
        data=data[:limit]
    data.sort(key=lambda j:-int(grid[j[0]['source_id']]['grid_visits']))
    with np.load(path) as f:
        for job in data:
            sid=job[0]['source_id']
            yield job,f[sid],truth.get(sid),events[sid]


def compare(winners,draws,pins):
    stars={q['source_id']:q for q in source(CAT/'census.csv.gz',pins)}
    maxima={}
    summary=[]
    peaks=[]
    for method in METHODS:
        source_ids=[k for k in draws[method] if not stars[k]['control_tic']]
        if not source_ids:
            continue
        scores=np.stack([draws[method][k] for k in source_ids]).transpose(0,2,1)
        lp.evaluate(scores,[stars[k] for k in source_ids],'wd',method,maxima,summary,peaks)
    results={(r['source_id'],r['metric'],r['polarity']):r for r in peaks}
    for q in winners:
        if q['control_tic']:
            continue
        sid,rule=q['source_id'],q['rule']
        item=results[sid,rule,'rise' if int(q['sign'])>0 else 'dip']
        assert int(q['ge'])==item['local_ge']
        q.update(family_ge=item['group_ge'],family_tail=item['group_tail'],family_rank=item['rank'],
                 either_tail=results[sid,rule,'either']['group_tail'])
    return maxima,summary,peaks


def tally(attempts):
    for method in METHODS:
        keep=[q for q in attempts if q['method']==method and not q['excluded']]
        yield dict(method=method,trials=len(keep),possible=sum(q['aligned']>0 for q in keep),
                   same_scale=sum(q['aligned_scale']>0 for q in keep),
                   matches=sum(q['match'] for q in keep),triggers=sum(q['trigger'] for q in keep),
                   reviewed=sum(q['review'] for q in keep),recovered=sum(q['recovered'] for q in keep),
                   selected=sum(q['selected'] for q in keep))


def run(smoke,preview,limit,workers,trials):
    assert trials>2 and (smoke or not (preview or limit or trials!=search.TRIALS))
    dest=(OUT/'smoke' if smoke else OUT)/'wd_scan'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,dk.SOURCE)
    pin(pins,rk.SOURCE)
    physical=dk.build(dest)
    free=rk.build(dest)
    tasks=[(*v,physical,free,trials) for v in jobs(pins,preview,limit)]
    print('Stars',len(tasks),'inputs',len(pins),flush=True)
    tables={k:[] for k in ('winners','visits','synthetic','synthetic_visits','comparison')}
    draws={k:{} for k in METHODS}
    with ProcessPoolExecutor(workers) as pool:
        for j,(results,null) in enumerate(pool.map(measure,tasks),1):
            for acc,values in zip(tables.values(),results,strict=True):
                acc.extend(values)
            for method,data in null.items():
                draws[method][results[0][0]['source_id']]=data
            if j%20==0 or j<=4:
                print(j,results[0][0]['tic_id'],len(tables['visits']),flush=True)
    maxima,tables['extremes'],tables['population']=compare(tables['winners'],draws,pins)
    tables['efficiency']=list(tally(tables['comparison']))
    files={p.name:sha(p) for p in (physical,free)}
    for name,data in draws.items():
        p=dest/(name+'.npz')
        np.savez_compressed(p,source_id=np.array(list(data),np.int64),scores=np.stack(list(data.values())))
        files[p.name]=sha(p)
    p=dest/'maxima.npz'
    np.savez_compressed(p,**maxima)
    files[p.name]=sha(p)
    for tag,data in tables.items():
        p=(dest if smoke else CAT)/('wd_scan_'+tag+'.csv.gz')
        write(p,clean(data))
        files[p.name]=sha(p)
    stats=dict(stars=len(tasks),trials=trials,**{k:len(v) for k,v in tables.items()},
               reviewed=Counter(q['rule']+'_'+str(q['sign']) for q in tables['winners']
                                if q['review'] and not q['control_tic']))
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)
    print(tables['efficiency'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--trials',type=int,default=search.TRIALS)
    cli.add_argument('--workers',type=int,default=5)
    run(**vars(cli.parse_args()))

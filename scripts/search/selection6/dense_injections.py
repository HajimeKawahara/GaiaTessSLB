"""Paired injection comparison for the denser OpenOrbit timing test.

Start with the original 550 independent injected ephemerides, their four
scales and the original TESS data. Keep the denser grid selected before
the injection, independent of the injected flux. Re-estimate the noise,
tail and exact epoch coverage after adding the injection. Diagnose
clock reach and pulse finding separately. A time match and rotation
trigger are a sensitivity diagnostic, not a candidate-review decision.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import dense_grid as dg,dense_search as search,draw_search as ds
from . import rank_kernel as rk,draw_kernel as dk,draw_efficiency as de
from . import draw_injections as di,clock_ranks as cr
from .catalog import write
from .census import source
from .epoch_checks import pin


def response(trial,opts,bank,rule,q,truth,size,original):
    side='all' if rule=='all' else 'repeat'
    need=1 if side=='all' else 2
    out=dict(rule=rule,trials=size,scale=original['scale'],need=need,
             earlier=original['recovered'],earlier_zero=original['preexisting'])
    if rule not in trial:
        status='below sensitivity cut' if bank is None else 'too few visits'
        return dict(out,status=status,hits=0,found=0,match=False,trigger=False,recovered=False),[]
    score=trial[rule][:,0,0]
    out.update(cr.tail(score),score=score[0])
    _,index,option=trial[rule][0,0]
    g=opts[int(option)]
    j=g.idx[int(index)]
    epochs=[dict(cycle=k,center_btjd=bank.center[j]+k*bank.period[j],sector=g.grids[h].sector)
            for _,k,_,h,_,_ in g.entries[g.entries[:,0]==int(index)]]
    assert len(epochs)>=need
    hits,match=di.alignment([r['center_btjd'] for r in epochs],truth,q['duration_days'])
    trigger=out['tail']<=(.01 if need==1 else .05) and out['score']>0.
    return dict(out,status='tested',slot=j,draw=bank.draw[j],model=('wd','point')[bank.model[j]],
                period_days=bank.period[j],center_btjd=bank.center[j],duration_days=bank.width[j],
                expected=bank.amp[j],hits=hits,found=len(epochs),match=match,trigger=trigger,
                recovered=match and trigger),epochs


def measure(task):
    job,trial,truth,reference,first,packed,physical,free,size=task
    signal={k:float(trial[k]) for k in ('peak','period_days','center_btjd','duration_days','mu')}
    meta,_,_,curves=ds.read(job)
    need=int(trial['need'])
    methods=('all',) if need==1 else ('repeat','free')
    if packed is not None:
        bank,z=dg.unpack(packed)
        assert np.all((bank.period!=signal['period_days'])|(bank.center!=signal['center_btjd']))
    else:
        bank,z=None,None
    base={k:meta[k] for k in ('source_id','tic_id','g_mag','flag_bits','group')}
    base.update(ideal_snr=first['ideal_snr'],earlier_matched=first['matched'],events=len(truth))
    assert meta['source_id']==trial['source_id']==first['source_id']
    hits=[]
    times=[]
    zero={}
    for scale in di.MULTIPLIERS:
        x=di.perturb(curves,signal,scale)
        if bank is not None:
            winners,options,_=search.evaluate(physical,free,meta,bank,z,x,job[2],size,recheck=scale==0.)
        else:
            winners,options={},[]
        if scale==0.:
            reach=dict(available=0,matched=0,similar=0)
            if bank is not None:
                epochs=[float(q['center_btjd']) for q in truth]
                n,match=de.overlap(bank,options,epochs,signal['duration_days'])
                assert np.array_equal(n,bank.count)
                eligible=n>=need
                share=np.maximum(n,len(epochs))
                meet=eligible&(5*match>=4*share)
                comparable=(bank.amp>=signal['peak']*.5)&(bank.amp<=signal['peak']*2.)
                reach.update(available=int(sum(eligible)),matched=int(sum(meet)),similar=int(sum(meet&comparable)))
                if eligible.any():
                    j=np.argmax(np.where(eligible,match/share,-1.))
                    reach.update(best_hits=match[j],best_visits=n[j],best_slot=j,best_share=match[j]/share[j])
            base.update(reach)
        for rule in methods:
            r,events=response(winners,options,bank,rule,signal,truth,size,reference[str(scale)])
            if scale==0.:
                zero[rule]=r['recovered']
                assert int(base['matched'])>0 or not r['match']
            hits.append(dict(base,**r,preexisting=zero[rule]))
            times.extend(dict(source_id=meta['source_id'],tic_id=meta['tic_id'],rule=rule,scale=scale,**q)
                         for q in events)
    return clean((base,hits,times))


def summary(rows):
    for approach in ('physical','free'):
        for g in ('all',)+di.STRATA:
            if g=='one' and approach=='free':
                continue
            subset=[q for q in rows if (q['rule']=='free')==(approach=='free') and
                    (g=='all' or g==q['group'])]
            for m in di.MULTIPLIERS:
                for b,lo,hi in [('all',0.,np.inf),('low',0.,3.),('mid',3.,6.),('high',6.,np.inf)]:
                    active=[q for q in subset if float(q['scale'])==m and lo<=float(q['ideal_snr'])*m<hi]
                    both=[q for q in active if not q['preexisting'] and q['earlier_zero']=='False']
                    yield dict(approach=approach,group=g,scale=m,snr_bin=b,injections=len(active),
                               trials=len(both),tested=sum(q['status']=='tested' for q in both),
                               earlier_possible=sum(int(q['earlier_matched'])>0 for q in both),
                               possible=sum(q['matched']>0 for q in both),
                               similar=sum(q['similar']>0 for q in both),
                               earlier=sum(q['earlier']=='True' for q in both),
                               triggers=sum(q['trigger'] for q in both),
                               matches=sum(q['match'] for q in both),
                               recovered=sum(q['recovered'] for q in both),
                               gained=sum(q['recovered'] and q['earlier']=='False' for q in both),
                               lost=sum(not q['recovered'] and q['earlier']=='True' for q in both))


def run(smoke,limit,workers,trials):
    assert trials>=3 and (smoke or not (limit or trials!=search.TRIALS))
    folder=(OUT/'smoke' if smoke else OUT)/'dense_injections'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,dk.SOURCE)
    pin(pins,rk.SOURCE)
    physical=dk.build(folder)
    free=rk.build(folder)
    def read(name):
        return source(CAT/('draw_'+name+'.csv'),pins)
    truth={r['source_id']:r for r in read('injection_cases') if r['status']=='injected'}
    orig={r['source_id']:r for r in read('sensitivity')}
    reference=defaultdict(dict)
    events=defaultdict(list)
    for r in read('injection_events'):
        events[r['source_id']].append(r)
    for r in read('injection_results'):
        reference[r['source_id']][r['scale']]=r
    assert len(truth)==len(reference)==len(events)==len(orig)==550
    members=[q for q in dg.sample(pins) if q['source_id'] in truth]
    jobs=dg.jobs(pins,members)
    path=OUT/'dense_grid/models.npz'
    pin(pins,path)
    with np.load(path) as data:
        def packet(job):
            k=job[0]['source_id']
            return (job,truth[k],events[k],reference[k],orig[k],data[k] if k in data else None,
                    physical,free,trials)
        # Include a large signal in the smoke test.
        work=[packet(job) for job in sorted(jobs,key=lambda j:-float(orig[j[0]['source_id']]['ideal_snr']))[:limit]]
    print('Stars',len(work),'inputs',len(pins),flush=True)
    info=[]
    results=[]
    times=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(r,v,t) in enumerate(pool.map(measure,work),1):
            info.append(r)
            results+=v
            times+=t
            if i%25==0 or i<=3:
                print(i,len(results),len(times),flush=True)
    totals=list(summary(results))
    files={p.name:sha(p) for p in (physical,free)}
    for key,data in [('cases',info),('results',results),('times',times),('summary',totals)]:
        f=(folder if smoke else CAT)/('dense_injection_'+key+'.csv')
        write(f,data)
        files[f.name]=sha(f)
    stats=dict(stars=len(info),fits=len(results),clocks=len(times),bins=len(totals),trials=trials,
               status=Counter(q['status'] for q in results))
    dump(folder/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)
    for q in totals:
        if q['group']=='all' and q['scale']==1.:
            print(q,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--trials',type=int,default=search.TRIALS)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

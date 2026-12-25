"""Recover conditional WD injections with both prior grids and the reading cuts.

Test only the independently selected WD ephemerides. The base curve and
grid precede the injection. Use the same number and sequence of rotations
as each actual survey. For a recovery require a match to at least 80% of
the predicted and injected visits within half of one true pulse duration.
Inspect the empirical rotation trigger and the full reading cuts separately.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from . import draw_search as ds,draw_kernel as dk,draw_injections as di,rank_kernel as rk
from . import dense_grid as dg,dense_search as search,dense_review as review,wd_panel as panel
from . import opportunity_lens as ol
from .catalog import write
from .census import source
from .epoch_checks import pin

TESTS=('small','dense','free')


def classify(q,predicted,truth,width):
    hits,match=di.alignment([float(v['center_btjd']) for v in predicted],truth,width)
    if q is None:
        assert not predicted and not match
        return dict(found=0,hits=0,match=False,trigger=False,review=False,wd=False)
    assert int(q['selected'])==len(predicted)
    trigger=float(q['score'])>0. and float(q['tail'])<=.05
    passed=str(q['review'])=='True'
    assert trigger or not passed
    return dict(found=len(predicted),hits=hits,match=match,trigger=trigger,review=passed,wd=q['model']=='wd')


def assess(item):
    job,packed,truth,times,original,physical,free,limit=item
    meta,z,bank,curves=ds.read(job)
    sid=meta['source_id']
    signal={k:float(truth[k]) for k in ('peak','period_days','center_btjd','duration_days','mu')}
    width=signal['duration_days']
    x=di.perturb(curves,signal,1.)
    fits=[]
    epochs=[]
    for kind,model,params in [('small',bank,z),('dense',*dg.unpack(packed))]:
        if kind=='small':
            count=limit or ds.TRIALS
            rates,_=ol.rates_for(x,{},job[2])
            rng=np.random.default_rng([ds.SEED,int(sid)])
            moves={s:np.r_[0.,rng.random(count)] for s in sorted(rates)}
            opts=list(dk.prepare(model,rates))
            response,n=dk.select(physical,opts,model,moves)
            peaks={}
            if np.any(n>=2):
                peaks['repeat']=response[:,:,1]
        else:
            count=limit or search.TRIALS
            peaks,opts,_=search.evaluate(physical,free,meta,model,params,x,job[2],count,recheck=False)
        for rule in (['repeat'] if kind=='small' else ['repeat','free']):
            method=kind if rule=='repeat' else 'free'
            before,base=original[method]
            initial=classify(before,base,times,width)
            info=dict(source_id=sid,tic_id=meta['tic_id'],method=method,group=truth['group'],events=len(times),
                      ideal_snr=truth['ideal_snr'],reachable=int(truth[kind+'_aligned'])>0,
                      old_id=before['test_id'] if before else '',trials=count,
                      **{'old_'+k:v for k,v in initial.items()})
            assert not initial['match'] or info['reachable']
            if rule not in peaks:
                fits.append(dict(info,status='no tested repeat',**classify(None,[],times,width)))
                continue
            trial=peaks[rule]
            info['test_id']=sid+'.injection.'+method
            _,k,j=trial[0,0]
            q,vis=ds.view(1,info['test_id'],meta,opts[int(j)],int(k),model,params,x,trial[:,0,0])
            q['rule']=rule
            # Use the same post-search threshold tests. The reverse
            # statistic is a diagnostic and does not change the cut.
            reverse=dict(score=trial[0,1,0],z=None,test_id=None,tail=None)
            flags=review.tests(q,reverse)
            q.update(review=flags['review'])
            for key in ('score','ge','tail','draw','model','period_days','center_btjd','duration_days',
                        'impact','m2','expected','selected','measured','ppm','error','z','sum_gain','ratio',
                        'near_min','far_min','drop1','away','local_snr','local_remote_snr'):
                info[key]=q.get(key)
            info.update(status='tested',reversed_score=reverse['score'],**classify(q,vis,times,width))
            fits.append(info)
            epochs+=vis
    return clean((fits,epochs))


def tally(fits):
    for method in TESTS:
        for group in ('all','two','three_plus','strong','added'):
            sub=[q for q in fits if q['method']==method and
                 (group=='all' or (group=='two' and q['events']==2)
                  or (group=='three_plus' and q['events']>=3)
                  or (group=='strong' and float(q['ideal_snr'])>=10.)
                  or (group=='added' and q['group']!='repeat6'))]
            keep=[q for q in sub if not (q['old_match'] and q['old_trigger'])]
            yield dict(method=method,group=group,total=len(sub),trials=len(keep),
                       possible=sum(q['reachable'] for q in keep),
                       tested=sum(q['status']=='tested' for q in keep),
                       triggers=sum(q['trigger'] for q in keep),review=sum(q['review'] for q in keep),
                       matches=sum(q['match'] for q in keep),
                       recovered=sum(q['match'] and q['trigger'] for q in keep),
                       reviewed=sum(q['match'] and q['review'] for q in keep),
                       reviewed_wd=sum(q['match'] and q['review'] and q['wd'] for q in keep))


def tasks(pins,preview):
    path=OUT/'smoke/wd_injections' if preview else CAT
    cases={q['source_id']:q for q in source(path/'wd_injection_cases.csv',pins) if q['status']=='ready'}
    truth=defaultdict(list)
    for q in source(path/'wd_injection_epochs.csv',pins):
        truth[q['source_id']].append(q)
    stars,_=panel.inputs(pins)
    chosen=[s for s in stars if s['source_id'] in cases]
    assert len(chosen)==len(cases)==len(truth)
    reference=defaultdict(dict)
    for name in ('draw','dense'):
        winners={}
        used=defaultdict(list)
        for v in source(CAT/(name+'_review.csv.gz'),pins):
            if v['sign']!='1' or v['rule']=='all' or v['source_id'] not in cases:
                continue
            winners[v['test_id']]=v
        for v in source(CAT/(name+'_visits.csv.gz'),pins):
            if v['test_id'] in winners:
                used[v['test_id']].append(v)
        for k,v in winners.items():
            method='small' if name=='draw' else 'free' if v['rule']=='free' else 'dense'
            reference[v['source_id']][method]=(v,used[k])
    path=OUT/'dense_grid/models.npz'
    pin(pins,path)
    with np.load(path) as data:
        for job in dg.jobs(pins,chosen):
            sid=job[0]['source_id']
            original=reference[sid]
            original.setdefault('small',(None,[]))
            assert set(original)==set(TESTS)
            yield job,data[sid],cases[sid],truth[sid],original


def run(smoke,preview,limit,workers,trials):
    assert smoke or not (preview or limit or trials)
    out=(OUT/'smoke' if smoke else OUT)/'wd_recovery'
    out.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,dk.SOURCE)
    pin(pins,rk.SOURCE)
    physical=dk.build(out)
    free=rk.build(out)
    work=[(*v,physical,free,trials) for v in tasks(pins,preview)][:limit]
    print('Profiles',len(work),'inputs',len(pins),flush=True)
    results=[]
    epochs=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(q,v) in enumerate(pool.map(assess,work),1):
            results+=q
            epochs+=v
            if i%10==0 or i<=3:
                print(i,len(epochs),flush=True)
    report=list(tally(results))
    files={p.name:sha(p) for p in (physical,free)}
    for label,data in [('results',results),('visits',epochs),('summary',report)]:
        f=(out if smoke else CAT)/('wd_recovery_'+label+'.csv.gz')
        write(f,data)
        files[f.name]=sha(f)
    stats=dict(stars=len(work),fits=len(results),visits=len(epochs),groups=len(report),
               methods=Counter(v['method'] for v in results if v['review'] and v['match']))
    dump(out/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)
    for row in report:
        if row['group']=='all':
            print(row,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int)
    run(**vars(cli.parse_args()))

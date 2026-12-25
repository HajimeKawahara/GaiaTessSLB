"""Generate out-of-grid WD signals for the high-sensitivity missing-NSS sample.

The earlier injections draw from all positive compact models. Here the
target is narrower. Condition on two or more covered epochs, positive WD
height and both nominal and continuous-time S/N of at least six. Use
a new random stream independent of the search, and report failed attempts
as well. No observed peak, phase rank or polarity determines the injection.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump,orbits,wd_panel as panel
from . import draw_kernel as dk,draw_search as ds,dense_grid as dg
from . import draw_injections as di,draw_efficiency as de,opportunity_lens as ol
from .catalog import write
from .epoch_checks import pin

SEED=962144
BATCHES=4
LIMIT=32


class Generator(di.SeparateDraws):
    def __init__(self,j):
        self.random=SimpleNamespace(default_rng=lambda seed:np.random.default_rng([*seed,SEED,j]))


def fresh(record,star,j):
    with patch.object(orbits,'np',Generator(j)):
        z=orbits.sample(record,star,dg.DRAWS)
    # Preserve original draw indices. Remove all point-lens templates.
    z['usable_nsbh']=np.zeros_like(z['usable_nsbh'])
    return z,dk.bank(z)


def reach(bank,models,epochs,signal):
    times=[q['center_btjd'] for q in epochs]
    n,hits=de.overlap(bank,models,times,signal['duration_days'])
    maximum=np.maximum(n,len(times))
    possible=n>=2
    aligned=possible&(5*hits>=4*maximum)
    wd=bank.model==0
    similar=np.abs(np.log(bank.amp/signal['peak']))<=math.log(2.)
    nearest={}
    if possible.any():
        k=np.argmax(np.where(possible,hits/maximum,-1.))
        nearest=dict(best_share=hits[k]/maximum[k],visits=n[k],matches=hits[k],best=k,
                     period=bank.period[k],center=bank.center[k],width=bank.width[k])
    return dict(available=int(sum(possible)),offered_wd=int(sum(possible&wd)),
                aligned=int(sum(aligned)),aligned_wd=int(sum(aligned&wd)),
                aligned_scale=int(sum(aligned&wd&similar)),**nearest)


def generate(sid,record,stellar,curves,rates,attempts):
    tried=0
    for j in range(BATCHES):
        z,bank=fresh(record,stellar,j)
        n,snr=dg.visibility(bank,rates)
        eligible=np.flatnonzero((n>=2)&(snr>=panel.MINIMUM))
        order=np.random.default_rng([SEED,int(sid),723,j]).permutation(eligible)
        entry=dict(source_id=sid,batch=j,draws=len(z['period']),detached_wd=len(bank.draw),
                   eligible=len(order),checked=0,continuous=0)
        attempts.append(entry)
        for slot in order[:LIMIT]:
            p,c,w,mu=bank.period[slot],bank.center[slot],bank.width[slot],bank.mu[slot]
            entry['checked']+=1
            tried+=1
            covered=di.windows(curves,p,c,w,mu)
            if len(covered)<2:
                continue
            entry['continuous']+=1
            d=bank.draw[slot]
            signal=dict(draw=d,period_days=p,center_btjd=c,duration_days=w,mu=mu,peak=bank.amp[slot],
                        branch=z['branch'][d],m2=z['m2'][d],impact=z['impact'][d],batch=j,
                        nominal=snr[slot],total=tried,events=len(covered))
            info=[dict(source_id=sid,sector=s,**de.sensitivity(v,signal)) for s,v in rates.items()]
            norm=math.sqrt(sum(q['information'] for q in info))
            if norm>=panel.MINIMUM:
                signal.update(ideal_snr=norm,white_snr=math.sqrt(sum(q['apparent'] for q in info)),
                              status='ready')
                return signal,covered,info
    return dict(status='no independent profile',total=tried),[],[]


def measure(task):
    job,record,stellar,packed=task
    raw,z,small,curves=ds.read(job)
    sid=raw['source_id']
    basic={k:raw[k] for k in ('source_id','tic_id','sample','group','g_mag','flag_bits','series')}
    rates,_=ol.rates_for(curves,{},job[2])
    attempts=[]
    outcome,epochs,info=generate(sid,record,stellar,curves,rates,attempts)
    if epochs:
        large,_=dg.unpack(packed)
        for name,bank in [('small',small),('dense',large)]:
            assert not np.any((bank.period==outcome['period_days'])&(bank.center==outcome['center_btjd']))
            x=reach(bank,dk.prepare(bank,rates),epochs,outcome)
            outcome.update({name+'_'+k:v for k,v in x.items()})
        assert outcome['dense_offered_wd']>0
    return clean((dict(basic,**outcome),[dict(source_id=sid,**q) for q in epochs],attempts,info))


def tasks(pins):
    stars,_=panel.inputs(pins)
    chosen=[q for q in stars if not q['control_tic']]
    assert len(chosen)==278 and all(q['flag_bits']=='0' and q['no_nss_solution']=='True' for q in chosen)
    records,stellar=di.star_inputs(pins,chosen)
    items=dg.jobs(pins,chosen)
    path=OUT/'dense_grid/models.npz'
    pin(pins,path)
    with np.load(path) as file:
        for job in items:
            sid=job[0]['source_id']
            yield job,records[sid],stellar[sid],file[sid]


def run(smoke,limit,workers):
    assert smoke or not limit
    root=(OUT/'smoke' if smoke else OUT)/'wd_injections'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    work=list(tasks(pins))[:limit]
    print('Stars',len(work),'inputs',len(pins),flush=True)
    groups={k:[] for k in ('cases','epochs','batches','information')}
    with ProcessPoolExecutor(workers) as pool:
        for j,(out,epochs,attempts,sensitivity) in enumerate(pool.map(measure,work),1):
            groups['cases'].append(out)
            groups['epochs']+=epochs
            groups['batches']+=attempts
            groups['information']+=sensitivity
            if j<=5 or j%20==0:
                print(j,out['tic_id'],out['status'],len(epochs),len(attempts),flush=True)
    files={}
    for name,rows in groups.items():
        file=(root if smoke else CAT)/('wd_injection_'+name+'.csv')
        write(file,rows)
        files[file.name]=sha(file)
    cases=groups['cases']
    stats=dict(**{k:len(v) for k,v in groups.items()},status=Counter(q['status'] for q in cases),
               reachable={k:sum(q.get(k+'_aligned',0)>0 for q in cases) for k in ('small','dense')},
               same_model={k:sum(q.get(k+'_aligned_scale',0)>0 for q in cases) for k in ('small','dense')})
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

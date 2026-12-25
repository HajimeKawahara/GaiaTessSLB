"""Score all positive compact-lens orbit samples without a TESS trigger.

This check uses every no-NSS source with an admissible compact draw and
TESS coverage plus the four known targets. The repeated test can use
just two cycles. It has no minimum predicted signal-to-noise cut. The
total-gain test includes a draw with a single covered cycle. Nothing in
these results is a change to the original catalog or an adopted solution.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math
from unittest.mock import patch

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,dump,load,sha
from . import draw_kernel as dk, epoch_contrast as ec, clock_ranks
from . import lens_curve as lc, lens_search as ls, lens_kernel as lk
from . import opportunity_lens as ol, predicted_flux as pf
from .catalog import write
from .census import BATCH,source
from .epoch_checks import pin
from .roster import BATCHES

SEED=806339
TRIALS=4095
KEYS=('period','t0','impact','duration','m2','branch','usable_wd',
      'usable_nsbh','amplitude_wd','amplitude_point')


def group(r):
    if r['control_tic']:
        return 'control'
    if int(r['window_repeat6_draws']):
        return 'repeat6'
    if int(r['window_repeat_draws']):
        return 'fainter_repeat'
    if int(r['window_observable_draws']):
        return 'one'
    return 'uncovered'


def population(pins):
    stars=[r for r in source(CAT/'census.csv.gz',pins)
           if (r['control_tic'] or r['no_nss_solution']=='True') and int(r['total_sectors'])
           and int(r['window_positive_draws'] or 0)]
    expect={'control':4,'repeat6':632,'fainter_repeat':2801,'one':3175,'uncovered':870}
    assert len(stars)==len({r['source_id'] for r in stars})==7482
    assert Counter(map(group,stars))==expect
    assert all(r['primary_scale']=='FLAME' for r in stars)
    return sorted(stars,key=lambda r:(not r['control_tic'],int(r['source_id'])))


def tasks(pins,preview=0):
    stars=population(pins)
    if preview:
        # Always include the controls. Spread the other rows over the full sky.
        stars=stars[:4]+[stars[k] for k in np.linspace(4,len(stars)-1,preview,dtype=int)]
    wanted={r['source_id']:r for r in stars}
    empty=OUT/'smoke/predict_epochs/gaia_predictions.csv.gz'
    routes=[]
    def reader(file,refs):
        if file==empty:
            routes.append(len(stars))
            return iter(stars)
        return source(file,refs)
    # Request all sectors from the same frozen reader using the source
    # roster in place of its predictions. Only the light curves are needed.
    with patch.object(pf,'source',reader):
        items=list(pf.inputs(pins,True,None))
    assert routes==[len(stars)] and len(items)==len(wanted)
    jobs=[]
    for star,_,series,chosen,extra,asteroid in items:
        sid=star['source_id']
        part=star['sample']
        root=BATCHES[part] if part in BATCHES else BATCH[part][1]
        path=root/'targets'/(sid+'.json')
        pin(pins,path)
        survey=load(path)
        assert survey['source_id']==sid and survey['complete'] and star==wanted[sid]
        match=survey['match']
        file=ROOT/match['orbit_sample_path']
        pin(pins,file,match['sample_sha256'])
        jobs.append((star,file,series,chosen,extra,asteroid))
    return jobs


def read(job):
    star,file,series,chosen,extra,asteroid=job
    with np.load(file) as archive:
        z={k:archive[k] for k in KEYS}
    positive=z['usable_wd']|z['usable_nsbh']
    assert positive.sum()==int(star['window_positive_draws'])
    bank=dk.bank(z)
    meta={k:star[k] for k in ('source_id','tic_id','g_mag','flag_bits','sample','control_tic',
                              'no_nss_solution','window_positive_draws','window_repeat_draws',
                              'window_repeat6_draws','positive_single','positive_bls','positive_stack',
                              'positive_window','n_review','n_caution','epoch_rv_flag')}
    label,curves=list(pf.instruments(star,series,chosen,extra,asteroid))[-1]
    meta.update(group=group(star),series=label)
    return meta,z,bank,curves


def prepare(job,trials):
    meta,z,bank,curves=read(job)
    info={k:meta[k] for k in ('source_id','tic_id')}
    rates,status=ol.rates_for(curves,info,job[2])
    rng=np.random.default_rng(np.random.SeedSequence([SEED,int(meta['source_id'])]))
    rolls={s:np.r_[0.,rng.random(trials)] for s in sorted(rates)}
    grids=list(dk.prepare(bank,rates))
    return meta,z,bank,curves,rates,status,rolls,grids


def exact(g,v,w,mu,p):
    # Keep the same sample of events. Report the lost ones separately.
    grid=lc.map_times(g.curve,g.sector,w,mu,p)
    if grid is None:
        return dict(status='exact template unavailable')
    h=lc.exact(grid,v['center_btjd'])
    h.update(shift=grid.bias,scale=grid.scatter)
    return h


def view(sign,label,info,op,k,bank,z,curves,score):
    a=op.idx[k]
    draw=bank.draw[a]
    model=lk.MODELS[bank.model[a]]
    p=bank.period[a]
    c=bank.center[a]
    w=bank.width[a]
    mu=bank.mu[a]
    expected=bank.amp[a]
    field={s:(name,data) for s,name,data in curves}
    entries=[]
    contrasts=[]
    for _,n,i,h,size,_ in op.entries[op.entries[:,0]==k]:
        g=op.grids[h]
        name,data=field[g.sector]
        center=c+n*p
        assert abs(center-g.center[i])<=.50001*g.step and size==len(g.scores)
        value=g.y[i]
        error=g.error[i]
        gain=lk.evidence(sign*value/error,expected/error)
        row=dict(source_id=info['source_id'],tic_id=info['tic_id'],test_id=label,
                 sector=g.sector,product=name,cycle=n,center_btjd=center,grid_btjd=g.center[i],
                 step=g.step,grid_ppm=value,grid_error=error,grid_coverage=g.coverage[i],
                 grid_gain=gain)
        row.update(exact(g,row,w,mu,p))
        if row['status']=='measured':
            row['gain']=lk.evidence(sign*row['z'],expected/row['error'])
        entries.append(row)
        contrast=ec.observe(data,center,p,w)
        row.update({'local_'+key:x for key,x in contrast.items()})
        contrasts.append(dict(contrast,sector=g.sector,cycle=n,product=name,
                              sigma_btjd=0.,nominal_days=w))
    assert entries and len(entries)==len({r['cycle'] for r in entries})
    target=dict(info,test_id=label,sign=sign,draw=draw,branch=z['branch'][draw],model=model,
                m2=z['m2'][draw],period_days=p,center_btjd=c,duration_days=w,impact=z['impact'][draw],
                grid_width=op.width,expected=expected,selected=len(entries),
                trials=len(score)-1,score=score[0],**clock_ranks.tail(score))
    target.update(ls.heights(entries,sign))
    if target['measured']:
        target.update(ratio=sign*target['ppm']/expected,nominal=expected/target['error'],
                      sum_gain=sum(r.get('gain',0.) for r in entries))
    more=ec.summarize(contrasts)
    target.update({'local_'+key:x for key,x in more.items()})
    for key in ('near','far'):
        fields=['left','right'] if key=='near' else ['far_left','far_right']
        if all(k in more for k in fields):
            target[key+'_min']=min(sign*more[k] for k in fields)
    return target,entries

def search(task):
    job,lib,trials=task
    meta,z,bank,curves,rates,status,rolls,grids=prepare(job,trials)
    out,n=dk.select(lib,grids,bank,rolls)
    sid=meta['source_id']
    tests=[]
    visits=[]
    null={}
    found=n>=1
    multiple=n>=2
    star=dict(meta,sectors=len(status),curves=len(rates),all_models=bank.all,
              supported_widths=len(n),grids=len(grids),covered_models=found.sum(),
              repeat_models=multiple.sum(),model_visits=n.sum(),tested=found.any(),
              repeated=multiple.any(),covered_draws=len(np.unique(bank.draw[found])),
              repeat_draws=len(np.unique(bank.draw[multiple])))
    if out is not None:
        for rule,name in enumerate(dk.CRITERIA):
            if rule and not star['repeated']:
                continue
            for col,sign in enumerate((1,-1)):
                key=sid+'.'+name+('.rise' if sign==1 else '.dip')
                _,k,j=out[0,col,rule]
                r,v=view(sign,key,meta,grids[int(j)],int(k),bank,z,curves,out[:,col,rule,0])
                r['rule']=name
                rewards=[x['grid_gain'] for x in v]
                exact=sum(rewards)
                if rule:
                    assert len(rewards)>=2
                    exact=min(exact,math.sqrt(2.)*(exact-max(rewards)))
                assert np.isclose(exact,r['score'],rtol=1.e-9,atol=1.e-8)
                tests.append(r)
                visits.extend(v)
            null[name]=out[:,:,rule,0].copy()
    assert bool(out is not None)==bool(star['tested'])
    return clean((star,status,tests,visits)),null


def run(smoke,preview,limit,workers,trials):
    assert 3<=trials and (smoke or not (preview or limit or trials!=TRIALS))
    dest=(OUT/'smoke' if smoke else OUT)/'draw_search'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,dk.SOURCE)
    library=dk.build(dest)
    jobs=tasks(pins,preview)[:limit]
    print('Sources',len(jobs),'inputs',len(pins),'trials',trials,flush=True)
    sources=[]
    info=[]
    winners=[]
    events=[]
    controls={name:{} for name in dk.CRITERIA}
    with ProcessPoolExecutor(workers) as pool:
        for i,((r,a,t,v),null) in enumerate(pool.map(search,[(j,library,trials) for j in jobs]),1):
            sources.append(r)
            info.extend(a)
            winners.extend(t)
            events.extend(v)
            for k,x in null.items():
                controls[k][r['source_id']]=x
            if i<=5 or i%50==0:
                print('Star',i,r['tic_id'],r['covered_draws'],r['repeat_draws'],
                      len(winners),len(events),flush=True)
    assert len(winners)==2*sum(len(t) for t in controls.values())
    assert len(events)==sum(q['selected'] for q in winners)
    assert len(set(q['source_id'] for q in sources))==len(jobs)
    files={library.name:sha(library)}
    for name,null in controls.items():
        path=dest/(name+'.npz')
        np.savez_compressed(path,source_id=np.array(list(null),np.int64),scores=np.stack(list(null.values())))
        files[path.name]=sha(path)
    for key,data in [('sources',sources),('noise',info),('winners',winners),('visits',events)]:
        path=(dest if smoke else CAT)/('draw_'+key+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(sources),sectors=len(info),trials=trials,clocks=len(winners),visits=len(events),
               measured=sum(v['status']=='measured' for v in events),
               noise=Counter(v['status'] for v in info),groups=Counter(v['group'] for v in sources),
               tested=Counter(v['group'] for v in sources if v['tested']),
               repeated=Counter(v['group'] for v in sources if v['repeated']),
               physical_draws=sum(int(v['window_positive_draws']) for v in sources),
               covered_draws=sum(v['covered_draws'] for v in sources),
               repeat_draws=sum(v['repeat_draws'] for v in sources))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--preview',type=int,default=0)
    ap.add_argument('--limit',type=int)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(ap.parse_args()))

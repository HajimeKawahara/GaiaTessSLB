"""Exchange fixed predicted clocks between the earlier missions and TESS.

Predict at the actual exposure times of the other instrument without
searching for a new peak, optimizing a phase, changing an integer count
or using the joint clocks. Measure signed residuals and both flanks.
The two directions are correlated. Shift all fixed templates together
within a held-out section for an empirical comparison in each direction.
No test here corrects for all previous discovery and selection steps.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import math

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,dump,sha
from . import mission_search as ms,kepler_light as kl
from . import opportunity_lens as ol,lens_curve as lc,lens_search as ls,epoch_contrast as ec
from .census import source
from .catalog import write

TRIALS=2047
SEED=290935


def keep(q,kind):
    if kind=='single':
        return q['direct']=='True'
    if kind=='orbit':
        return (q['reference']=='True' or q['shape_review']=='True' or
                int(q['measured'])>0 and float(q['z'])>=4.)
    return True


def forecast(q,kind,direction):
    anchored=kind=='single'
    paired=kind=='pair'
    w=float(q['duration_days'])
    b=.5 if kind!='orbit' else float(q['impact'])
    p=float(q['p'] if anchored else q['period_days'])
    c=float(q['center_btjd'])+(float(q['dt_a']) if anchored else 0.)
    n=int(q['separation']) if paired else 0
    flag='direct' if anchored else 'shape' if paired else 'shape_review'
    geometric='direct' if anchored else 'strict' if paired else 'review'
    key=q['event'] if anchored else q['test_id']
    support=q[flag]=='True'
    row={k:q[k] for k in ('source_id','tic_id','number','reference','sign','no_nss_solution','new_source')}
    row.update(test_id=key,direction=direction,kind=kind,train_ppm=q['amplitude_ppm'] if anchored else q['ppm'],
               train_z=q['z'],train_support=support,train_rank=q.get('tail',''),
               train_review=q[geometric]=='True',separation=n,
               center_btjd=c,period_days=p,duration_days=w,impact=b)
    return row


def jobs(pins,preview):
    plans=defaultdict(list)
    for stage,name,direction,kind in [
            ('pair_kepler_review','pair_kepler_review','to_tess','pair'),
            ('kepler_orbits','kepler_winners','to_tess','orbit'),
            ('pair_kepler_review','kepler_single_review','to_tess','single'),
            ('pair_archive_review','pair_archive_review','to_earlier','pair')]:
        for q in source(kl.table(stage,preview)/(name+'.csv.gz'),pins):
            if keep(q,kind):
                plans[q['source_id']].append(forecast(q,kind,direction))
    overlap=list(ms.common(pins,preview))
    for job in overlap:
        info=job[0]
        choices=plans[info['source_id']]
        assert all(r['tic_id']==info['tic_id'] and r['number']==info['number'] for r in choices)
        assert len({r['test_id'] for r in choices})==len(choices)
        yield job,choices


def sample_grid(g,center,trials):
    # nearest valid map entry, allowing only sub-grid displacement
    idx=np.searchsorted(g.center,center)
    j=min((k for k in (idx-1,idx) if 0<=k<len(g.center)),key=lambda k:abs(g.center[k]-center))
    if abs(g.center[j]-center)>g.step+1.e-8:
        return None
    return (j+np.floor(trials*len(g.center)).astype(int))%len(g.center)


def visits(test,curves,rates,cache):
    p,c,w,b=[test[k] for k in ('period_days','center_btjd','duration_days','impact')]
    span=test['separation']
    ref={k:test[k] for k in ('source_id','test_id','direction','tic_id','sign')}
    found=defaultdict(list)
    for s,name,data in curves:
        t=data[0]
        for n in range(math.ceil((t[0]-c)/p),math.floor((t[-1]-c)/p)+1):
            time=c+p*n
            sample=dict(ref,cycle=n,sector=s,product=name,center_btjd=time,cadence=data[3])
            if span:
                sample['anchor_scale']=.25*math.hypot(1.-n/span,n/span)
            key=s,w,b
            if w>=.12*p:
                sample['status']='phase dispersion'
                sample['local_status']=sample['status']
                found[n].append((sample,None,dict(status=sample['status'])))
                continue
            if key not in cache:
                grid=None
                if s in rates and w>=1.5*rates[s].cad and w<.12*p:
                    grid=lc.map_times(rates[s],s,w,math.sqrt(1.-b*b),p)
                cache[key]=grid
            assert w<.12*p
            g=cache[key]
            if g is None:
                sample['status']='unsupported'
            else:
                sample.update(lc.exact(g,time))
            bands=ec.observe(data,time,p,w)
            sample.update({'local_'+k:v for k,v in bands.items()})
            found[n].append((sample,g,bands))
    for n in sorted(found):
        part=found[n]
        chosen=min(part,key=lambda a:(a[0]['status']!='measured',a[0]['cadence'],a[0]['sector']))
        for q in part:
            q[0]['used']=q is chosen
            yield q


def measure(test,curves,rates,cache,shifts):
    data=[]
    kept=[]
    local=[]
    controls=[]
    for q,g,bands in visits(test,curves,rates,cache):
        data.append(q)
        if not q['used']:
            continue
        local.append(dict(bands,sector=q['sector'],cycle=q['cycle'],product=q['product'],
                          sigma_btjd=0.,nominal_days=test['duration_days']))
        if q['status']!='measured':
            continue
        kept.append(q)
        index=sample_grid(g,q['center_btjd'],shifts[q['sector']])
        if index is not None:
            q.update(grid_center=g.center[index[0]],grid_ppm=g.y[index[0]],grid_error=g.error[index[0]],step=g.step)
            inv=g.error[index]**-2
            controls.append((g.y[index]*inv,inv))
    sign=int(test['sign'])
    row=dict(test,attempts=len(local),sections=len(data),**ls.heights(kept,sign))
    row.update({'local_'+k:v for k,v in ec.summarize(local).items()})
    if not kept:
        row['status']='no measurement' if local else 'outside'
        return row,data,None
    if test['separation']:
        row['min_scale']=min(q['anchor_scale'] for q in kept)
        row['max_scale']=max(q['anchor_scale'] for q in kept)
    if row['train_ppm'] not in ('',None):
        row['scale_snr']=sign*float(row['train_ppm'])/row['error']
    if len(kept)!=len(controls):
        row['status']='outside grid'
        return row,data,None
    total=np.asarray(controls).sum(axis=0)
    score=sign*total[0]/np.sqrt(total[1])
    ge=int(np.count_nonzero(score[1:]>=score[0]-1.e-9))
    assert np.isfinite(score).all()
    row.update(status='ranked',trials=len(score)-1,grid_z=score[0],ge=ge,tail=(ge+1.)/len(score))
    return row,data,score


def inspect(task):
    (job,choices),trials=task
    info=job[0]
    rows=[]
    epochs=[]
    null={}
    for direction,side,bands in [('to_earlier','earlier',('pdc','sap')),('to_tess','tess',('tess',))]:
        tests=[q for q in choices if q['direction']==direction]
        if not tests:
            continue
        for band in bands:
            curves,group=ms.curves(job,side,band)
            rates,_=ol.rates_for(curves,{'source_id':info['source_id'],'tic_id':info['tic_id']},group)
            rng=np.random.default_rng([SEED,int(info['source_id']),int(side=='tess')])
            rotations={s:np.r_[0.,rng.random(trials)] for s in sorted(rates)}
            cache={}
            for q in tests:
                result,read,draws=measure(q,curves,rates,cache,rotations)
                result['band']=band
                for r in read:
                    r['band']=band
                rows.append(result)
                epochs+=read
                if draws is not None:
                    null[q['test_id']+'.'+band]=draws
    stars=dict(info,plans=len(choices),tested=len(rows),measured=sum(bool(q['measured']) for q in rows),
               ranked=len(null),visits=len(epochs))
    return clean((stars,rows,epochs)),null


def confirm(r):
    if not r['train_support'] or not r['measured'] or r['status']!='ranked':
        return False
    sign=int(r['sign'])
    values=[sign*float(r[k]) if r.get(k) is not None else -math.inf for k in ('local_snr','local_remote_snr')]
    return bool(r['z']>=3. and r['grid_z']>=2.5 and min(values)>=2. and r['tail']<=.01)


def summarize(rows,controls):
    counts=[]
    for r in rows:
        r['repeat']=confirm(r)
    for band in ('tess','pdc','sap'):
        group=[r for r in rows if r['band']==band]
        for label in ('all','no_nss_solution','new_source','reference'):
            def include(r):
                if label=='reference':
                    return r['reference']=='True'
                return r['reference']!='True' and (label=='all' or r[label]=='True')
            part=[r for r in group if include(r)]
            for sign in ('1','-1'):
                subset=[r for r in part if r['sign']==sign]
                ranked=[r for r in subset if r['status']=='ranked']
                summary=dict(band=band,group=label,sign=sign,stars=len({q['source_id'] for q in subset}),
                             clocks=len(subset),ranked=len(ranked),measured=sum(bool(v['measured']) for v in subset),
                             support=sum(v['train_support'] for v in subset),
                             supported=sum(v['train_support'] and bool(v['measured']) for v in subset),
                             repeat=sum(v['repeat'] for v in subset),repeated=len({v['source_id'] for v in subset if v['repeat']}))
                if ranked:
                    high=np.maximum.reduce([controls[v['test_id']+'.'+band] for v in ranked])
                    for r in ranked:
                        ge=int(np.count_nonzero(high[1:]>=r['grid_z']-1.e-9))
                        r[label+'_ge']=ge
                        r[label+'_tail']=(ge+1.)/len(high)
                    best=max(ranked,key=lambda q:q['grid_z'])
                    summary.update(high=high[0],test_id=best['test_id'],tic_id=best['tic_id'],tail=best[label+'_tail'])
                counts.append(summary)
    return counts


def run(smoke,preview,limit,trials,workers):
    assert smoke or not (preview or limit or trials!=TRIALS)
    root=kl.archive('mission_transfer',smoke)
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    queue=list(jobs(pins,preview))
    print('Matched',len(queue),'pins',len(pins),flush=True)
    stars=[]
    tests=[]
    events=[]
    controls={}
    with ProcessPoolExecutor(workers) as pool:
        for j,(result,draws) in enumerate(pool.map(inspect,((job,trials) for job in queue[:limit])),1):
            star,rows,entries=result
            stars.append(star)
            tests+=rows
            events+=entries
            assert not controls.keys()&draws.keys()
            controls.update(draws)
            if j<=3 or j%25==0:
                print(j,star['tic_id'],len(tests),len(events),flush=True)
    counts=summarize(tests,controls)
    path=root/'shifts.npz'
    np.savez_compressed(path,**controls)
    files={path.name:sha(path)}
    for name,data in [('stars',stars),('clocks',tests),('visits',events),('counts',counts)]:
        file=(root if smoke else CAT)/('mission_'+name+('.csv' if name=='counts' else '.csv.gz'))
        write(file,data)
        files[file.name]=sha(file)
    stats=dict(stars=len(stars),clocks=len(tests),visits=len(events),trials=trials,status=Counter(r['status'] for r in tests),
               repeated=Counter(r['band']+r['sign'] for r in tests if r['repeat'] and r['reference']!='True'))
    dump(root/'checks.json',dict(files=files,summary=stats,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))

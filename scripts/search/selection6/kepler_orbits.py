"""Repeat the signed physical and free-height orbital tests on Kepler and K2.

Use all original OpenOrbit draws and the pre-existing kernels. Propagate
to negative as well as positive BTJD. Search pipeline-corrected photometry.
Repeat within-program shifts over all filters and both signs. Keep the
two previously identified Kepler binaries out of population comparisons.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.search.selection3_review import clean
from . import OUT,CAT,ROOT,dump,sha,load
from . import kepler_light as kl,dense_search as dense,dense_review,draw_search as ds
from . import draw_kernel as dk,epoch_contrast as ec
from .catalog import write
from .census import source,BATCH
from .roster import BATCHES
from .epoch_checks import pin


TRIALS=1023


def archive(pins,preview,limit):
    physical,free=[OUT/'dense_search'/name for name in ('draw_peaks.so','rank_peaks.so')]
    for f in (physical,free):
        pin(pins,f)
    selected=list(kl.used(pins,preview))[:limit]
    ids={q['source_id'] for q,_,_ in selected}
    catalog={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in ids}
    assert catalog.keys()==ids
    for q,file,group in selected:
        sid=q['source_id']
        r=catalog[sid]
        assert r['tic_id']==q['tic_id'] and r['primary_scale']=='FLAME'
        meta={k:q[k] for k in ('source_id','tic_id','mission','number','reference','no_nss_solution',
                               'new_source','total_sectors','flag_bits','precise')}
        meta.update(n_sections=len(group),positive=int(r['window_positive_draws']),sample=r['sample'])
        part=r['sample']
        home=BATCHES[part] if part in BATCHES else BATCH[part][1]
        manifest=home/'targets'/(sid+'.json')
        pin(pins,manifest)
        survey=load(manifest)
        assert survey['source_id']==sid and survey['complete']
        model=ROOT/survey['match']['orbit_sample_path']
        pin(pins,model,survey['match']['sample_sha256'])
        yield meta,model,file,group,physical,free


def curves_for(data,band):
    curves=[]
    for j,v in sorted(data.items()):
        y=v[band]/np.median(v[band])-1.
        curves.append((j,band,ec.series(v['time'],y,v['cad'])))
    return curves


def evaluate(task):
    (meta,model,file,group,physical,free),trials=task
    with np.load(model) as f:
        z={k:f[k] for k in ds.KEYS}
    assert np.sum(z['usable_wd']|z['usable_nsbh'])==meta['positive']
    bank=dk.bank(z)
    meta.update(draws=len(z['period'])//2,models=bank.all,width_ok=len(bank.period),
                covered=0,repeated=0,visits=0,wd=0,point=0)
    if not (group and len(bank.period)):
        return clean((meta,[],[],[])),{}
    curves=curves_for(kl.read(file,group),'pdc')
    winners,opts,noise=dense.evaluate(physical,free,meta,bank,z,curves,group,trials,False)
    count=np.zeros(len(bank.period),int)
    for g in opts:
        count[g.idx]=np.bincount(g.entries[:,0],minlength=len(g.idx))
    meta.update(covered=int(sum(count>0)),repeated=int(sum(count>1)),visits=int(count.sum()),
                wd=int(sum((count>0)&(bank.model==0))),point=int(sum((count>0)&(bank.model==1))))
    assert ('all' in winners)==bool(meta['covered']) and ('repeat' in winners)==bool(meta['repeated'])
    rows=[]
    events=[]
    for rule,v in winners.items():
        for h,sign in enumerate((1,-1)):
            _,i,j=v[0,h]
            op=opts[int(j)]
            slot=op.idx[int(i)]
            label=meta['source_id']+'.kepler.'+rule+('.rise' if sign>0 else '.dip')
            r,epochs=ds.view(sign,label,meta,op,int(i),bank,z,curves,v[:,h,0])
            assert len(epochs)==count[slot]
            r.update(rule=rule,nominal_grid=r['expected']*np.sqrt(sum(e['grid_error']**-2 for e in epochs)))
            rows.append(r)
            events.extend(epochs)
    return clean((meta,noise,rows,events)),{rule:v[:,:,0].copy() for rule,v in winners.items()}


def text_row(r):
    return {'z':'',**{k:'' if v is None else str(v) for k,v in r.items()}}


def review(winners,controls):
    index={(q['source_id'],q['rule'],q['sign']):q for q in winners}
    assert len(index)==len(winners)
    for q in winners:
        s,k,d=map(q.get,('source_id','rule','sign'))
        opposite=index[s,k,-d]
        q.update(dense_review.tests(text_row(q),text_row(opposite)))
    summary=[]
    for family in ('all','new_source','no_nss_solution','reference'):
        def member(q):
            if family=='reference':
                return q['reference']=='True'
            return q['reference']=='False' and (family=='all' or q[family]=='True')
        for rule in dense.METHODS:
            raw=controls[rule]
            for h,sign in enumerate((1,-1)):
                pool=[index[s,rule,sign] for s in raw if member(index[s,rule,sign])]
                info=dict(group=family,rule=rule,sign=sign,stars=len(pool),
                          review=sum(q['review'] for q in pool),shape=sum(q['shape_review'] for q in pool))
                if pool:
                    tests=np.stack([raw[q['source_id']][1:] for q in pool])
                    family_max=tests[:,:,h].max(axis=0)
                    both=tests.max(axis=(0,2))
                    prefix=family+'_'
                    for q in pool:
                        threshold=q['score']-1.e-10
                        ge=int(sum(family_max>=threshold))
                        q.update({prefix+'ge':ge,prefix+'tail':(ge+1.)/(1.+q['trials']),
                                  prefix+'either':(1.+sum(both>=threshold))/(1.+q['trials'])})
                    best=max(pool,key=lambda q:q['score'])
                    info.update(source_id=best['source_id'],tic_id=best['tic_id'],test_id=best['test_id'],
                                score=best['score'],ge=best[prefix+'ge'],trials=best['trials'],tail=best[prefix+'tail'])
                summary.append(info)
    return summary


def run(smoke,preview,limit,trials,workers):
    assert trials>=3 and (smoke or (not (preview or limit) and trials==TRIALS))
    pins={}
    root=kl.archive('kepler_orbits',smoke)
    root.mkdir(parents=True,exist_ok=True)
    queue=[(job,trials) for job in archive(pins,preview,limit)]
    print('Jobs',len(queue),'pins',len(pins),flush=True)
    stars=[]
    scales=[]
    winners=[]
    events=[]
    controls={rule:{} for rule in dense.METHODS}
    with ProcessPoolExecutor(workers) as pool:
        for i,((q,noise,rows,ev),store) in enumerate(pool.map(evaluate,queue),1):
            stars.append(q)
            scales+=noise
            winners+=rows
            events+=ev
            for rule,scores in store.items():
                controls[rule][q['source_id']]=scores
            if i<=2 or i%25==0:
                print(i,q['number'],len(winners),len(events),flush=True)
    counts=review(winners,controls)
    files={}
    for rule,values in controls.items():
        f=root/(rule+'.npz')
        np.savez_compressed(f,source_id=np.array(list(values),dtype='i8'),
                            scores=np.stack(list(values.values())) if values else np.empty((0,trials+1,2)))
        files[f.name]=sha(f)
    for stem,rows in [('stars',stars),('noise',scales),('winners',winners),('visits',events),('extremes',counts)]:
        f=(root if smoke else CAT)/('kepler_'+stem+'.csv.gz')
        write(f,clean(rows))
        files[f.name]=sha(f)
    summary=dict(stars=len(stars),trials=trials,eligible=sum(q['positive']>0 for q in stars),
                 sections=len(scales),covered=len(controls['all']),repeat=len(controls['repeat']),
                 clocks=len(winners),visits=len(events),status=Counter(r['status'] for r in events))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=summary))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--workers',type=int,default=5)
    run(**vars(cli.parse_args()))

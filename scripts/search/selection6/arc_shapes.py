"""Re-examine the shape of the image-selected pulse and dip.

The signed clocks, including all training-only decisions, stay fixed. At
each predicted location fit both the (possibly blended) projection and
the simultaneous fit with a local Matérn baseline. Measure four additional
side intervals geometrically separated from the core. Report signal in
the direction of the test, and multiply by sign for physical flux.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
from scripts.search.selection3_review import clean

from . import CAT,OUT,sha,dump,arc_pairs,profile_math as pm,local_contrasts as lc,red_model
from .catalog import write
from .census import source

MODES=('projection','deblended')


def per_epoch(v,r,a,curve,mode):
    sign=int(r['sign'])
    p,w,t=map(float,[r['period_days'],r['duration_days'],r['center_btjd']])
    c,n,s=float(v['center_btjd']),int(v['cycle']),int(v['sector'])
    assert abs(c-(t+p*n))<1.e-7
    key=v['test_id']
    origin=key.rsplit('.',1)[0] if v['sample']=='held' else key
    base=dict(source_id=r['source_id'],tic_id=r['tic_id'],key=origin,test_id=key,sample=v['sample'],
              mode=mode,sector=s,cycle=n,sign=sign,center_btjd=c,duration_days=w)
    dip=pm.nearby(curve,1.e6,c,p,w,a.cad,n,s)
    red,_=red_model.check(a,c,p,w,t,dip)
    row=dict(base,checked=dip['checked'],masked=dip['masked'],
             offset=dip.get('offset'),span=dip.get('span'),depth_snr=dip.get('depth_snr'),**red)
    sides=[]
    for label,region in [('near',lc.NEAR),('far',lc.FAR)]:
        value=lc.scan(curve,1.e6,c,p,w,t,region)
        sides.append(dict(base,flank=label,**value))
    return row,sides


def summary(entries,flanks):
    r=dict(attempts=len(entries))
    for label in ('near','far'):
        data=[q for q in flanks if q['flank']==label]
        # A held cycle can have a different integer label in another
        # season, for example after a node switch. Use each prediction
        # exactly once. Full-sample cycles are already unique.
        assert len(data)==len(entries)
        tmp=[dict(v,cycle=i) for i,v in enumerate(data)]
        values=lc.combine(tmp)
        for k in ('measured','pc4_lower_snr','pc4_lower_other','pc4_left_snr','pc4_right_snr',
                  'pc4_mean_ppm','pc4_mean_err','pc4_mean_snr','native_lower_snr'):
            r[label+'_'+k]=values.get(k)
    data=[q for q in entries if q['status']=='measured']
    r.update(measured=len(data),masked=sum(q['masked'] for q in data))
    if data:
        a=np.array([q['eps'] for q in data])
        e=np.array([q['uncertainty'] for q in data])
        z=a/e
        w=1./e**2
        h=np.average(a,weights=w)
        s=w.sum()**-.5
        sector=np.array([q['sector'] for q in data])
        best=np.argsort(-z,kind='stable')
        r.update(amplitude=h,error=s,z=h/s,positive=sum(z>0.),nsectors=len(set(sector)),
                 top=z[best[0]],dominant_sector=sector[best[0]],chi2=sum(((a-h)/e)**2))
        for key,idx in [('drop1',best[1:]),('drop2',best[2:]),('away',np.flatnonzero(sector!=sector[best[0]]))]:
            if len(idx):
                r[key]=np.sum(w[idx]*a[idx])/np.sqrt(w[idx].sum())
    return r


def measure(task):
    path,tests,cad,visits,splits=task
    records=[]
    sides=[]
    stats=[]
    with np.load(path) as f:
        series={s:f[str(s)] for s in cad}
    for sign,test in tests.items():
        key=test['test_id']
        for j,mode in enumerate(MODES,1):
            cache={}
            for sample in ('full','held'):
                rows=[]
                bands=[]
                for v in visits[key,sample]:
                    r=test if sample=='full' else splits[v['test_id']]
                    s=int(v['sector'])
                    if s not in cache:
                        y=series[s]
                        a=SimpleNamespace(times=y[:,0],cad=cad[s],flux=sign*y[:,j],components=y[:,3:])
                        cache[s]=a,pm.prepare(a)
                    row,left_right=per_epoch(v,r,*cache[s],mode)
                    rows.append(row)
                    bands+=left_right
                records+=rows
                sides+=bands
                stats.append(dict(test_id=key,sample=sample,mode=mode,source_id=test['source_id'],
                                  tic_id=test['tic_id'],sign=sign,**summary(rows,bands)))
    return clean((stats,records,sides))


def jobs(preview,pins,tic):
    tasks=list(arc_pairs.jobs(preview,pins,tic))
    base=OUT/'smoke/arc_scan' if preview else CAT
    folds=defaultdict(dict)
    epochs=defaultdict(lambda:defaultdict(list))
    for r in source(base/'arc_splits.csv.gz',pins):
        folds[r['source_id']][r['test_id']]=r
    for v in source(base/'arc_visits.csv.gz',pins):
        k=v['test_id']
        sid=k.split('.')[0]
        origin=k.rsplit('.',1)[0] if v['sample']=='held' else k
        epochs[sid][origin,v['sample']].append(v)
    for path,tests,cad,groups in tasks:
        sid=tests[1]['source_id']
        current=epochs[sid]
        for r in tests.values():
            k=r['test_id']
            assert groups[k]==current[k,'full']
            assert len(current[k,'held'])==int(r['held_visits'])
        yield path,tests,cad,current,folds[sid]


def run(smoke,preview,workers,tic,limit):
    assert smoke or not (preview or tic or limit)
    pins={}
    tasks=list(jobs(preview,pins,tic))[:limit]
    root=(OUT/'smoke' if smoke else OUT)/'arc_shapes'
    root.mkdir(parents=True,exist_ok=True)
    print('Stars',len(tasks),flush=True)
    events=[]
    stats=[]
    sides=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(a,b,c) in enumerate(pool.map(measure,tasks),1):
            stats+=a
            events+=b
            sides+=c
            print(i,a[0]['tic_id'],len(b),len(events),flush=True)
    assert len(events)==sum(r['attempts'] for r in stats)
    assert len(stats)==8*len(tasks) and len(sides)==2*len(events)
    counts=dict(stars=len(tasks),clocks=2*len(tasks),summaries=len(stats),visits=len(events),flanks=len(sides),
                status=Counter(q['status'] for q in events),side_status=Counter(q['status'] for q in sides))
    files={}
    for tag,data in [('shapes',stats),('shape_visits',events),('sides',sides)]:
        path=(root if smoke else CAT)/('arc_'+tag+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=counts))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

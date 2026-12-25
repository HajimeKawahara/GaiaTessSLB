"""Remeasure fixed detector, LIA and long-period pulse times under red noise.

Use the same sign, image cutouts, moving Gaia positions, simultaneous
bright field and dip mask as profile_follow. Estimate only from exposures
outside the pulse an additive correlated-noise model. Use the synthetic
flux response on the actual cadence. Never pool different clocks.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from . import differential,profile_follow,scene_fit as scene,amplitude_tests
from . import red_model
from .census import source
from .catalog import write


def tasks(stage,preview,pins,tic):
    label=stage+'_profiles'
    root=OUT/'smoke'/label if preview else CAT
    masks=defaultdict(dict)
    for r in source(root/(stage+'_shape_visits.csv.gz'),pins):
        if r['mode']=='mask':
            key=r['test_id']
            pos=int(r['sector']),int(r['cycle'])
            assert pos not in masks[key]
            v=dict(masked=r['masked']=='True',sign=int(r['sign']),btjd=float(r['center_btjd']),
                   status=r['status'],checked=r['checked']=='True')
            if v['masked']:
                v.update(offset=float(r['offset']),span=float(r['span']))
            masks[key][pos]=v
    tests={q['test_id']:q for q in source(root/(stage+'_shape_summary.csv.gz'),pins)
           if q['mode']=='mask' and (not tic or q['tic_id'] in tic)}
    assert set(tests)<=set(masks)
    for task in profile_follow.jobs(stage,pins,preview,tic):
        _,star,levels,entries,epochs,raw,positions=task
        keys={e['test_id'] for e in entries}
        if not (keys&tests.keys()) and preview:
            continue
        assert keys<=tests.keys()
        for e in entries:
            k=e['test_id']
            q=tests.pop(k)
            assert len(masks[k])==int(q['visits'])
            assert star['source_id']==q['source_id']
            assert int(q['sign'])==e['sign']
            assert all(float(q[s])==float(e[s]) for s in ['duration_days','period_days','center_btjd'])
        yield task,{k:masks.pop(k) for k in keys}
    assert not tests
    assert not masks or tic


def summarize(entries):
    choice={}
    for v in entries:
        v['selected']=False
        n=v['cycle']
        if v['status']=='measured' and (n not in choice or v['uncertainty']<choice[n]['uncertainty']):
            choice[n]=v
    selected=[]
    for n,v in choice.items():
        v['selected']=True
        selected.append(dict(v,pc4_eps=v['ppm'],pc4_err=v['error_ppm'],pc4_snr=v['snr']))
    main,_=amplitude_tests.calculate(selected,1.)
    main.update(visits=len(entries),masked=sum(int(v['masked']) for v in selected),
                red=sum(int(v['ratio']>0.) for v in selected))
    return main


def measure(job):
    (stage,star,levels,tests,epochs,raw,field),masks=job
    flux=1.e6/float(levels['nominal_eps'])
    pins={}
    rows=defaultdict(list)
    traces=[]
    for sector,group in epochs.items():
        fail=None
        try:
            a=differential.detector(star,raw[sector],pins)
            design,members,separations=scene.design(a,field,'bright')
            x,_,_,gain,_=scene.fit(a,design)
        except (ValueError,np.linalg.LinAlgError) as exc:
            fail=str(exc)
        for e,n,c in group:
            k=e['test_id']
            dip=masks[k].pop((sector,n))
            sign=e['sign']
            assert abs(c-dip['btjd'])<1.e-7 and dip['sign']==sign
            p,w,t=[float(e[v]) for v in ('period_days','duration_days','center_btjd')]
            info=dict(test_id=k,sector=sector,cycle=n,center_btjd=c,sign=sign,masked=dip['masked'])
            if fail:
                rows[k].append(dict(info,status=fail))
                continue
            data=SimpleNamespace(times=x.times,cad=x.cad,flux=x.flux*sign,components=x.components)
            res,curve=red_model.check(data,c,p,w,t,dip,trace=True)
            if res['status']=='measured':
                res.update(ppm=res['eps']*flux,error_ppm=res['uncertainty']*flux,
                           nominal_ppm=res['rate']*flux,nominal_error=res['err']*flux)
            rows[k].append(dict(info,**res))
            if not curve:
                continue
            for j,time in enumerate(curve['time']):
                if not curve['held'][j]:
                    continue
                traces.append(dict(test_id=k,sector=sector,cycle=n,days=time,held=curve['held'][j],
                         h=curve['signal'][j],result_ppm=(curve['rate'][j]-curve['baseline'][j])*flux,
                         sigma_ppm=curve['sigma'][j]*flux))
    assert not any(masks.values())
    stats=[]
    detail=[]
    for e in tests:
        k=e['test_id']
        summary=summarize(rows[k])
        meta={name:star[name] for name in ('source_id','tic_id','control_tic','sample','no_nss_solution','new_source')}
        meta.update({name:e[name] for name in ('test_id','period_days','duration_days','center_btjd','sign')})
        stats.append(dict(meta,**summary))
        detail+=rows[k]
    return clean((stats,detail,traces,pins))


def run(stage,smoke,preview,tic,limit,workers):
    assert smoke or not (preview or tic or limit)
    dest=(OUT/'smoke' if smoke else OUT)/(stage+'_red')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    jobs=list(tasks(stage,preview,pins,tic))
    if limit:
        jobs=jobs[:limit]
    assert jobs
    print('Stars',len(jobs),'tests',sum(len(job[1]) for job in jobs),flush=True)
    stats=[]
    detail=[]
    traces=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(q,v,t,refs) in enumerate(pool.map(measure,jobs),1):
            assert all(pins[k]==h for k,h in refs.items())
            stats+=q
            detail+=v
            traces+=t
            if i<=3 or i%10==0:
                print('Measured',i,len(stats),len(detail),len(traces),flush=True)
    assert len(stats)==len({r['test_id'] for r in stats})
    assert sum(q['visits'] for q in stats)==len(detail)
    assert sum(q['available'] for q in stats)==sum(q['selected'] for q in detail)
    files={}
    for label,records in [('summary',stats),('visits',detail),('profiles',traces)]:
        path=(dest if smoke else CAT)/(stage+'_red_'+label+'.csv.gz')
        write(path,records)
        files[path.name]=sha(path)
    report=dict(stars=len(jobs),tests=len(stats),positions=len(detail),selected=sum(q['selected'] for q in detail),
                status=Counter(q['status'] for q in detail),profiles=len(traces),
                timing=sum(q['available']>=2 for q in stats),red=sum(q['red'] for q in stats))
    print(report,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,summary=report,files=files))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=amplitude_tests.STAGES+('anchor',))
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

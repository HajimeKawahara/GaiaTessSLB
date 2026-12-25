"""Return to every raw TESS window in the direct PRF search.

Refit locally at native cadence, estimate noise away from the candidate
times and look for both positive and negative PRF extrema. Sky peaks use
the local quadratic time contrast without temporal component correction.
Their amplitudes are not calibrated detection significances.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import ROOT, OUT, CAT, sha, dump
from . import detector_inputs, differential, polarity_images, six_visits
from .catalog import write
from .census import source
from .inverted import grid


def jobs(pins,preview):
    folder=OUT/'smoke/direct_checks' if preview else CAT
    inputs=OUT/'smoke'/preview if preview else CAT
    stars={a['source_id']:a for a in source(CAT/'census.csv.gz',pins)}
    reference={a['source_id']:a for a in source(inputs/'detector_series.csv.gz',pins)}
    signals=defaultdict(dict)
    for e in source(folder/'direct_checks.csv.gz',pins):
        if e['mode']!='near':
            continue
        sid=e['source_id']
        assert reference[sid]['tic_id']==stars[sid]['tic_id']==e['tic_id']
        keys='tic_id source_id sample event_id kind priority no_nss_solution control_tic new_source warnings'
        event={k:e[k] for k in keys.split()}
        for name in ('duration_days','period_days','center_btjd'):
            event[name]=float(e[name])
        event['single_sector']=int(e['single_sector']) if e['single_sector'] else None
        assert e['event_id'] not in signals[sid]
        signals[sid][e['event_id']]=event
    visits=defaultdict(lambda:defaultdict(list))
    for v in source(folder/'direct_epochs.csv.gz',pins):
        if v['mode']=='near':
            sid=v['source_id']
            s=int(v['sector'])
            e=signals[sid][v['event_id']]
            n=int(v['cycle'])
            epoch=float(v['center_btjd'])
            assert abs(epoch-e['center_btjd']-n*e['period_days'])<1.e-7
            visits[sid][s].append((e,n,epoch))
    stamps=defaultdict(dict)
    for r in source(inputs/'detector_sectors.csv.gz',pins):
        sid=r['source_id']
        s=int(r['sector'])
        if sid in visits and s in visits[sid]:
            assert r['status']=='measured' and s not in stamps[sid]
            stamps[sid][s]=r
    for sid,events in signals.items():
        assert visits[sid].keys()==stamps[sid].keys()
        yield stars[sid],reference[sid],list(events.values()),dict(visits[sid]),stamps[sid]


def basis(a):
    sky=grid(60,4)
    positions=a.center+sky@np.linalg.inv(a.sky).T
    templates=np.array([a.profile(pos) for pos in positions])@a.proj.T
    norms=np.linalg.norm(templates,axis=1)
    return sky,templates,norms


def spatial(a,m,b):
    sky,templates,norms=b
    contrast=m.w@(a.pixels[m.sl]-a.ref)
    data=a.proj@contrast
    num=templates@data
    ok=norms>1.e-10
    q=num/np.maximum(norms,1.e-10)
    j=len(sky)//2
    assert ok[j] and np.allclose(sky[j],0)
    info=dict(apparent_eps=num[j]/norms[j]**2)
    for name,sign in [('plus',1),('minus',-1)]:
        i=np.argmax(np.where(ok,sign*q,-np.inf))
        if sign*q[i]<=0:
            continue
        east,north=sky[i]
        radius=np.hypot(east,north)
        info.update({name+'_east':east,name+'_north':north,name+'_radius':radius,
                     name+'_edge':max(abs(east),abs(north))==60,
                     name+'_eps':num[i]/norms[i]**2,name+'_relative':q[j]/q[i],
                     name+'_value':q[i]})
        if radius>=16:
            g,h=templates[[j,i]]
            fit,_,rank,_=np.linalg.lstsq(np.stack([g,h],axis=1),data,rcond=1.e-6)
            if rank==2:
                leak=g@h/(g@g)
                assert np.isclose(info['apparent_eps'],fit[0]+leak*fit[1],atol=1.e-6)
                info.update({name+'_leak':leak,name+'_joint':fit[0],name+'_neighbor':fit[1]})
    if info.get('plus_value') and info.get('minus_value'):
        info['minus_to_plus']=-info['minus_value']/info['plus_value']
    return info


def sector(star,raw,visits,pins):
    failure=''
    try:
        a=differential.fit_target(differential.detector(star,raw,pins))
    except (ValueError,np.linalg.LinAlgError) as exc:
        failure=str(exc)
        a=None
    archive={}
    scan=None
    for e,n,epoch in visits:
        k=e['event_id']
        w,p=e['duration_days'],e['period_days']
        half=min(.39*p,max(.75,2.5*w))
        row=dict(event_id=k,source_id=e['source_id'],tic_id=e['tic_id'],kind=e['kind'],
                 sector=int(raw['sector']),cycle=n,center_btjd=epoch,duration_days=w)
        if a is None:
            yield dict(row,status=failure)
            continue
        if k not in archive:
            try:
                archive[k]=differential.stats(a,e['center_btjd'],p,w,half)
            except (ValueError,np.linalg.LinAlgError) as exc:
                archive[k]=str(exc)
        ctrl=archive[k]
        if isinstance(ctrl,str):
            yield dict(row,status=ctrl)
            continue
        r=differential.photo(a,epoch,w,half,ctrl)
        if r['status']=='measured':
            if scan is None:
                scan=basis(a)
            m=six_visits.fit(a.times,epoch,a.cad,w,half)
            r.update(spatial(a,m,scan))
        yield dict(row,**r)


def measure(job):
    star,ref,events,per_sector,raw=job
    visits=[]
    by_id=defaultdict(list)
    pins={}
    for s,seq in per_sector.items():
        for q in sector(star,raw[s],seq,pins):
            visits.append(q)
            by_id[q['event_id']].append(q)
    rows=[]
    tmag=float(ref['magnitude']) if ref['photometric_scale']=='T' else None
    for e in events:
        data=by_id[e['event_id']]
        result=polarity_images.summarize(e,data,tmag)
        measured=[r for r in data if r['selected']]
        if measured:
            best=max(measured,key=lambda v:v['pc4_snr'])
            equiv=float(ref['nominal_eps'])
            result.update(best_sector=best['sector'],best_cycle=best['cycle'],
                          pc4_equivalent_ppm=result['pc4_eps']/equiv*1.e6,
                          scale_band=ref['photometric_scale'])
            for k in ('plus_radius','plus_relative','minus_radius','minus_to_plus',
                      'plus_edge','minus_edge','apparent_eps','plus_joint','minus_joint'):
                result['best_'+k]=best.get(k)
        rows.append(result)
    return clean((rows,visits,pins))


def run(smoke,preview,workers,limit):
    assert smoke or not (preview or limit)
    dest=OUT/('smoke/direct_images' if smoke else 'direct_images')
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    tasks=list(jobs(pins,preview))
    print('Selected',len(tasks),'signals',sum(len(r[2]) for r in tasks),flush=True)
    detector_inputs.grid(pins)
    if limit:
        tasks=tasks[:limit]
    summary,visits=[],[]
    with ProcessPoolExecutor(workers) as pool:
        for j,(results,v,refs) in enumerate(pool.map(measure,tasks),1):
            for file,digest in refs.items():
                assert pins[file]==digest
            summary+=results
            visits+=v
            if j%250==0:
                print('Checked',j,len(summary),len(visits),flush=True)
    assert len(summary)==len({r['event_id'] for r in summary})
    assert len(visits)==sum(r['visits'] for r in summary)
    assert len(visits)==len({(r['event_id'],r['sector'],r['cycle']) for r in visits})
    files={}
    for name,data in [('direct_images.csv.gz',summary),('direct_image_visits.csv.gz',visits)]:
        path=(dest if smoke else CAT)/name
        write(path,data)
        files[name]=sha(path)
    stats=dict(stars=len(tasks),signals=len(summary),visits=len(visits),
               status=Counter(r['status'] for r in visits),
               measured=sum(r['measured']>0 for r in summary),unique=sum(r['selected'] for r in visits))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',choices=['detector_series','stress_direct'])
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))

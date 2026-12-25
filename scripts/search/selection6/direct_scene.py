"""Fit the target and Gaia DR4 neighbors simultaneously at frozen epochs.

Positions include the listed proper motions (zero when absent). Fit a
separate rate on every image, in electrons per second. Only the nominal
target magnitude converts an excess to approximate relative units. The
joint fit and its components must preserve the response to all the
selected PSFs, including a signed change at the target.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from . import detector_inputs, differential as df, direct_fields as fields
from . import polarity_images, six_visits
from .catalog import write
from .census import source
from .scene_fit import MODELS,design,fit


def aggregate(event,visits,level):
    r=polarity_images.summarize(event,visits,None)
    sel=[v for v in visits if v['selected']]
    if not sel:
        return r
    r.update(ppm=r['pc4_eps']/level*1.e6,error_ppm=r['pc4_err']/level*1.e6,
             sectors=len({v['sector'] for v in sel}),nearest=min(v['nearest'] for v in sel),
             leverage=max(v['leverage'] for v in sel))
    if len(sel)>1:
        r['chi2dof']=sum(((v['pc4_eps']-r['pc4_eps'])/v['pc4_err'])**2 for v in sel)/(len(sel)-1)
    p=np.array([v['coupling_eps'] for v in sel])
    w=np.array([v['pc4_err']**-2 for v in sel])
    r['mean_leak_ppm']=np.average(p,weights=w)/level*1.e6
    return r


def measure(a,field,e,epochs,model,level):
    w,p,c=map(float,(e['duration_days'],e['period_days'],e['center_btjd']))
    half=min(.39*p,max(.75,2.5*w))
    info={k:e[k] for k in ['source_id','test_id','tic_id','branch','kind','duration_days']}
    info.update(sector=a.sector,model=model)
    tests=[dict(info,cycle=n,center_btjd=t) for n,t in epochs]
    others=[]
    try:
        X,stars,sep=design(a,field,model)
        x,rates,leverage_vector,gain,error=fit(a,X)
        ctrl=df.stats(x,c,p,w,half)
    except (ValueError,np.linalg.LinAlgError) as exc:
        for entry in tests:
            entry.update(status=str(exc))
        return tests,others
    for entry in tests:
        t=entry['center_btjd']
        r=df.photo(x,t,w,half,ctrl)
        entry.update(r,leverage=gain,identity_error=error,n_stars=len(stars),nearest=min(sep[1:],default=999.))
        if r['status']!='measured':
            continue
        m=six_visits.fit(a.times,t,a.cad,w,half)
        obs=m.w@rates[m.sl]
        leak=obs*leverage_vector
        entry.update(native_unshifted=obs[0],coupling_eps=leak[1:].sum(),
                     apparent_eps=leak.sum(),ppm=1.e6*r['pc4_eps']/level,error_ppm=1.e6*r['pc4_err']/level)
        proj=a.proj@X[:,0]
        raw=(a.proj@(m.w@(a.pixels[m.sl]-a.ref)))@proj/(proj@proj)
        assert np.isclose(raw,entry['apparent_eps'],atol=1.e-6)
        for i,star in enumerate(stars):
            others.append(dict(info,cycle=entry['cycle'],center_btjd=t,**star,eps=obs[i],
                               coupling=leverage_vector[i],contribution_eps=leak[i]))
    return tests,others



def tasks(pins,preview):
    ref={r['source_id']:r for r in source(CAT/'detector_series.csv.gz',pins)}
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in ref}
    if preview:
        rows=[r for r in source(OUT/'smoke/direct_ephemeris/checks.csv',pins)
              if r['tic_id'] in preview and r['test_id'].startswith('direct_')]
        for q in rows:
            q['branch']='direct'
        from .direct_targets import collate
        rows.extend(q for q in collate('signed',pins,stars,False) if q['tic_id'] in preview)
        table=OUT/'smoke/direct_checks'
    else:
        rows=list(source(CAT/'direct_targets.csv',pins))
        table=CAT
    by_id=defaultdict(list)
    for r in rows:
        sid=r['source_id']
        assert r['tic_id']==stars[sid]['tic_id']
        by_id[sid].append(r)
    times=defaultdict(lambda:defaultdict(list))
    for kind,path in [('direct',table/'direct_epochs.csv.gz'),('signed',CAT/'polarity_visits.csv.gz')]:
        for v in source(path,pins):
            if v.get('mode','near')!='near':
                continue
            key=kind+'_'+v['event_id']
            times[key][int(v['sector'])].append((int(v['cycle']),float(v['center_btjd'])))
    sectors=defaultdict(dict)
    for z in source(CAT/'detector_sectors.csv.gz',pins):
        if z['source_id'] in by_id and z['status']=='measured':
            sectors[z['source_id']][int(z['sector'])]=z
    for sid,events in by_id.items():
        stamps=sectors[sid]
        poses=fields.read(stars[sid],pins)
        combined={}
        for q in events:
            key=q['test_id']
            entries=times[key]
            cycles=set()
            for values in entries.values():
                for n,t in values:
                    assert abs(t-float(q['center_btjd'])-float(q['period_days'])*n)<1.e-7
                    cycles.add(n)
            assert len(cycles)==int(q['n_epochs'])
            combined[key]=dict(entries)
        yield stars[sid],ref[sid],events,stamps,poses,combined


def joint_tasks(pins,lia):
    """Fit source positions at the exact same visits as the detector checks."""
    if lia:
        from . import lia_images
        jobs=lia_images.jobs(False,pins)
    else:
        from . import direct_more
        jobs=direct_more.jobs(pins)
    for star,reference,events,times,stamps in jobs:
        poses=fields.read(star,pins)
        combined={q['test_id']:defaultdict(list) for q in events}
        for s,blocks in times.items():
            for q,n,t in blocks:
                combined[q['test_id']][s].append((n,t))
        assert all(combined.values()) and times.keys()==stamps.keys()
        yield star,reference,events,stamps,poses,combined


def evaluate(job):
    star,summary,events,stamps,field,timing=job
    level=float(summary['nominal_eps'])
    pins={}
    rows,visits,members=[],[],[]
    packets=defaultdict(list)
    for e in events:
        for sector,pts in timing[e['test_id']].items():
            packets[sector].append((e,pts))
    by_key=defaultdict(list)
    for s,group in packets.items():
        problem='no standard stamp'
        try:
            a=df.detector(star,stamps[s],pins) if s in stamps else None
        except (ValueError,np.linalg.LinAlgError) as exc:
            problem=str(exc)
            a=None
        for e,epochs in group:
            for name in MODELS:
                key=e['test_id'],name
                if a is None:
                    for n,t in epochs:
                        by_key[key].append(dict(test_id=key[0],source_id=star['source_id'],tic_id=star['tic_id'],
                            sector=s,cycle=n,center_btjd=t,model=name,status=problem))
                    continue
                data,extra=measure(a,field,e,epochs,name,level)
                by_key[key]+=data
                members+=extra
    for e in events:
        info={k:e[k] for k in ('source_id','test_id','tic_id','kind','branch','no_nss_solution',
                                'duration_days','center_btjd','period_days')}
        for name in MODELS:
            data=by_key[e['test_id'],name]
            row=aggregate(dict(info,model=name,level=level),data,level)
            rows.append(row)
            visits+=data
    return clean((rows,visits,members,pins))


def run(smoke,preview,workers,limit,lia=False,expanded=False):
    assert smoke or not (preview or limit)
    assert int(lia)+int(bool(preview))+int(expanded)<=1
    assert smoke or lia or expanded
    label='lia_scene' if lia else 'direct_scene'
    dest=(OUT/'smoke' if smoke else OUT)/label
    dest.mkdir(parents=True,exist_ok=True)
    out=dest if smoke else CAT
    pins={}
    jobs=list(joint_tasks(pins,lia) if (lia or expanded) else tasks(pins,preview))
    assert jobs
    detector_inputs.grid(pins)
    print('Fields',len(jobs),'clocks',sum(len(j[2]) for j in jobs),flush=True)
    if limit:
        jobs=jobs[:limit]
    rows,visits,members=[],[],[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(q,v,m,ref) in enumerate(pool.map(evaluate,jobs),1):
            for k,h in ref.items():
                assert pins[k]==h
            rows+=q
            visits+=v
            members+=m
            if i%20==0:
                print('Fields completed',i,len(rows),len(visits),len(members),flush=True)
    files={}
    assert len(rows)==len(MODELS)*len({q['test_id'] for q in rows})
    assert sum(q['visits'] for q in rows)==len(visits)
    assert len(members)==sum(v['n_stars'] for v in visits if v['status']=='measured')
    for name,items in [('scene_models',rows),('scene_visits',visits),('scene_members',members)]:
        path=out/(('lia_' if lia else '')+name+'.csv.gz')
        write(path,items)
        files[path.name]=sha(path)
    stats=dict(stars=len(jobs),signals=len(rows)//len(MODELS),models=len(rows),visits=len(visits),
               members=len(members),measured=Counter(v['model'] for v in rows if v['measured']),
               status=Counter(v['status'] for v in visits))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',nargs='+')
    cli.add_argument('--lia',action='store_true')
    cli.add_argument('--expanded',action='store_true')
    run(**vars(cli.parse_args()))

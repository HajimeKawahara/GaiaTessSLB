"""Check masked image profiles and both sides of the additional pulse times."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,ROOT,OUT,dump,sha
from . import detector_inputs,scene_fit as scene,differential
from . import profile_math as calc,local_contrasts
from .catalog import write
from .epoch_checks import pin


def groups(stage,pins,preview):
    if stage=='stack':
        from .stack_frames import jobs
        yield from jobs(pins,preview)
    elif stage=='anchor':
        from .anchor_clocks import jobs
        yield from jobs(pins,preview)
    elif stage=='direct':
        from .direct_more import jobs
        yield from jobs(pins,available=preview)
    else:
        from .lia_images import jobs
        yield from jobs(False,pins)


def jobs(stage,pins,preview,tic):
    detector_inputs.grid(pins)
    for star,levels,tests,epochs,raw in groups(stage,pins,preview):
        if tic and star['tic_id'] not in tic:
            continue
        try:
            positions=scene.fields.read(star,pins)
        except FileNotFoundError:
            if preview:
                continue
            raise
        for q in raw.values():
            pin(pins,ROOT/q['file'],q['raw_sha256'])
        for e in tests:
            e['sign']=int(e.get('sign',1))
        # The event dictionaries in tests and in the visit index are shared.
        assert all(e['sign'] in [-1,1] for block in epochs.values() for e,n,t in block)
        yield stage,star,levels,tests,epochs,raw,positions


def field(job):
    stage,star,levels,tests,epochs,raw,positions=job
    nominal=float(levels['nominal_eps'])
    info={k:star[k] for k in ('source_id','tic_id','sample','control_tic','new_source','no_nss_solution')}
    pins={}
    by_key=defaultdict(list)
    local=defaultdict(list)
    curves=[]
    for sector,group in epochs.items():
        error=None
        try:
            a=differential.detector(star,raw[sector],pins)
            X,catalog,radii=scene.design(a,positions,'bright')
            x,_,_,gain,_=scene.fit(a,X)
            series=calc.prepare(x)
        except (np.linalg.LinAlgError,ValueError) as exc:
            error=str(exc)
        for e,n,c in group:
            p,w,origin=(float(e[k]) for k in ('period_days','duration_days','center_btjd'))
            row=dict(test_id=e['test_id'],sector=sector,cycle=n,center_btjd=c,sign=e['sign'])
            if error:
                profiles=[dict(row,status=error,mode=v,checked=False,masked=False) for v in calc.METHODS]
                sides=[dict(row,status=error,mode=v) for v in ('near','far')]
            else:
                profiles,sides,data=calc.contrast(x,series,row,nominal,p,w,origin)
                for q in profiles:
                    q.update(nstars=len(catalog),leverage=gain,nearest=min(radii[1:],default=999.))
                curves.extend(data)
            for q in profiles:
                by_key[e['test_id'],q['mode']].append(q)
            for q in sides:
                local[e['test_id'],q['mode']].append(q)
    summary=[]
    visits=[]
    contrasts=[]
    for e in tests:
        key=e['test_id']
        base=dict(info,test_id=key,sign=e['sign'],period_days=e['period_days'],center_btjd=e['center_btjd'],
                  duration_days=e['duration_days'],nominal_eps=nominal)
        if stage=='stack':
            for name in ('subset','event_id','full_score','full_other','observed','transits','compact','draw',
                         'tail','test_count','test_score','initial_check_days'):
                base[name]=e.get(name)
        for label in ('near','far'):
            values=local[key,label]
            report=local_contrasts.combine(values)
            base.update({label+'_'+k:v for k,v in report.items() if k in
                        ['measured','pc4_mean_ppm','pc4_mean_snr','pc4_mean_other','pc4_lower_snr',
                         'pc4_left_snr','pc4_right_snr','pc4_lower_other','native_lower_snr']})
            contrasts+=values
        for mode in calc.METHODS:
            events=by_key[key,mode]
            assert events
            result=calc.combine(events,nominal)
            summary.append(dict(base,mode=mode,**result))
            visits.extend(events)
    return clean((summary,visits,contrasts,curves,pins))


def run(stage,preview,smoke,tic,workers,limit):
    assert smoke or not (preview or tic or limit)
    label=stage+'_profiles'
    dest=(OUT/'smoke' if smoke else OUT)/label
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(jobs(stage,pins,preview,tic))
    print('Fields',len(tasks),'clocks',sum(len(job[3]) for job in tasks),flush=True)
    if limit:
        tasks=tasks[:limit]
    assert tasks
    table=dest if smoke else CAT
    models=[]
    visits=[]
    contrasts=[]
    traces=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(m,v,c,b,refs) in enumerate(pool.map(field,tasks),1):
            for name,digest in refs.items():
                assert pins[name]==digest
            models+=m
            visits+=v
            contrasts+=c
            traces+=b
            if i%20==0:
                print('Fields finished',i,len(models),len(visits),len(contrasts),len(traces),flush=True)
    assert len(models)==len(calc.METHODS)*len({m['test_id'] for m in models})
    assert len(visits)==sum(r['visits'] for r in models)
    assert sum(r['measured'] for r in models)==sum(r['selected'] for r in visits)
    assert 2*len(visits)==len(calc.METHODS)*len(contrasts)
    files={}
    for suffix,rows in [('summary.csv.gz',models),('visits.csv.gz',visits),('sides.csv.gz',contrasts),
                        ('bins.csv.gz',traces)]:
        path=table/(stage+'_shape_'+suffix)
        write(path,rows)
        files[path.name]=sha(path)
    counts=dict(stars=len(tasks),tests=len(models)//len(calc.METHODS),attempts=len(visits)//len(calc.METHODS),
                fits=Counter(v['status'] for v in visits),sides=Counter(v['status'] for v in contrasts),
                binned=len(traces),masked=sum(q['mode']=='mask' and q['masked'] for q in visits))
    dump(dest/'checks.json',dict(summary=counts,inputs=pins,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['stack','direct','lia','anchor'])
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

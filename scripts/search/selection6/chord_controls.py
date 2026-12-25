"""Repeat the local timing comparison with noise fitting at the null epochs.

For each sector, sample anchors stratified in usable time, exclude
a 2.8-day interval anew, then estimate the nuisance frequencies,
covariance and comparison scatter anew. Combine independently drawn
anchors from those libraries. Retain both signs and the maxima over
both widths and all three noise models. These tests condition on the
six sectors, the target, and the nominal period and coverage.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
from scripts.search.selection3_review import clean
from . import ROOT,CAT,OUT,dump,sha
from . import chord_activity as act,scene_fit as scene, chord_timing as timing
from .catalog import write
from .census import source

SEED=225209
COUNT=24
RADIUS=int(round(timing.N*timing.STEP/act.STRIDE))
BLOCK=2*RADIUS+1


def stratify(a,templates,sector,count):
    valid=np.logical_and.reduce([q.valid for q in templates.values()])
    grid=np.flatnonzero(valid&(abs(a.steps)*act.STRIDE>act.GUARD+.75+.60))
    rng=np.random.default_rng(SEED+sector)
    selected=np.array([rng.choice(g) for g in np.array_split(grid,count)])
    assert (np.diff(selected)>0).all()
    return np.r_[a.zero,selected]


def assemble(batch):
    systems={}
    for k in act.WIDTHS:
        vals=[b[k] for b in batch]
        def concatenate(name):
            return np.concatenate([getattr(v,name) for v in vals])
        systems[k]=SimpleNamespace(**{name:concatenate(name) for name in ('num','den','valid')})
    return systems


def evaluate(job):
    t,entry,ref,record,models,fields,count=job
    s=int(entry['sector'])
    c,p,cy=float(entry['center_btjd']),float(entry['period_days']),int(entry['cycle'])
    pins={}
    cam=act.wide.detector(t,record,pins)
    static,A,J=act.wide.field_fit(cam,fields,c)
    assert np.isclose(static['ref_eps'],ref)
    cam.proj=act.wide.project(np.column_stack((act.wide.sky(cam,6),J)),cam.noise)
    x=scene.fit(cam,A[:,:-1])[0]
    a=act.series(x,static['ref_eps'],c)
    curves={i:act.templates(a,float(q['duration_days']),float(q['mu'])) for i,q in models.items()}
    anchors=stratify(a,curves,s,count)
    stats=[]
    batch=defaultdict(list)
    for j,index in enumerate(anchors):
        step=a.steps[index]
        local=a.t-step*act.STRIDE
        shifted=SimpleNamespace(**dict(vars(a),t=local,steps=a.steps-step,zero=index,train=abs(local)>act.GUARD))
        use=slice(index-RADIUS,index+RADIUS+1)
        assert index>=RADIUS and index+RADIUS<len(a.steps)
        for mode in act.MODELS:
            rows,values,_=act.whiten(shifted,p,mode,curves)
            for ix,q in rows.items():
                stats.append(dict(q,sector=s,cycle=cy,anchor=j,offset=step*act.STRIDE,
                                  anchor_btjd=c+step*act.STRIDE))
            batch[mode].append({k:SimpleNamespace(num=q.num[use].copy(),den=q.den[use].copy(),
                                          valid=q.valid[use].copy()) for k,q in values.items()})
        if j in (0,1) or j%4==0:
            print('Sector',s,'anchor',j,'of',count,flush=True)
    return cy,{mode:assemble(batch[mode]) for mode in act.MODELS},stats,pins


def schedule(pins,preview,count):
    t,=[r for r in source(CAT/'census.csv.gz',pins) if r['source_id']==act.chord.SID]
    data={int(v['sector']):v for v in source(CAT/'detector_sectors.csv.gz',pins) if v['source_id']==act.chord.SID}
    test=OUT/'smoke/chord_test' if preview else CAT
    grid=list(source(test/'chord_orbits.csv',pins))
    models={i:min((q for q in grid if int(q['index'])==i),key=lambda r:float(r['chi2'])) for i in act.WIDTHS}
    cat=OUT/'smoke/chord_field' if preview else CAT
    ref={int(q['sector']):float(q['ref_eps']) for q in source(cat/'wide_chord_levels.csv',pins)}
    cat=OUT/'smoke/chord_activity' if preview else CAT
    sectors={int(q['sector']) for q in source(cat/'chord_activity_visits.csv',pins)}
    fields=scene.fields.read(t,pins)
    for v in source(CAT/'direct_opportunities.csv.gz',pins):
        s=int(v['sector'])
        if v['test_id']==act.chord.KEY and s in sectors:
            yield t,v,ref[s],data[s],models,fields,count


def run(smoke,preview,count,trials,workers):
    assert smoke or not (preview or count!=COUNT or trials!=act.TRIALS)
    assert count>=2 and trials>=15
    dest=(OUT/'smoke' if smoke else OUT)/'chord_controls'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    jobs=list(schedule(pins,preview,count))
    assert len(jobs)==6
    root=OUT/'smoke/chord_activity' if preview else CAT
    old={(v['model'],int(v['index'])):v for v in source(root/'chord_activity_summary.csv',pins)}
    stats=[]
    rng=np.random.default_rng(SEED)
    samples=[]
    stored=defaultdict(dict)
    indices={}
    for t,entry,*_ in sorted(jobs,key=lambda q:int(q[1]['cycle'])):
        cy=int(entry['cycle'])
        draws=np.r_[0,rng.integers(1,count+1,size=trials)]
        indices[cy]=draws*BLOCK+RADIUS
        samples.extend(dict(cycle=cy,draw=j,anchor=i) for j,i in enumerate(draws))
    with ProcessPoolExecutor(workers) as pool:
        for cy,measures,rows,refs in pool.map(evaluate,jobs):
            stats+=rows
            for k,v in refs.items():
                assert pins.setdefault(k,v)==v
            for name,m in measures.items():
                stored[name][cy]=m
    stats=clean(stats)
    summary=[]
    draws=[]
    for mode in act.MODELS:
        tables,epochs=act.combine(mode,stored[mode],indices)
        for table in tables:
            original=old[mode,table['index']]
            for key in ('nominal','positive','negative','high_ppm','covered','early','late'):
                assert np.isclose(table[key],float(original[key])),(mode,key)
        summary.extend(tables)
        draws.extend(epochs)
        print('Refit',mode,flush=True)
    high=np.asarray([q['positive'] for q in draws]).reshape(-1,trials+1).max(axis=0)
    low=np.asarray([q['negative'] for q in draws]).reshape(-1,trials+1).max(axis=0)
    for row in summary:
        z=row['positive']
        row.update(all_ge=sum(high[1:]>=z),all_neg=sum(low[1:]>=z),all_q995=np.quantile(high[1:],.995))
    assert len(stats)==6*len(act.MODELS)*(count+1)*len(act.WIDTHS)
    folder=dest if smoke else CAT
    files={}
    for suffix,entries in [('fits.csv.gz',stats),('anchors.csv.gz',samples),('summary.csv',summary),
                           ('maxima.csv.gz',draws)]:
        path=folder/('chord_control_'+suffix)
        write(path,clean(entries))
        files[path.name]=sha(path)
    report=dict(sectors=len(jobs),anchors=count,trials=trials,models=len(summary),timings=len(timing.GRID),
                fits=len(stats),seed=SEED)
    dump(dest/'checks.json',dict(summary=report,inputs=pins,files=files))
    print(report,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--count',type=int,default=COUNT)
    cli.add_argument('--trials',type=int,default=act.TRIALS)
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))

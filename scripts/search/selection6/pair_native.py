"""Refit signed clocks on all full-resolution TESS and Gaia observations.

The nominal flux for the image diagnostics is the absolute measured
height in the peak search. It measures attenuation or amplification
between reductions, without assuming any particular companion.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from . import CAT,OUT,ROOT,FITS,dump,sha
from . import pulse_profiles as pp,pulse_location as pl,direct_orbits as do
from . import pair_data as pd,pair_panel,detector_inputs
from .catalog import write
from .census import source
from .epoch_checks import pin


def mapped(test):
    assert float(test['ppm'])
    return dict(test,grid='pair',methods='period',expected=abs(float(test['ppm'])))


def profiles(opts,root,pins,files):
    stars,clocks,rates,_,paths=pd.rates(pins,opts.preview)
    tasks=[]
    for star in stars:
        sid=star['source_id']
        cad={s:float(v['cadence_days']) for s,v in rates[sid].items() if v['status']=='measured'}
        tasks.append((sid,[mapped(q) for q in clocks[sid]],paths[sid],cad,opts.trials))
    records={k:[] for k in ('profiles','visits','local','sides')}
    rotations={}
    count=0
    with ProcessPoolExecutor(opts.workers) as pool:
        for i,(data,trials) in enumerate(pool.map(pp.measure,tasks[:opts.limit]),1):
            for q in data[0]:
                q['search_absolute_ppm']=q.pop('expected')
                if 'ratio' in q:
                    q['recovered_ratio']=q.pop('ratio')
            for rows,table in zip(records.values(),data,strict=True):
                rows+=table
            assert not rotations.keys()&trials.keys()
            rotations.update(trials)
            count=i
            print(i,data[0][0]['tic_id'],len(data[0]),flush=True)
    assert len(records['profiles'])==2*sum(len(t[1]) for t in tasks[:opts.limit])
    assert len(records['sides'])==2*len(records['local'])
    path=root/'rotations.npz'
    np.savez_compressed(path,**rotations)
    files[path.name]=sha(path)
    stats=dict(stars=count,trials=opts.trials,rotations=len(rotations),
               status=Counter(q['status'] for q in records['visits']))
    return records,stats


def image_jobs(opts,pins):
    detector_inputs.grid(pins)
    stars,clocks,rates,stamps,paths=pd.rates(pins,opts.preview)
    base=OUT/'smoke/pair_profiles' if opts.preview else CAT
    visits=defaultdict(list)
    for r in source(base/'pair_visits.csv.gz',pins):
        if r['mode']=='projection' and r['used']=='True' and r['status']=='measured':
            visits[r['source_id']].append(r)
    for star in stars:
        sid=star['source_id']
        use={q['test_id']:mapped(q) for q in clocks[sid] if q['primary']=='True'}
        chosen=[r for r in visits[sid] if r['test_id'] in use]
        if not chosen:
            continue
        for v in chosen:
            r=stamps[sid][int(v['sector'])]
            pin(pins,ROOT/r['file'],r['raw_sha256'])
        field=pl.field_members(pd.field(star,pins))
        levels={s:float(v['nominal_eps']) for s,v in rates[sid].items()}
        yield star,use,paths[sid],field,stamps[sid],levels,chosen,opts.trials


def location(opts,root,pins,files):
    jobs=list(image_jobs(opts,pins))[:opts.limit]
    tables=defaultdict(list)
    with ProcessPoolExecutor(opts.workers) as pool:
        for i,(records,extra) in enumerate(pool.map(pl.work,jobs),1):
            for k,h in extra.items():
                assert pins[k]==h
            for k,entries in records.items():
                tables['location_'+k]+=entries
            print(i,jobs[i-1][0]['tic_id'],len(records['summary']),flush=True)
    for r in tables['location_summary']:
        for k in ['height','r50','r90','ge']:
            r['search_'+k]=r.pop('nominal_'+k)
    return tables,dict(stars=len(jobs),trials=opts.trials,
                       status=Counter(q['status'] for q in tables['location_epochs']))


def solve(task):
    with patch.object(do,'product',pd.product):
        return do.run_job(task)


def orbits(opts,root,pins,files):
    (root/'fits').mkdir(exist_ok=True)
    pin(pins,FITS)
    stars,clocks=pair_panel.inputs(pins)
    available={}
    for route,(name,_,_) in pd.PARTS.items():
        folder=OUT/'smoke/pair_input' if opts.preview and route=='pair' else CAT
        available[route]={r['source_id'] for r in source(folder/(name+'.csv'),pins) if r['ready']=='True'}
    tasks=[]
    for star in stars:
        sid=star['source_id']
        assert sid in available[star['route']]
        for r in clocks[sid]:
            entry={k:r[k] for k in ('source_id','tic_id','test_id','sign','control_tic','no_nss_solution',
                   'new_source','kind','cycles','n_epochs','center_btjd','period_days','duration_days')}
            tasks.append((star,entry,root,opts.preview))
    rows=[]
    with ProcessPoolExecutor(opts.workers) as pool:
        for j,(row,inputs,products) in enumerate(pool.map(solve,tasks[:opts.limit]),1):
            for k,h in inputs.items():
                assert pins.setdefault(k,h)==h
            assert not files.keys()&products.keys()
            files.update(products)
            rows.append(row)
            if j<=4 or j%10==0:
                print('Test',j,row['test_id'],row['status'],row.get('fixed_delta'),flush=True)
    stats=dict(stars=len({r['source_id'] for r in rows}),checked=sum(bool(q.get('timing_checked')) for q in rows),
               status=Counter(q['status'] for q in rows))
    return {'orbits':rows},stats


def run(opts):
    default=dict(location=pl.TRIALS,profiles=pp.TRIALS,orbits=None)[opts.mode]
    assert opts.smoke or not (opts.limit or opts.preview or opts.trials not in (None,default))
    opts.trials=opts.trials or default
    root=(OUT/'smoke' if opts.smoke else OUT)/('pair_'+opts.mode)
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    files={}
    data,stats=dict(location=location,profiles=profiles,orbits=orbits)[opts.mode](opts,root,pins,files)
    for k,table in data.items():
        stats[k]=len(table)
        path=(root if opts.smoke else CAT)/('pair_'+k+('.csv' if k=='orbits' else '.csv.gz'))
        write(path,table)
        files[path.name]=sha(path)
    dump(root/'checks.json',dict(files=files,inputs=pins,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['orbits','profiles','location'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--trials',type=int)
    run(cli.parse_args())

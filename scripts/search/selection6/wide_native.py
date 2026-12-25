"""Use the signed image and Gaia procedures at the wider TESS clocks.

Normalize the recovered amplitudes by the magnitude of the measured
search amplitude. Keep lens-model expectations in the panel for later
comparison. Use all measured sectors even beyond the original visits.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import CAT,OUT,ROOT,FITS,dump,sha
from . import pulse_profiles as pp,pulse_location as pl,direct_orbits as do
from . import wide_data as wd,wide_panel as panel,pair_native as pn,detector_inputs
from .catalog import write
from .census import source
from .epoch_checks import pin


def mapped(test):
    assert float(test['ppm'])
    return dict(test,expected=abs(float(test['ppm'])))


def profiles(opts,root,pins,files):
    with patch.multiple(pn,pd=wd,mapped=mapped):
        return pn.profiles(opts,root,pins,files)


def location(opts,root,pins,files):
    with patch.object(pn,'image_jobs',image_jobs):
        return pn.location(opts,root,pins,files)


def image_jobs(opts,pins):
    detector_inputs.grid(pins)
    stars,clocks,rates,stamps,paths=wd.rates(pins,opts.preview)
    base=OUT/'smoke/wide_profiles' if opts.preview else CAT
    visits=defaultdict(list)
    for r in source(base/'wide_native_visits.csv.gz',pins):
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
        field=pl.field_members(wd.field(star,pins))
        levels={s:float(v['nominal_eps']) for s,v in rates[sid].items()}
        yield star,use,paths[sid],field,stamps[sid],levels,chosen,opts.trials


def solve(task):
    from .aligned_orbits import at_observation
    with patch.object(do,'product',wd.product):
        return at_observation(task,do.run_job)


def orbits(opts,root,pins,files):
    (root/'fits').mkdir(exist_ok=True)
    pin(pins,FITS)
    stars,clocks=panel.inputs(pins)
    fresh={r['source_id'] for r in source(CAT/'wide_input.csv',pins) if r['ready']=='True'}
    assert fresh=={r['source_id'] for r in stars if r['epoch_route']=='wide'}
    tasks=[]
    for star in stars:
        sid=star['source_id']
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
    root=(OUT/'smoke' if opts.smoke else OUT)/('wide_'+opts.mode)
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    files={}
    data,stats=dict(location=location,profiles=profiles,orbits=orbits)[opts.mode](opts,root,pins,files)
    for k,table in data.items():
        stats[k]=len(table)
        prefix='wide_native_' if opts.mode=='profiles' else 'wide_'
        path=(root if opts.smoke else CAT)/(prefix+k+('.csv' if k=='orbits' else '.csv.gz'))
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

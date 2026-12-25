"""Check the signed sampled clocks on Gaia epoch astrometry and velocities."""
from unittest.mock import patch
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from . import OUT,CAT,FITS,sha,dump,direct_orbits
from . import pulse_input,pulse_panel
from .catalog import write
from .census import source
from .epoch_checks import pin


def measure(task):
    # Isolate only the product locator. The orbit solver is unchanged.
    locator=pulse_input.product
    if 'route' in task[0]:
        from . import wd_follow
        locator=wd_follow.product
    with patch.object(direct_orbits,'product',locator):
        return direct_orbits.run_job(task)


def run(smoke,preview,limit,workers,wd=False):
    name='wd_clock_orbits' if wd else 'pulse_orbits'
    assert smoke or not (preview or limit)
    root=(OUT/'smoke' if smoke else OUT)/name
    (root/'fits').mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,FITS)
    if wd:
        from . import wd_clocks,wd_follow
        stars,tests=wd_clocks.inputs(pins,preview)
        ready=wd_follow.ready(preview,pins)
    else:
        base=OUT/'smoke/pulse_input' if preview else CAT
        ready={r['source_id'] for r in source(base/'pulse_input.csv',pins) if r['ready']=='True'}
        stars,tests=pulse_panel.inputs(pins,preview)
    tasks=[]
    for star in stars:
        sid=star['source_id']
        if sid not in ready:
            assert preview
            continue
        for q in tests[sid]:
            assert int(q['n_epochs'])==len(set(q['cycles'].split()))>0
            event={k:q[k] for k in ('source_id','tic_id','test_id','sign','control_tic','no_nss_solution',
                   'new_source','kind','cycles','n_epochs','center_btjd','period_days','duration_days')}
            tasks.append((star,event,root,preview))
    rows=[]
    files={}
    with ProcessPoolExecutor(workers) as pool:
        for j,(r,inputs,products) in enumerate(pool.map(measure,tasks[:limit]),1):
            for k,h in inputs.items():
                assert pins.setdefault(k,h)==h
            assert not (files.keys()&products.keys())
            files.update(products)
            rows.append(r)
            if j<=4 or j%10==0:
                print('Test',j,r['test_id'],r['status'],r.get('fixed_delta'),flush=True)
    path=(root if smoke else CAT)/(name+'.csv')
    write(path,rows)
    files[path.name]=sha(path)
    counts=dict(stars=len({q['source_id'] for q in rows}),tests=len(rows),
                checked=sum(bool(q.get('timing_checked')) for q in rows),
                status=Counter(q['status'] for q in rows))
    dump(root/'checks.json',dict(inputs=pins,summary=counts,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--wd',action='store_true')
    run(**vars(cli.parse_args()))

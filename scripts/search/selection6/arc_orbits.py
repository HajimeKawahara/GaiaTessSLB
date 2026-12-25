"""Recheck both signed maxima in the native-detector scan with Gaia."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from . import OUT,CAT,FITS,sha,dump,direct_orbits
from .catalog import write
from .census import source
from .epoch_checks import pin


def run(smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    root=(OUT/'smoke' if smoke else OUT)/'arc_orbits'
    (root/'fits').mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,FITS)
    folder=OUT/'smoke/arc_scan' if preview else CAT
    tests=list(source(folder/'arc_clocks.csv',pins))
    stars={q['source_id']:q for q in source(CAT/'census.csv.gz',pins)}
    tasks=[]
    for q in tests:
        assert int(q['n_epochs'])==len(set(q['cycles'].split()))>=2
        event={k:q[k] for k in ('source_id','tic_id','test_id','sign','control_tic','no_nss_solution',
               'new_source','kind','cycles','n_epochs','center_btjd','period_days','duration_days')}
        tasks.append((stars[q['source_id']],event,root,preview))
    rows=[]
    files={}
    with ProcessPoolExecutor(workers) as pool:
        for j,(r,inputs,products) in enumerate(pool.map(direct_orbits.run_job,tasks[:limit]),1):
            for k,h in inputs.items():
                assert pins.setdefault(k,h)==h
            assert not (files.keys()&products.keys())
            files.update(products)
            rows.append(r)
            if j<=4 or j%10==0:
                print('Test',j,r['test_id'],r['status'],r.get('fixed_delta'),flush=True)
    path=(root if smoke else CAT)/'arc_orbits.csv'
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
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))

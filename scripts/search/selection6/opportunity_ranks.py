"""Repeat the signed, four-sided rank tests on a coverage-defined sample.

Reuse the original rank function and random seed exactly. Keep the
overlap with the previous follow-up list for row-by-row comparisons.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import CAT,OUT,sha,dump
from . import clock_ranks as cr,opportunity_flux as phot,rank_kernel as rk
from .catalog import write
from .epoch_checks import pin


def run(smoke,preview,limit,workers,trials):
    assert trials>=3 and (smoke or (not (preview or limit) and trials==cr.TRIALS))
    folder=(OUT/'smoke' if smoke else OUT)/'opportunity_ranks'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,rk.SOURCE)
    lib=rk.build(folder)
    jobs=phot.inputs(pins,preview)[:limit]
    print('Stars',len(jobs),'inputs',len(pins),'rotations',trials,flush=True)
    stars=[]
    tests=[]
    visits=[]
    controls={}
    with ProcessPoolExecutor(workers) as pool:
        for i,(q,data,v,a) in enumerate(pool.map(cr.measure,[(j,lib,trials) for j in jobs]),1):
            stars.append(q)
            tests.extend(data)
            visits.extend(v)
            if a is not None:
                controls[q['source_id']]=a
            if i<=4 or i%25==0:
                print('Measured',i,len(controls),len(tests),len(visits),flush=True)
    assert len({x['test_id'] for x in tests})==len(tests)
    assert len(visits)==sum(a['cycles'] for a in tests)
    assert len(stars)==len(jobs)
    assert set(controls)=={r['source_id'] for r in tests}
    assert sum(r['chosen'] for r in tests)==len(controls)*2
    dest=folder if smoke else CAT
    offsets=folder/'rotations.npz'
    np.savez_compressed(offsets,source_id=np.array(list(controls),dtype=np.int64),
                        maxima=np.stack(list(controls.values())))
    files={p.name:sha(p) for p in (offsets,lib)}
    for name,data in [('sources',stars),('peaks',tests),('visits',visits)]:
        file=dest/('opportunity_rank_'+name+'.csv.gz')
        write(file,data)
        files[file.name]=sha(file)
    stats=dict(stars=len(jobs),eligible=sum(r['eligible']>0 for r in stars),measured=len(controls),
               tests=len(tests),visits=len(visits),rotations=trials,
               trials=sum(r['attempted'] for r in tests),inputs=sum(r['points'] for r in tests),
               limited=sum(r['limited'] for r in tests),
               low_rise=sum(r.get('rise_tail',1.)<=.01 for r in stars),
               low_dip=sum(r.get('dip_tail',1.)<=.01 for r in stars))
    dump(folder/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int,default=cr.TRIALS)
    run(**vars(cli.parse_args()))

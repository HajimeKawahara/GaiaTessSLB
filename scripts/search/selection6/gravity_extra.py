"""Apply the same nine gravity templates to the remaining 43 TESS sources.

These sources have an NSS entry and fail the survey's FLAME selection
for at least one parameter. Keep their hypothetical scales independent
of the search using the primary-star estimates.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean

from . import CAT,OUT,sha,dump
from . import draw_injections as di,dense_grid as dg,dense_search as dense
from .gravity_grid import evaluate,review,TRIALS
from .catalog import write
from .census import source
from .epoch_checks import pin


def sample(pins):
    stars=[q for q in source(CAT/'census.csv.gz',pins)
           if int(q['total_sectors']) and q['no_nss_solution']=='False' and q['primary_scale']!='FLAME']
    assert len(stars)==len({q['source_id'] for q in stars})==43
    assert all(q['primary_scale']=='solar_filter_only' and not q['control_tic'] for q in stars)
    return sorted(stars,key=lambda q:int(q['source_id']))


def run(smoke,trials,workers):
    assert trials>=3 and (smoke or trials==TRIALS)
    folder=(OUT/'smoke' if smoke else OUT)/'gravity_extra'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    stars=sample(pins)
    physical,free=[OUT/'dense_search'/k for k in ('draw_peaks.so','rank_peaks.so')]
    for library in (physical,free):
        pin(pins,library)
    fits,_=di.star_inputs(pins,stars)
    tasks=[(job,fits[job[0]['source_id']],physical,free,trials) for job in dg.jobs(pins,stars)]
    print('Inputs',len(pins),'stars',len(tasks),'trials',trials,flush=True)
    records=[]
    templates=[]
    winners=[]
    visits=[]
    controls={k:{} for k in dense.METHODS}
    with ProcessPoolExecutor(workers) as pool:
        for i,(info,scales,rows,events,scores) in enumerate(pool.map(evaluate,tasks)):
            records.append(info)
            templates+=scales
            winners+=rows
            visits+=events
            for name,v in scores.items():
                controls[name][info['source_id']]=v
            print(i+1,info['tic_id'],info['selected'],info['repeat_selected'],len(events),flush=True)
    assert len(winners)==sum(2*len(v) for v in controls.values())
    assert len(visits)==sum(r['selected'] for r in winners)
    review(winners,controls)
    dest=folder/'rotations.npz'
    np.savez_compressed(dest,**{k+'.'+s:v for k,items in controls.items() for s,v in items.items()})
    files={dest.name:sha(dest)}
    for name,items in [('stars',records),('scales',templates),('winners',winners),('visits',visits)]:
        path=(folder if smoke else CAT)/('gravity_extra_'+name+'.csv.gz')
        write(path,clean(items))
        files[path.name]=sha(path)
    stats=dict(stars=len(records),scales=len(templates),trials=trials,
               clocks=len(winners),visits=len(visits),sectors=sum(r['sectors'] for r in records),
               eligible=sum(r['selected']>0 for r in records),
               repeated=sum(r['repeat_selected']>0 for r in records),
               **{k+'_'+str(sign):sum(bool(r[k]) for r in winners
                                       if r['sign']==sign)
                  for k in ('review','shape_review') for sign in (-1,1)})
    dump(folder/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

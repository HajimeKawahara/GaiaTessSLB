"""Hold out entire observing seasons of the opportunity image search.

At each rotation choose the clock on the retained seasons and sample the
omitted seasons without retiming their events. Require at least two
omitted seasons with measurements to quote a conditional tail area.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import CAT,OUT,sha,dump
from . import opportunity_native as images,lens_forecast as held
from .catalog import write
from .epoch_checks import pin


def jobs(preview,pins,trials,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    library=(OUT/'smoke' if preview else OUT)/(prefix+'native/lens_maxima.so')
    pin(pins,library)
    full=defaultdict(dict)
    for r in images.records(preview,pins,'native','native_fits',wd):
        if r['rule']=='repeat':
            full[r['source_id']][int(r['sign'])]=r
    seen=set()
    for task in images.jobs(preview,pins,trials,wd):
        sid=task[0][1]['source_id']
        if sid in full:
            assert full[sid].keys()=={1,-1}
            seen.add(sid)
            yield task,full[sid],library,trials
    assert full.keys()==seen


def run(smoke,preview,workers,trials,limit,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    assert trials>2 and (smoke or not (preview or trials!=held.TRIALS or limit))
    root=(OUT/'smoke' if smoke else OUT)/(prefix+'forecast')
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(jobs(preview,pins,trials,wd))[:limit]
    print('Stars',len(tasks),'trials',trials,flush=True)
    tests=[]
    visits=[]
    splits=[]
    controls={}
    with ProcessPoolExecutor(workers) as pool:
        for i,((stats,folds,events),draw) in enumerate(pool.map(held.work,tasks),1):
            tests.extend(stats)
            visits.extend(events)
            splits.extend(folds)
            controls[stats[0]['source_id']]=draw
            if i<=4 or i%10==0:
                print('Measured',i,stats[0]['tic_id'],stats[0]['ge'],stats[0].get('gain_ge'),flush=True)
    assert len(controls)*2==len(tests) and len(visits)==sum(r['tested'] for r in tests)
    path=root/'controls.npz'
    np.savez_compressed(path,**controls)
    files={path.name:sha(path)}
    for name,data in [('forecasts',tests),('splits',splits),('held',visits)]:
        path=(root if smoke else CAT)/(prefix+name+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(controls),tests=len(tests),splits=len(splits),visits=len(visits),
               eligible=sum(v['eligible'] for v in tests),
               trials=trials,status=Counter(v['status'] for v in splits))
    dump(root/'checks.json',dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int,default=held.TRIALS)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--wd',action='store_true')
    run(**vars(cli.parse_args()))

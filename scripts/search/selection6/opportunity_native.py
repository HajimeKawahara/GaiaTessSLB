"""Repeat the physical pulse search on complete unbinned image series.

Use all coverage-selected targets independently of the measured ranks and
the presence of peaks in the binned light curves. Archive both signs and
both ranking rules, including the source rows with no accessible clock.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import CAT,OUT,sha,dump
from . import lens_kernel as lk,lens_search as ls,clock_ranks as cr,opportunity_input as oi
from .catalog import write
from .census import source
from .epoch_checks import pin


def records(preview,pins,stage,tag,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    main=OUT/'smoke'/(prefix+stage) if preview else CAT
    return source(main/(prefix+tag+'.csv.gz'),pins)


def jobs(preview,pins,trials,wd=False):
    if wd:
        from . import wd_follow
        stars,stamps,paths=wd_follow.rates(preview,pins)
    else:
        stars=oi.subset(pins)
        base=(OUT/'smoke' if preview else OUT)/'opportunity_rates'
        stamps=defaultdict(dict)
        for r in records(preview,pins,'rates','rates'):
            stamps[r['source_id']][int(r['sector'])]=r
        paths={sid:base/'series'/(sid+'.npz') for sid in stamps}
    gaia=defaultdict(list)
    for r in records(preview,pins,'epochs','predictions',wd):
        sid=r['source_id']
        entry=gaia[sid]
        if (r['node']!='opposite' and r['eligible']=='True' and r['geometry']=='central'
                and r['velocity_mask']=='valid' and float(r['delta'])<=cr.BUDGET):
            entry.append(r)
    assert preview or stamps.keys()==gaia.keys()=={r['source_id'] for r in stars}
    for r in stars:
        sid=r['source_id']
        if sid not in stamps or sid not in gaia:
            continue
        path=paths[sid]
        pin(pins,path)
        assert len(stamps[sid])==int(r['total_sectors'])
        # ls.prepare uses the positive entry solely for catalog metadata.
        yield {1:r},gaia[sid],stamps[sid],path,None,trials


def run(smoke,preview,workers,trials,limit,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    assert trials>2 and (smoke or not (preview or trials!=ls.TRIALS or limit))
    root=(OUT/'smoke' if smoke else OUT)/(prefix+'native')
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,lk.SOURCE)
    lib=lk.build(root)
    tasks=[(task,lib) for task in jobs(preview,pins,trials,wd)][:limit]
    print('Stars',len(tasks),'trials',trials,flush=True)
    stars=[]
    tests=[]
    noise=[]
    visits=[]
    controls={}
    with ProcessPoolExecutor(workers) as pool:
        for i,((s,c,r,e),values) in enumerate(pool.map(ls.measure,tasks),1):
            for rec in r+e:
                rec['test_id']=rec['test_id'].replace('.lens.','.wdnative.' if wd else '.native.')
            stars.append(s)
            tests.extend(r)
            noise.extend(c)
            visits.extend(e)
            if values is not None:
                controls[s['source_id']]=values
            if i<=4 or i%10==0:
                print('Measured',i,s['tic_id'],s['branches'],len(e),s.get('rise_repeat_ge'),flush=True)
    assert len(tests)==4*len(controls) and len(noise)==sum(q['images'] for q in stars)
    assert len(visits)==sum(q['visits'] for q in tests)
    path=root/'controls.npz'
    np.savez_compressed(path,source_id=np.array(list(controls),dtype=np.int64),
                        maxima=np.stack(list(controls.values())))
    files={path.name:sha(path),lib.name:sha(lib)}
    for name,data in [('sources',stars),('fits',tests),('visits',visits),('noise',noise)]:
        path=(root if smoke else CAT)/(prefix+'native_'+name+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(stars),sectors=len(noise),tested=len(controls),clocks=len(tests),trials=trials,
               epochs=len(visits),noise=Counter(v['status'] for v in noise),
               status=Counter(v['status'] for v in visits))
    dump(root/'checks.json',dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int,default=ls.TRIALS)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--wd',action='store_true')
    run(**vars(cli.parse_args()))

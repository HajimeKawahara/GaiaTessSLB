"""Use the same pixel and constrained-Gaia checks for the rank-selected clocks."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import CAT,OUT,FITS,ROOT,sha,dump
from . import rank_frames,profile_follow,red_checks,direct_orbits
from .catalog import write
from .census import source
from .epoch_checks import pin


def targets(preview,pins):
    root=OUT/'smoke/rank_frames' if preview else CAT
    clocks={}
    for q in source(root/'rank_clocks.csv',pins):
        k=q['test_id']
        assert k not in clocks
        q['sign']=int(q['sign'])
        clocks[k]=q
    ids={q['source_id'] for q in clocks.values()}
    stars={s['source_id']:s for s in source(CAT/'census.csv.gz',pins) if s['source_id'] in ids}
    assert stars.keys()==ids
    return root,stars,clocks


def groups(stage,pins,preview):
    assert stage=='rank'
    root,stars,clocks=targets(preview,pins)
    stamps=defaultdict(dict)
    by_star=defaultdict(list)
    epochs=defaultdict(lambda:defaultdict(list))
    for r in source(root/'rank_assets.csv.gz',pins):
        sid=r['source_id']
        s=int(r['sector'])
        assert s not in stamps[sid]
        stamps[sid][s]=r
    for e in clocks.values():
        by_star[e['source_id']].append(e)
    for q in source(root/'rank_coverage.csv.gz',pins):
        e=clocks[q['test_id']]
        sid=q['source_id']
        assert sid==e['source_id']
        s,n,t=int(q['sector']),int(q['cycle']),float(q['center_btjd'])
        assert abs(t-float(e['center_btjd'])-n*float(e['period_days']))<1.e-7
        epochs[sid][s].append((e,n,t))
    assert stars.keys()==epochs.keys()==stamps.keys()
    for sid,entries in by_star.items():
        assert len(entries)==2
        assert stamps[sid].keys()==epochs[sid].keys()
        yield stars[sid],entries[0],entries,dict(epochs[sid]),stamps[sid]


def orbits(smoke,preview,limit,workers):
    dest=(OUT/'smoke' if smoke else OUT)/'rank_orbits'
    (dest/'fits').mkdir(parents=True,exist_ok=True)
    pins={}
    pin(pins,FITS)
    root,stars,clocks=targets(preview,pins)
    jobs=[(stars[v['source_id']],v,dest,preview) for v in clocks.values()]
    tests=[]
    files={}
    with ProcessPoolExecutor(workers) as pool:
        for i,(row,inputs,outputs) in enumerate(pool.map(direct_orbits.run_job,jobs[:limit]),1):
            if i<=3 or i%20==0:
                print('Orbit',i,row['tic_id'],row['status'],row.get('central_delta'),flush=True)
            for f,h in inputs.items():
                assert pins.setdefault(f,h)==h
            assert not (outputs.keys()&files.keys())
            files.update(outputs)
            tests.append(row)
    path=(dest if smoke else CAT)/'rank_orbits.csv'
    write(path,tests)
    files[path.name]=sha(path)
    stats=dict(stars=len({e['source_id'] for e in tests}),tests=len(tests),
               checked=sum(bool(q.get('timing_checked')) for q in tests),
               status=Counter(q['status'] for q in tests))
    dump(dest/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


def run(mode,smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    if mode=='orbits':
        orbits(smoke,preview,limit,workers)
    else:
        driver=profile_follow if mode=='profiles' else red_checks
        with patch.object(profile_follow,'groups',groups):
            driver.run(stage='rank',smoke=smoke,preview=preview,tic=None,limit=limit,workers=workers)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['profiles','red','orbits'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))

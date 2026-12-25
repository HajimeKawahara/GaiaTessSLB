"""Check the boundaries with the same signed tests and image and RV criteria.

The 380 selected targets are distinct from the main, supplement and relaxed
faint batches. Preserve previous Selection identifiers for every overlap.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import ROOT, CAT, OUT, BATCH, dump, load, sha
from . import roster
from scripts.search.selection3_review import write_table


def activate():
    assert BATCH=='selection6_edge_20261223' and CAT.name=='edge'
    assert load(OUT/'selection.json')['targets']==380
    roster.BATCHES.clear()
    roster.BATCHES.update(edge=OUT)


def join():
    for what,field in [('flags','sha256'),('other_nss','output_sha256')]:
        roster.verify(OUT/(what+'.csv'),OUT/(what+'.json'),field)
    roster.verify(OUT/'targets.csv',OUT/'selection.json','targets_sha256')
    targets = roster.index(OUT/'targets.csv')
    flags = roster.index(OUT/'flags.csv')
    others = roster.index(OUT/'other_nss.csv')
    assert targets.keys()==flags.keys() and len(targets)==380
    assert {s for s,t in targets.items() if t['nss_class']=='none'}==others.keys()
    for base,n in [(CAT.parent,70219),(CAT.parent/'faint',4021)]:
        keys = {r['source_id'] for r in roster.records(base/'targets.csv')}
        assert len(keys)==n and keys.isdisjoint(targets)
    previous = {r['source_id']:r for r in roster.records(CAT.parent/'history.csv') if r['source_id'] in targets}
    assert len(previous)==111
    rows = []
    for sid,t in targets.items():
        r = roster.merge(t,flags[sid],others.get(sid,{}),'')
        assert r['new_source']==(sid not in previous)
        prior = previous.get(sid,{})
        assert r['prior']==prior.get('prior','0')
        assert r['prior_searched']==prior.get('prior_searched','0')
        rows.append(dict(r,sample='edge',rough_repeated_snr=t['rough_repeated_snr'],
                         previous_selection=int(prior.get('previous_selection','0'))))
    return rows


def manifest(dest,paths):
    files = [Path(__file__),Path(roster.__file__),CAT/'targets.csv',OUT/'review/manifest.json',
             ROOT/'scripts/common/pulse_search.py',ROOT/'scripts/common/archive.py',*paths]
    hashes = {str(f.relative_to(ROOT)):sha(f) for f in files}
    marker = dest/'manifest.json'
    if marker.exists():
        assert load(marker)==hashes
    else:
        dump(marker,hashes)


def images(workers):
    from . import pixels as px
    for path in [px.PIX,px.FRAMES,px.EVENTS]:
        path.mkdir(parents=True,exist_ok=True)
    paths = sorted((OUT/'review/targets').glob('*.json'))
    assert (OUT/'review/summary.json').is_file() and len(paths)==380
    manifest(px.DEST,[Path(m.__file__) for m in [px,px.frames,px.pixel_vet]])
    with ProcessPoolExecutor(workers) as pool:
        for _ in range(3):
            batch = list(px.queue('edge',paths))
            if not batch:
                break
            px.measure(batch,pool)
    rows = [load(f) for f in sorted(px.EVENTS.glob('*.json'))]
    assert all(r['sample']=='edge' for r in rows)
    assert len(rows)==len({r['event_id'] for r in rows})
    write_table(px.DEST/'measurements.csv',rows)
    info = dict(events=len(rows),sources=len({r['source_id'] for r in rows}),
                image_status=Counter(r['image_status'] for r in rows))
    dump(px.DEST/'summary.json',info)
    print(info,flush=True)


def comparison(workers):
    from . import camera,window_rv,audit
    assert (OUT/'windows/summary.json').is_file() and (OUT/'review/summary.json').is_file()
    (camera.DEST/'epochs').mkdir(parents=True,exist_ok=True)
    manifest(camera.DEST,[Path(m.__file__) for m in [camera,window_rv,audit]]+
             [camera.REFERENCE,OUT/'windows/manifest.json'])
    tasks = [('edge',r['source_id'],*v) for r in roster.records(CAT/'targets.csv')
             for v in camera.windows('edge',r['source_id'])]
    with ProcessPoolExecutor(workers,initializer=camera.initialize) as pool:
        list(pool.map(camera.stats,tasks,chunksize=6))
    camera.collect(len(tasks))


def run(stage,workers,preview):
    activate()
    if stage=='roster':
        rows = join()
        counts = roster.count(rows)
        print(counts,flush=True)
        if not preview:
            CAT.mkdir(exist_ok=True,parents=True)
            write_table(CAT/'targets.csv',rows)
            dump(OUT/'membership.json',dict(counts=counts,table=sha(CAT/'targets.csv')))
        return
    assert not preview and load(OUT/'progress.json')['stage']=='complete'
    if stage=='sectors':
        from . import audit
        audit.run(workers,False,0)
    elif stage=='windows':
        from . import windows
        windows.run(workers,False,0)
    elif stage=='injections':
        from . import injections
        injections.run(workers,120,False,0)
    elif stage=='recurrence':
        from . import recurrence
        recurrence.run(False,workers,None)
    elif stage=='images':
        images(workers)
    elif stage=='comparison':
        comparison(workers)
    elif stage=='window_rv':
        from . import window_rv
        window_rv.run(False,workers)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['roster','sectors','windows','injections','recurrence',
                                      'images','comparison','window_rv'])
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))

"""Run the common measurement functions on the disjoint faint sample only.

Use with faint_context. Exclude the separate 4-object author-table search,
which is already covered by the main analysis. The comparison images and
detector references are independent of any priority decision made later.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from . import ROOT, BATCH, OUT, CAT, load, dump, sha, roster
from scripts.search.selection3_review import write_table


def activate():
    assert BATCH=='selection6_faint_20261223' and CAT.name=='faint'
    assert load(OUT/'selection.json')['targets']==4021
    roster.BATCHES.clear()
    roster.BATCHES.update(faint=OUT)


def manifest(dest,paths):
    files = [Path(__file__),Path(roster.__file__),CAT/'targets.csv',OUT/'review/manifest.json',
             ROOT/'scripts/common/pulse_search.py',ROOT/'scripts/common/archive.py',*paths]
    hashes = {str(f.relative_to(ROOT)):sha(f) for f in files}
    marker = dest/'manifest.json'
    if marker.exists():
        assert load(marker)==hashes
    else:
        dump(marker,hashes)


def images(workers,watch):
    from . import pixels as px
    for path in [px.PIX,px.FRAMES,px.EVENTS]:
        path.mkdir(parents=True,exist_ok=True)
    manifest(px.DEST,[Path(m.__file__) for m in [px,px.frames,px.pixel_vet]])
    seen = set()
    with ProcessPoolExecutor(workers) as pool:
        while True:
            final = (OUT/'review/summary.json').exists()
            files = [p for p in sorted((OUT/'review/targets').glob('*.json')) if p.stem not in seen]
            todo = list(px.queue('faint',files))
            seen.update(p.stem for p in files)
            print('Checked',len(seen),'remaining images in group',len(todo),flush=True)
            px.measure(todo,pool)
            if final:
                break
            if not watch:
                raise RuntimeError('Run after review or request --watch')
            time.sleep(150.)
        assert len(seen)==4021
        for _ in range(2):
            retry = list(px.queue('faint',sorted((OUT/'review/targets').glob('*.json'))))
            if not retry:
                break
            px.measure(retry,pool)
    rows = [load(f) for f in sorted(px.EVENTS.glob('*.json'))]
    assert all(r['sample']=='faint' for r in rows)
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
    tasks = []
    for star in roster.records(CAT/'targets.csv'):
        sid = star['source_id']
        tasks.extend(('faint',sid,*v) for v in camera.windows('faint',sid))
    print('Historical comparison',len(tasks),flush=True)
    with ProcessPoolExecutor(workers,initializer=camera.initialize) as pool:
        for i,_ in enumerate(pool.map(camera.stats,tasks,chunksize=6),1):
            if i%200==0:
                print('Checked',i,flush=True)
    camera.collect(len(tasks))


def run(stage,workers,watch):
    activate()
    if stage=='images':
        images(workers,watch)
    elif stage=='comparison':
        comparison(workers)
    elif stage=='recurrence':
        from . import recurrence
        assert watch or (OUT/'screen/summary.json').is_file()
        recurrence.run(watch,workers,None)
    elif stage=='injections':
        from . import injections
        assert watch or load(OUT/'progress.json')['stage']=='complete'
        injections.run(workers,120,watch,0)
    elif stage=='window_rv':
        from . import window_rv
        assert watch or (OUT/'windows/summary.json').is_file()
        window_rv.run(watch,workers)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['images','comparison','recurrence','injections','window_rv'])
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))

"""Apply the signed and repeated-signal tests to the faint extension.

Use the same measurement functions and thresholds as the broader survey.
Rank within this sample. For the detector controls use stars from all
three batches to cover the CCD, discarding duplicate or close targets.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip

import numpy as np

from scripts.search.selection3_review import clean
from . import ROOT, sha, dump, load


def repeated(tasks,out,catalog,workers,smoke,watch):
    from . import coherent as score
    from .catalog import write
    dest = out/'smoke/coherent_check' if smoke else out/'coherent'
    eligible = [r for r in tasks if r['primary_scale']=='FLAME' and
                int(r['white_draws'])+int(r['massive_draws'])>0]
    assert smoke or len(eligible)==4000
    score.wait_for_ledgers(eligible,workers,dest,watch,smoke)
    selected,epochs,traces = [],[],[]
    counts = Counter()
    for row,visits,profile in score.stored(eligible,dest):
        assert not row['control_tic']
        counts[row['status']] += 1
        if profile is not None:
            selected.append(row)
            epochs.extend(visits)
            traces.append(profile)
    profiles = np.asarray(traces,dtype=float).reshape(-1,score.ROTATIONS+1,2)
    assert len(profiles)==len(selected) and np.isfinite(profiles).all()
    stats = score.summarize(selected,profiles) if selected else {}
    path = dest/'profiles.npz'
    np.savez_compressed(path,source_id=np.array([r['source_id'] for r in selected]),scores=profiles)
    where = dest if smoke else catalog
    table,visits = where/'coherent.csv',where/'coherent_visits.csv.gz'
    write(table,sorted(selected,key=lambda r:-r['up_score']))
    write(visits,epochs)
    dump(dest/'summary.json',dict(preliminary=smoke,roster=len(tasks),tasks=len(eligible),rotations=score.ROTATIONS,
               counts=dict(counts),visits=len(epochs),subsets=stats,
               profile_sha256=sha(path),table_sha256=sha(table),epoch_sha256=sha(visits)))
    print(counts,len(epochs),'visits',flush=True)


def weak_counts(events,dist):
    from .weak_singles import expected
    result = {}
    for (side,sample),shifts in dist.items():
        ranks,tail = expected(shifts)
        direction = 'up' if side>0 else 'down'
        rows = [r for r in events if r['direction']==direction
                and (sample=='all' or r['no_nss_solution']=='True')]
        info = dict(observed=len(rows),shifted=float(tail[0]),sources=len({r['source_id'] for r in rows}))
        for r in rows:
            r['expected_ge_'+sample] = float(tail[np.searchsorted(ranks,r['rank'])])
        for cut in (0,5,10,15,20):
            info['above_'+str(cut)] = dict(observed=sum(r['rank']>=cut for r in rows),
                                          shifted=float(tail[np.searchsorted(ranks,cut)]))
        result[sample+'_'+direction] = info
    return result


def weak(tasks,out,catalog,workers,smoke):
    from .weak_singles import evaluate
    from .catalog import write
    dest = out/'smoke/weak_singles' if smoke else out/'weak_singles'
    dest.mkdir(exist_ok=True,parents=True)
    stars = {r['source_id']:r for r in tasks if r['no_astro_two_body']=='True'
             and float(r['period_days'])>=50. and r['primary_scale']=='FLAME'}
    assert smoke or len(stars)==3511
    events,pins,counts = [],{},Counter()
    dist = {(s,n):[] for s in [1,-1] for n in ['all','no_nss']}
    with ProcessPoolExecutor(workers) as pool:
        for sid,digest,stats,rows,shifts in pool.map(evaluate,stars.values(),chunksize=8):
            assert sid in stars and sid not in pins
            pins[sid] = digest
            counts.update(stats)
            events.extend(rows)
            for side,array in shifts.items():
                dist[side,'all'].extend(array)
                if stars[sid]['no_nss_solution']=='True':
                    dist[side,'no_nss'].extend(array)
    assert stars.keys()==pins.keys() and len({r['event_id'] for r in events})==len(events)
    events.sort(key=lambda r:(-r['rank'],r['event_id']))
    summary = weak_counts(events,dist)
    table = (dest if smoke else catalog)/'weak_singles.csv'
    write(table,clean(events))
    dump(dest/'signatures.json',pins)
    dump(dest/'summary.json',dict(preliminary=smoke,counts=counts,compared=summary,targets=len(stars),
         no_nss=sum(r['no_nss_solution']=='True' for r in stars.values()),
         candidates_sha256=sha(table),signatures_sha256=sha(dest/'signatures.json')))
    print(counts,{k:(v['observed'],v['shifted']) for k,v in summary.items()},flush=True)


def references(main,table,wanted):
    from . import ccd
    from .roster import records
    path = main/'ledger/sectors.csv.gz'
    assert sha(path)==load(main/'ledger/summary.json')['sectors_sha256']
    coords = {r['source_id']:(ccd.vector(r),r['sample']) for r in records(table)}
    assert len(coords)==70219
    refs = defaultdict(list)
    with gzip.open(path,'rt',newline='') as stream:
        for r in csv.DictReader(stream):
            if r['usable']!='True':
                continue
            key = int(r['sector']),int(r.get('camera') or 0),int(r.get('ccd') or 0)
            if key not in wanted or min(key)<1:
                continue
            sid = r['source_id']
            pos,batch = coords[sid]
            refs[key].append(dict(source_id=sid,tic_id=r['tic_id'],xyz=pos,sample=batch,series=r['series'],
                         series_sha256=r['series_sha256'],cadence=float(r['search_bin_days']),provenance=r['provenance']))
    return refs


def detectors(tasks,out,catalog,workers,smoke):
    from . import ccd, roster
    from .catalog import write
    main = ROOT/'results/selection6_search_20261223'
    roster.BATCHES.update(primary=main,supplement=roster.EXT)
    if smoke:
        ccd.DEST = out/'smoke/ccd'
    dest = ccd.DEST
    (dest/'detectors').mkdir(parents=True,exist_ok=True)
    positions = {r['source_id']:dict(xyz=ccd.vector(r),sample=r['sample']) for r in tasks}
    jobs = list(ccd.epochs(smoke,[],positions))
    refs = references(main,catalog.parent/'targets.csv',{k for k,_,_ in jobs})
    both = [(k,epochs,sorted(rows+refs[k],key=lambda r:r['source_id'])) for k,epochs,rows in jobs]
    pins,rows = {},[]
    with ProcessPoolExecutor(workers) as pool:
        for p,h,count in pool.map(ccd.detector,both):
            assert p not in pins and sha(ROOT/p)==h
            pins[p] = h
            part = load(ROOT/p)['rows']
            assert len(part)==count
            rows.extend(part)
    assert len({r['key'] for r in rows})==len(rows)==sum(len(items) for k,items,ref in both)
    regular = [r for r in rows if not r['kind'].startswith('weak_')]
    down = [r for r in rows if r['kind']=='weak_down']
    up = [r for r in rows if r['kind']=='weak_up']
    stats = dict(preliminary=smoke,epochs=len(rows),legacy=len(regular),sources=len({r['source_id'] for r in rows}),
                 fits=sum(r['ccd_n'] for r in rows),few=sum(r['ccd_n']<12 for r in rows),
                 previously_few=sum(r['previous_ccd_n']<12 for r in regular),
                 newly_covered=sum(r['previous_ccd_n']<12<=r['ccd_n'] for r in regular),
                 newly_flagged=sum(r['bright'] and not r['previous'] for r in regular),
                 bright_count=sum(r['bright'] for r in regular),dim_count=sum(r['dim'] for r in regular),
                 weak_up=len(up),weak_up_bright=sum(r['bright'] for r in up),
                 weak_down=len(down),weak_down_dim=sum(r['dim'] for r in down))
    path = (dest if smoke else catalog)/'ccd.csv.gz'
    write(path,rows)
    dump(dest/'signatures.json',pins)
    dump(dest/'summary.json',dict(**stats,signatures=sha(dest/'signatures.json'),sha256=sha(path)))
    print(stats,flush=True)


def run(stage,workers,smoke,watch):
    from .faint_context import paths
    paths()
    from .faint_checks import activate
    activate()
    from . import OUT, CAT
    from .roster import records
    tasks = list(records(CAT/'targets.csv'))
    assert len(tasks)==len({r['source_id'] for r in tasks})==4021
    assert all(r['sample']=='faint' and r['new_source']=='True' and r['no_astro_two_body']=='True' for r in tasks)
    if smoke and stage!='ccd':
        available = {p.stem for p in (OUT/'ledger/targets').glob('*.json')}
        tasks = [r for r in tasks if r['source_id'] in available]
    if stage=='coherent':
        repeated(tasks,OUT,CAT,workers,smoke,watch)
    elif stage=='coherent_review':
        from . import coherent_review
        coherent_review.run(smoke,workers)
    elif stage=='weak_singles':
        weak(tasks,OUT,CAT,workers,smoke)
    elif stage=='ccd':
        detectors(tasks,OUT,CAT,workers,smoke)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['coherent','coherent_review','weak_singles','ccd'])
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--watch',action='store_true')
    run(**vars(cli.parse_args()))

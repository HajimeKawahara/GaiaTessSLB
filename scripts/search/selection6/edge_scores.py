"""Complete the coherent, weak-pulse and detector tests on the boundary sample.

Read each input once under the edge configuration. Use the original
calibration and signed score functions, ranking within this disjoint
sample. Only use the main samples as additional CCD references.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.search.selection3_review import clean
from . import ROOT, sha, dump, load
from .faint_scores import detectors, weak_counts


def repeated(tasks,out,catalog,workers,smoke,watch):
    from . import coherent as score
    from .catalog import write
    dest = out/'smoke/coherent_check' if smoke else out/'coherent'
    eligible = [r for r in tasks if r['primary_scale']=='FLAME' and
                int(r['white_draws'])+int(r['massive_draws'])>0]
    assert smoke or len(eligible)==380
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


def weak(tasks,out,catalog,workers,smoke):
    from .weak_singles import evaluate
    from .catalog import write
    dest = out/'smoke/weak_singles' if smoke else out/'weak_singles'
    dest.mkdir(exist_ok=True,parents=True)
    stars = {r['source_id']:r for r in tasks if r['no_astro_two_body']=='True'
             and float(r['period_days'])>=50. and r['primary_scale']=='FLAME'}
    assert smoke or len(stars)==188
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


def run(stage,workers,smoke,watch):
    from .edge_context import paths
    paths()
    from .edge_audit import activate
    activate()
    from . import OUT, CAT
    from .roster import records
    tasks = list(records(CAT/'targets.csv'))
    assert len(tasks)==len({r['source_id'] for r in tasks})==380
    assert all(r['sample']=='edge' for r in tasks)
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

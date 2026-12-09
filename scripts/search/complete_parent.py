"""Resume the full remaining dwarf/subgiant compact-companion parent sample.

Keep the frozen pilot, prior assessment ledger, and original selection intact.
Search completion and scientific candidate vetting are reported separately.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from scripts.common.archive import ROOT
from scripts.search.expand_compact import OUT as PARENT, SAMPLES, read, dump
from scripts.common.pulse_search import write_csv

BATCH = 'compact_remaining_20261210'
OUT = ROOT/'results'/BATCH


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ['targets','queries','products','sectors','plots']:
        (OUT/name).mkdir(exist_ok=True)
    prior = OUT/'prior_assessed_status.csv'
    if not prior.exists():
        prior.write_bytes((ROOT/'results/all_assessed_status.csv').read_bytes())
    assessed = {r['source_id'] for r in read(prior)}
    parent = read(PARENT/'ranked_ms_sources.csv')
    rows = [r for r in parent if r['source_id'] not in assessed]
    assert len(rows) == len({r['source_id'] for r in rows}) == 10568
    assert {r['source_id'] for r in rows} == {r['source_id'] for r in read(PARENT/'remaining_ms_sources.csv')}
    assert all(float(r['primary_logg']) >= 3.5 for r in rows)
    missing = [r['orbit_key'] for r in rows if not (SAMPLES/(r['orbit_key']+'.npz')).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} frozen orbital samples; first: {missing[0]}')
    target_path = OUT/'targets.csv'
    if target_path.exists():
        assert read(target_path) == rows, 'The fixed target list changed'
    else:
        write_csv(target_path, rows)
    selection = dict(batch=BATCH, targets=len(rows), classes=dict(Counter(r['lens_hypothesis'] for r in rows)),
        scope='All previously unassessed sources in the frozen logg >= 3.5 parent; no additional ranking or target-count cut.',
        parent_selection=str((PARENT/'selection.json').relative_to(ROOT)),
        parent_ranking_sha256=sha(PARENT/'ranked_ms_sources.csv'),
        prior_assessed_count=len(assessed), prior_ledger_sha256=sha(prior), targets_sha256=sha(target_path),
        orbit_sample_directory=str(SAMPLES.relative_to(ROOT)), missing_orbit_samples=0,
        search_policy='Existing single-pulse search for P >= 10 days, plus repeated-positive search for P < 50 days; all usable supplied and TESScut sectors, without a predicted-window cut.',
        classification_policy='Mass labels are hypotheses. Triggers require subsequent light-curve/image vetting. Archive failures are unresolved, not nondetections.')
    dump(OUT/'selection.json', selection)
    return rows


def state(rows):
    completed = []; pending = []; failures = []
    for row in rows:
        path=OUT/'targets'/(row['source_id']+'.json')
        result=json.loads(path.read_text()) if path.exists() else None
        if result and result.get('complete'):
            completed.append(result)
        else:
            pending.append(row)
            if result:
                failures.append(result)
    report=dict(batch=BATCH, updated_utc=datetime.now(timezone.utc).isoformat(), targets=len(rows),
        search_resolved=len(completed), targets_with_photometry=sum(r.get('searched_sectors',0)>0 for r in completed),
        targets_without_photometry=sum(r.get('searched_sectors',0)==0 for r in completed),
        pending_targets=len(pending), attempted_unresolved=len(failures),
        searched_target_sectors=sum(r.get('searched_sectors',0) for r in completed),
        requested_target_sectors=sum(r.get('requested_sectors',0) for r in completed),
        single_triggers=sum(r.get('positive_single_triggers',0) for r in completed),
        periodic_triggers=sum(r.get('periodic_result') is not None and r['periodic_result']['formal_depth_snr']>=6 for r in completed),
        search_complete=not pending, vetting_complete=False,
        note='Counts include resolved targets only. Sector checkpoints for in-progress targets remain available; triggers are not confirmed candidates.')
    dump(OUT/'progress.json',report)
    return pending, completed, failures, report


def run(workers, limit, passes):
    rows=prepare()
    os.environ['GAIA_TESS_BATCH']=BATCH
    from scripts.search.search_compact import run_target
    lock=(OUT/'run.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=['scripts/search/complete_parent.py','scripts/search/search_compact.py','scripts/search/fetch_tess.py',
             'scripts/search/expand_coverage.py','scripts/search/download_lcs.py','scripts/search/ffi_remaining.py',
             'scripts/common/archive.py','scripts/common/pulse_search.py']
    receipt=OUT/'run_manifest.json'
    hashes={p:sha(ROOT/p) for p in sources}
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous['source_sha256'] != hashes:
            raise RuntimeError('Search source changed since this batch started; review cache compatibility explicitly')
    else:
        dump(receipt,dict(started_utc=datetime.now(timezone.utc).isoformat(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                         source_sha256=hashes,targets_sha256=sha(OUT/'targets.csv'),workers=workers))
    for attempt in range(passes):
        pending,_,_,report=state(rows)
        print('PROGRESS',json.dumps(report),flush=True)
        if not pending:
            break
        todo=iter(pending[:limit] if limit else pending)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            active={}
            def submit():
                row=next(todo,None)
                if row is not None:
                    active[pool.submit(run_target,row)]=row
            for _ in range(2*workers):
                submit()
            done_count=0;last_report=time.monotonic()
            while active:
                finished,_=wait(active,timeout=30,return_when=FIRST_COMPLETED)
                for future in finished:
                    row=active.pop(future)
                    try:
                        result=future.result()
                    except Exception as exc:
                        result=dict(source_id=row['source_id'],complete=False,error=repr(exc),stage='worker')
                        dump(OUT/'targets'/(row['source_id']+'.json'),result)
                    done_count+=1
                    if not result.get('complete'):
                        print('UNRESOLVED',row['source_id'],str(result.get('error',result.get('failures',[])))[:600],flush=True)
                    submit()
                if time.monotonic()-last_report>=60 or not active:
                    _,_,_,report=state(rows)
                    print('PROGRESS',json.dumps(report),flush=True)
                    last_report=time.monotonic()
        if limit:
            break
        if attempt+1<passes:
            time.sleep(30)
    pending,completed,failures,report=state(rows)
    dump(OUT/'run_results.json',completed+failures)
    dump(OUT/'unresolved_targets.json',failures)
    write_csv(OUT/'tess_matches.csv',[r['match'] for r in completed+failures if 'match' in r])
    write_csv(OUT/'periodic_triggers.csv',[r['periodic_result'] for r in completed if r.get('periodic_result') and r['periodic_result']['formal_depth_snr']>=6])
    print('SEARCH STATUS',json.dumps(report),flush=True)
    return bool(pending)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','run','status'])
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--limit',type=int,default=0,help='Optional initial validation subset; zero means the entire remaining sample.')
    parser.add_argument('--passes',type=int,default=3)
    args=parser.parse_args()
    if args.stage=='prepare':
        rows=prepare();print(json.dumps(json.loads((OUT/'selection.json').read_text()),indent=2))
    elif args.stage=='status':
        print(json.dumps(state(read(OUT/'targets.csv'))[-1],indent=2))
    else:
        raise SystemExit(run(args.workers,args.limit,args.passes))


if __name__=='__main__':
    main()

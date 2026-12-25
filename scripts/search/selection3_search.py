"""Prepare and resume the complete Selection 3 TESS search, without publishing."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from scripts.common.archive import ROOT
from scripts.search.expand_compact import read, dump
from scripts.common.pulse_search import write_csv

BATCH = 'selection3_search_20261212'
OUT = ROOT/'results'/BATCH
PARENT = ROOT/'results/selection3_edgeon_20261212'
SAMPLES = ROOT/'data/selection3_orbit_samples_20261212'
SOURCE = PARENT/'new_sources.csv'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(n=4096):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'prepare.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return prepare_locked(n)


def prepare_locked(n):
    from scripts.search.selection3_orbits import build_target
    model_path = ROOT/'scripts/search/selection3_orbits.py'
    signature = dict(input_sha256=sha(SOURCE), model_sha256=sha(model_path),
                     prepare_sha256=sha(__file__), draws=n)
    marker = OUT/'selection.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        assert previous['signature'] == signature, 'Frozen preparation changed; review before overwriting.'
        assert sha(OUT/'targets.csv') == previous['targets_sha256']
        rows = read(OUT/'targets.csv')
        assert sha(OUT/'reference_epochs.json') == previous['reference_epoch_record_sha256']
        assert sha(OUT/'sample_hashes.json') == previous['sample_manifest_sha256']
        sample_hashes = json.loads((OUT/'sample_hashes.json').read_text())
        assert all(sha(ROOT/r['orbit_sample_path']) == sample_hashes[r['orbit_key']] for r in rows)
        return rows
    for name in ['targets','sectors','queries','products','plots','orbit_diagnostics']:
        (OUT/name).mkdir(parents=True,exist_ok=True)
    SAMPLES.mkdir(parents=True,exist_ok=True)
    parent=read(SOURCE)
    assert len(parent)==len({r['source_id'] for r in parent})==2122
    epochs=json.loads((OUT/'reference_epochs.json').read_text())
    rows=[];sample_hashes={};errors=[]
    for index,original in enumerate(parent,1):
        row=dict(original)
        values=epochs['values'].get(row['source_id'])
        assert values==['2017.5'], 'Missing or ambiguous verified reference epoch'
        row['ref_epoch']=float(values[0])
        try:
            fields,sample,diagnostics=build_target(row,n=n)
        except Exception as exc:
            errors.append(dict(source_id=row['source_id'],error=repr(exc)))
            continue
        key=row['source_id']+'_selection3'
        path=SAMPLES/(key+'.npz')
        np.savez_compressed(path,**sample)
        target={**fields, 'source_id':row['source_id'], 'orbit_key':key,
                'orbit_sample_path':str(path.relative_to(ROOT)),
                'astrometric_solution_type':row['astro_solution_type'],
                'eccentricity_difference_sigma':row['eccentricity_difference_sigma']}
        assert np.isfinite(float(target['duration_days'])) and float(target['duration_days'])>0
        assert len(sample['period']) and all(len(sample[k])==len(sample['period']) for k in ['t0','usable','duration'])
        rows.append(target);sample_hashes[key]=sha(path)
        dump(OUT/'orbit_diagnostics'/(row['source_id']+'.json'),diagnostics)
        if index%100==0: print('PREPARE',index,'/',len(parent),'errors',len(errors),flush=True)
    dump(OUT/'preparation_errors.json',errors)
    if errors:
        raise RuntimeError(f'{len(errors)} orbital preparations failed; no source will be silently omitted.')
    assert len(rows)==len(parent)
    rows.sort(key=lambda r:(-float(r.get('preliminary_score',0)),int(r['source_id'])))
    write_csv(OUT/'targets.csv',rows)
    dump(OUT/'sample_hashes.json',sample_hashes)
    selection=dict(batch=BATCH,signature=signature,targets=len(rows),
        targets_sha256=sha(OUT/'targets.csv'),sample_manifest_sha256=sha(OUT/'sample_hashes.json'),
        reference_epoch_record_sha256=sha(OUT/'reference_epochs.json'),
        selected_parent_summary_sha256=sha(PARENT/'summary.json'),
        sample_directory=str(SAMPLES.relative_to(ROOT)),
        zero_usable_sources=sum(float(r['transit_positive_fraction'])==0 for r in rows),
        short_period_sources=sum(float(r['period_days'])<50 for r in rows),
        scope='All 2122 newly selected sources retained; no mass, transit-draw, or predicted-window veto.',
        search_policy='All usable supplied and TESScut sectors; blind positive singles for P>=10 d and repeated-positive search for P<50 d.',
        physical_scope='Approximate catalogue-Gaussian geometry and compact-lens hypotheses for search diagnostics, not companion identification.',
        publishing='Local only; no commit or push requested.')
    dump(marker,selection)
    return rows


def state(rows):
    results={}
    for row in rows:
        path=OUT/'targets'/(row['source_id']+'.json')
        if path.exists():results[row['source_id']]=json.loads(path.read_text())
    complete=[r for r in results.values() if r.get('complete')]
    partial=[r for r in results.values() if not r.get('complete')]
    pending=[r for r in rows if not results.get(r['source_id'],{}).get('complete')]
    sector_records=[]
    for path in (OUT/'sectors').glob('*.json'):
        sector_records.append(json.loads(path.read_text()))
    successful=[r for r in sector_records if r.get('complete')]
    report=dict(batch=BATCH,updated_utc=datetime.now(timezone.utc).isoformat(),targets=len(rows),
        resolved_targets=len(complete),pending_targets=len(pending),attempted_unresolved=len(partial),
        resolved_with_photometry=sum(r.get('searched_sectors',0)>0 for r in complete),
        resolved_without_photometry=sum(r.get('searched_sectors',0)==0 for r in complete),
        searched_target_sectors=len(successful),
        single_triggers=sum(e['score']>=6 for r in successful for e in r['events']),
        periodic_triggers=sum(bool(r.get('periodic_result')) and r['periodic_result']['formal_depth_snr']>=6 for r in results.values()),
        capped_periodic_grids=sum(bool(r.get('periodic_result')) and r['periodic_result'].get('period_grid_capped',False) for r in results.values()),
        search_complete=not pending,vetting_complete=False,
        note='Sector counts include in-progress targets; triggers are unvetted. Missing data are not nondetections.')
    dump(OUT/'progress.json',report)
    return pending,list(results.values()),report


def search_one(row):
    os.environ['GAIA_TESS_BATCH']=BATCH
    from scripts.search.search_compact import run_target
    return run_target(row)


def run(workers,limit,passes,smoke):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'run.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=prepare()
    os.environ['GAIA_TESS_BATCH']=BATCH
    paths=['scripts/search/selection3_search.py','scripts/search/selection3_orbits.py',
           'scripts/search/search_compact.py','scripts/search/fetch_tess.py','scripts/search/expand_coverage.py',
           'scripts/search/download_lcs.py','scripts/search/ffi_remaining.py',
           'scripts/common/archive.py','scripts/common/pulse_search.py']
    hashes={p:sha(ROOT/p) for p in paths}
    receipt=OUT/'run_manifest.json'
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        assert previous['source_sha256']==hashes,'Runtime implementation changed; review checkpoint compatibility.'
        assert previous['selection_sha256']==sha(OUT/'selection.json'),'Frozen target selection changed.'
    else:
        dump(receipt,dict(started_utc=datetime.now(timezone.utc).isoformat(),source_sha256=hashes,
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            selection_sha256=sha(OUT/'selection.json'),workers=workers))
    for attempt in range(passes):
        pending,_,report=state(rows)
        if not pending:break
        chosen=pending
        if smoke:
            selected={}
            for predicate in [lambda r:float(r['period_days'])<50,
                              lambda r:float(r['period_days'])>=50,
                              lambda r:float(r['transit_positive_fraction'])==0]:
                for row in pending:
                    if predicate(row):selected[row['source_id']]=row;break
            chosen=list(selected.values())
        elif limit:chosen=pending[:limit]
        todo=iter(chosen)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            active={}
            def submit():
                row=next(todo,None)
                if row is not None:active[pool.submit(search_one,row)]=row
            for _ in range(2*workers):submit()
            last_report=time.monotonic()
            while active:
                finished,_=wait(active,timeout=20,return_when=FIRST_COMPLETED)
                for future in finished:
                    row=active.pop(future)
                    try:result=future.result()
                    except Exception as exc:
                        result=dict(source_id=row['source_id'],complete=False,error=repr(exc),stage='worker')
                        dump(OUT/'targets'/(row['source_id']+'.json'),result)
                    if not result.get('complete'):
                        print('UNRESOLVED',row['source_id'],str(result.get('error',result.get('failures',[])))[:500],flush=True)
                    submit()
                if time.monotonic()-last_report>=60 or not active:
                    print('PROGRESS',json.dumps(state(rows)[-1]),flush=True)
                    last_report=time.monotonic()
        if smoke or limit:break
        if attempt+1<passes:time.sleep(20)
    pending,results,report=state(rows)
    dump(OUT/'run_results.json',results)
    write_csv(OUT/'tess_matches.csv',[r['match'] for r in results if 'match' in r])
    write_csv(OUT/'periodic_triggers.csv',[r['periodic_result'] for r in results if r.get('periodic_result') and r['periodic_result']['formal_depth_snr']>=6])
    dump(OUT/'unresolved_targets.json',[r for r in results if not r.get('complete')])
    print('SEARCH STATUS',json.dumps(report),flush=True)
    return bool(pending)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','run','status'])
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--passes',type=int,default=3)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.stage=='prepare':
        prepare();print((OUT/'selection.json').read_text())
    elif args.stage=='status':print(json.dumps(state(read(OUT/'targets.csv'))[-1],indent=2))
    else:raise SystemExit(run(args.workers,args.limit,args.passes,args.smoke))


if __name__=='__main__':main()

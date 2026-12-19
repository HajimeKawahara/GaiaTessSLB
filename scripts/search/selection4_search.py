"""Resume the full Selection 4 TESS survey from per-source and per-sector records."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import time
import subprocess

from scripts.search.selection4_parent import ROOT, OUT, BATCH, sha, read, dump, write_csv
os.environ['GAIA_TESS_BATCH']=BATCH
from scripts.search import search_compact

assert OUT==search_compact.OUT


def now():
    return datetime.now(timezone.utc).isoformat()


def search(row):
    sid=row['source_id']
    try:
        if sha(ROOT/row['orbit_sample_path'])!=row['sample_sha256']:
            raise ValueError('Invalid orbital sample checksum')
        return search_compact.run_target(row)
    except Exception as error:
        failure=dict(source_id=sid,complete=False,stage='target',error=repr(error))
        dump(OUT/'targets'/(sid+'.json'),failure)
        return failure


def periodic(result):
    return (result.get('periodic_result') or {}).get('formal_depth_snr',0)>=6


def progress(rows,results,attempt,stage):
    complete=[t for t in results.values() if t.get('complete')]
    active=[t for t in results.values() if t.get('searched_sectors')]
    status=dict(updated_utc=now(),batch=BATCH,stage=stage,attempt=attempt,
        targets=len(rows),attempted=len(results),resolved_targets=len(complete),
        pending_targets=len(rows)-len(complete),attempted_unresolved=len(results)-len(complete),
        resolved_with_photometry=sum(bool(r.get('searched_sectors')) for r in complete),
        resolved_without_photometry=sum(not r.get('searched_sectors') for r in complete),
        searched_target_sectors=sum(r['searched_sectors'] for r in active),
        unavailable_target_sectors=sum(len(r.get('unusable_sectors',[])) for r in results.values()),
        single_triggers=sum(r['positive_single_triggers'] for r in active),
        periodic_triggers=sum(periodic(r) for r in active),
        capped_periodic_grids=sum(bool((r.get('periodic_result') or {}).get('period_grid_capped')) for r in active),
        search_complete=len(rows)==len(complete),vetting_complete=False,
        scope='Counts use target checkpoints. Unresolved queries and missing sectors are not nondetections.')
    dump(OUT/'progress.json',status)
    print('PROGRESS',json.dumps(status),flush=True)
    return status


def run(workers,passes,limit):
    lock=(OUT/'run.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    selection=json.loads((OUT/'selection.json').read_text())
    assert sha(OUT/'targets.csv')==selection['targets_sha256']
    rows=read(OUT/'targets.csv')
    assert len(rows)==selection['targets']==len({r['source_id'] for r in rows})
    sources=[Path(__file__).resolve(),*[ROOT/'scripts/search'/(s+'.py') for s in
        ['search_compact','fetch_tess','expand_coverage','ffi_remaining','download_lcs']],
        ROOT/'scripts/common/archive.py',ROOT/'scripts/common/pulse_search.py']
    signature={str(p.relative_to(ROOT)):sha(p) for p in sources+[OUT/'selection.json']}
    record=OUT/'run_manifest.json'
    if record.exists():
        assert json.loads(record.read_text())['signature']==signature
    else:
        dump(record,dict(signature=signature,started_utc=now(),workers=workers,
             commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    results={p.stem:json.loads(p.read_text()) for p in (OUT/'targets').glob('*.json')}
    assert set(results).issubset({r['source_id'] for r in rows})
    progress(rows,results,0,'start')
    for attempt in range(1,passes+1):
        todo=[r for r in rows if not results.get(r['source_id'],{}).get('complete')]
        if not todo:break
        if limit:
            scan=[]
            for lo,hi in [(0,10),(10,50),(50,1000)]:
                scan.extend([r for r in todo if lo<=float(r['period_days'])<hi][:limit])
            todo=scan
        iterator=iter(todo)
        pool_size=workers if attempt==1 else min(workers,5)
        with ProcessPoolExecutor(pool_size) as pool:
            jobs={}
            def next_job():
                row=next(iterator,None)
                if row:jobs[pool.submit(search,row)]=row['source_id']
            for _ in range(2*pool_size):next_job()
            stamp=time.monotonic()
            while jobs:
                ready,_=wait(jobs,timeout=20,return_when=FIRST_COMPLETED)
                for future in ready:
                    sid=jobs.pop(future)
                    r=future.result()
                    assert sid==r['source_id']
                    results[sid]=r
                    if not r.get('complete'):
                        print('UNRESOLVED',sid,str(r.get('error',r.get('failures')))[:300],flush=True)
                    next_job()
                if time.monotonic()-stamp>=90 or not jobs:
                    status=progress(rows,results,attempt,'search')
                    stamp=time.monotonic()
        if limit or not status['pending_targets']:break
        if attempt<passes:time.sleep(min(900,60*attempt))
    write_csv(OUT/'tess_matches.csv',[t['match'] for t in results.values() if t.get('match')])
    write_csv(OUT/'periodic_triggers.csv',[t['periodic_result'] for t in results.values() if periodic(t)])
    dump(OUT/'unresolved_targets.json',[r for r in results.values() if not r.get('complete')])
    progress(rows,results,attempt,'test' if limit else 'search_passes_finished')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=8)
    cli.add_argument('--passes',type=int,default=5)
    cli.add_argument('--test-per-band',type=int,default=0)
    args=cli.parse_args()
    run(args.workers,args.passes,args.test_per_band)

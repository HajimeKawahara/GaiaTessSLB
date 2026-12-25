"""Run all OpenOrbit targets in isolated directories with the S1–5 TESS archive clients."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np

from . import BATCH, ROOT, OUT, CONTROL, SAMPLES, dump, load, sha
from . import fast

os.environ['GAIA_TESS_BATCH'] = BATCH
from scripts.common import archive, pulse_search
from scripts.search import search_compact as sc
from scripts.search.selection3_review import write_table
from scripts.search.fetch_tess import inspect as original_lookup
from scripts.search.ffi_remaining import extract_cutout as original_extract
from scripts.search.search_compact import periodic_search, get_cutout as original_cutout
from scripts.search.expand_compact import read

WORK = OUT / 'processed'
if sc.OUT != OUT:
    raise RuntimeError("Use a fresh process for the Selection 6 survey")

NOMATCH = ('No unambiguous TIC match after epoch correction',
           'Ambiguous TIC position match after epoch correction')
UNAVAILABLE = 'TESScut unavailable for this target and sector: '


def lookup(row,sample_path):
    try:
        match,products=original_lookup(row,sample_path)
    except ValueError as exc:
        if str(exc) not in NOMATCH:
            raise
        return dict(row,tic_id='',tic_match=str(exc)+'. Gaia-coordinate aperture only.'),[]
    if float(match['tic_epoch_separation_arcsec']) > 1.:
        # Do not use a distant target even if a legacy TIC Gaia number matches.
        return dict(row,tic_id='',tic_match='Epoch separation above 1 arcsec. Gaia-coordinate aperture only.'),[]
    match['supplied_sector_numbers']=' '.join(str(p['sector']) for p in sorted(products,key=lambda p:p['sector']))
    return match,products


def supplied(product,requested):
    data,meta=pulse_search.prepare_spoc(product,requested)
    scatter=pulse_search.robust_sigma(np.diff(data['flux']))/np.sqrt(2)
    if (len(data['time'])<50 or not np.isfinite(scatter) or scatter<5.e-6
            or np.any(np.diff(data['time'])<0)):
        raise ValueError('Recheck sparse, invalid or anomalously quiet product with TESScut')
    return data,meta


def cutout(row,sector):
    # Unmatched Gaia positions must not share the same ZIP name.
    if not row['tic_id']:
        row=dict(row,tic_id='unmatched_gaia'+row['source_id'])
    try:
        return original_cutout(row,sector)
    except ValueError as exc:
        if str(exc)=='TESScut response is not a ZIP archive':
            path=sc.RAW/'tesscut'/f"tic{row['tic_id']}_s{sector:04d}.zip"
            try:
                response=load(path)
            except (OSError,ValueError):
                response={}
            if response==dict(results=[],msg='No FFIs found for input target. Cutout not performed.'):
                raise ValueError(UNAVAILABLE+response['msg']) from exc
        raise


def extract(path,ra,dec,requested):
    data,meta=original_extract(path,ra,dec,requested)
    if len(data['time'])<50:
        raise ValueError(UNAVAILABLE+'Fewer than 50 usable photometric samples')
    if (not np.isfinite(data['flux']).all() or np.any(np.diff(data['time'])<0)
            or not pulse_search.robust_sigma(np.diff(data['flux']))>0):
        raise ValueError(UNAVAILABLE+'Unusable time or flux series')
    return data,meta


def periodic(t,y,p,err,width,cadence):
    """Refine over the entire +/-3 sigma interval when the original grid saturates."""
    first=periodic_search(t,y,p,err,width,cadence)
    if not first or not first['period_grid_capped']:
        return first
    # Partition as in Selection 5. Keep the original (uncapped) grid spacing.
    effective = width
    n=max(2,int(np.ceil(24*err*max(np.ptp(t),p+3*err)/(effective*(p-3*err)*480))))
    bounds=np.linspace(p-3*err,p+3*err,n+1)
    curves=[periodic_search(t,y,(a+b)/2,(b-a)/6,width,cadence)
            for a,b in zip(bounds,bounds[1:])]
    if any(x['period_grid_capped'] for x in curves):
        raise ArithmeticError('Incomplete BLS period grid')
    best=max([first]+curves,key=lambda x:x['formal_depth_snr'])
    return dict(best, period_grid_capped=False, initial_grid_capped=True,
                initial_snr=first['formal_depth_snr'], period_search_half_width_days=3*err,
                grid_minimum_duration_days=effective,grid_segments=n,
                period_grid_points=sum(x['period_grid_points'] for x in curves)+first['period_grid_points'])


def patient(url, output, form=None, max_time=45):
    if 'mast.stsci.edu/api/v0/invoke' in url:
        max_time=max(120,max_time)
    return archive_http(url,output,form,max_time)


archive_http=archive.http


def setup():
    archive.http=patient
    sc.PROCESSED = WORK
    sc.inspect = lookup
    sc.get_cutout = cutout
    sc.extract_cutout = extract
    sc.prepare_spoc = supplied
    sc.search = fast.search
    sc.periodic_search = periodic


def one(row):
    sid=row['source_id']
    assert sha(ROOT/row['orbit_sample_path'])==row['sample_sha256']
    try:
        t=sc.run_target(row)
    except Exception as exc:
        t=dict(source_id=sid,complete=False,stage='source',error=repr(exc))
        dump(OUT/'targets'/(sid+'.json'),t)
    if not t.get('complete'):
        print('UNRESOLVED',sid,str(t.get('error',t.get('failures')))[:260],flush=True)
    return brief(t)


def brief(t):
    p=t.get('periodic_result') or {}
    return dict(source_id=t['source_id'],complete=t['complete'],tic_id=t.get('match',{}).get('tic_id',''),
                requested=t.get('requested_sectors'),searched=t.get('searched_sectors',0),
                unavailable=len(t.get('unusable_sectors',[])),singles=t.get('positive_single_triggers',0),
                periodic=int(p.get('formal_depth_snr',0)>=6),grid_refined=bool(p.get('initial_grid_capped')),
                periodic_evaluated=bool(p),periodic_snr=p.get('formal_depth_snr'))


def now():
    return datetime.now(timezone.utc).isoformat()


def progress(rows,results,stage,attempt):
    values=list(results.values())
    complete=sum(r['complete'] for r in values)
    stats=dict(updated=now(),stage=stage,attempt=attempt,targets=len(rows),
               resolved=complete,pending=len(rows)-complete,errors=len(values)-complete,
               new_resolved=sum(r['complete'] and rows[r['source_id']]['prior']=='0' for r in values),
               searched_sources=sum(r['searched']>0 for r in values),
               sectors=sum(r['searched'] for r in values),unavailable=sum(r['unavailable'] for r in values),
               singles=sum(r['singles'] for r in values),periodic=sum(r['periodic'] for r in values),
               refined=sum(r['grid_refined'] for r in values))
    dump(OUT/'progress.json',stats)
    print('STATUS',json.dumps(stats),flush=True)


def queue(todo):
    # Respect the independent pilot cache writer. Process ready candidates
    # before fresh long-period targets, then already investigated objects.
    cached = {p.stem for p in (OUT/'pilot/prefetch').glob('*.json')}
    pilot = {r['source_id'] for r in read(OUT/'pilot/stars.csv') if not r['control_tic']}
    def order(r):
        sid=r['source_id']
        if r['control_tic']:
            return 0
        if sid in cached:
            return 1
        if sid in pilot:
            return 5
        if r['prior']=='0':
            return 2 if r['nss_astro']=='False' else 3
        return 4
    return sorted(todo,key=order)


def run(workers,passes,limit):
    lock=(OUT/'run.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for folder in [WORK,OUT/'targets',OUT/'sectors',OUT/'screen/targets',OUT/'checks']:
        folder.mkdir(parents=True,exist_ok=True)
    marker=OUT/'run_manifest.json'
    files=[Path(__file__),Path(fast.__file__),Path(fast.__file__).with_name('local_snr.cpp'),
           OUT/'local_snr.so',OUT/'selection.json',OUT/'targets.csv',Path(sc.__file__),
           Path(pulse_search.__file__),Path(archive.__file__)]
    signatures={str(f.relative_to(ROOT)):sha(f) for f in files}
    if marker.exists():
        assert load(marker)['files']==signatures
    else:
        dump(marker,dict(start=now(),files=signatures,workers=workers))
    rows={r['source_id']:r for r in read(OUT/'targets.csv')}
    info=load(OUT/'selection.json')
    assert info['targets']==len(rows) and info['targets_sha256']==sha(OUT/'targets.csv')
    results={p.stem:brief(load(p)) for p in (OUT/'targets').glob('*.json')}
    assert results.keys()<=rows.keys()
    progress(rows,results,'start',0)
    for attempt in range(1,passes+1):
        todo=queue([r for sid,r in rows.items() if not results.get(sid,{}).get('complete')])
        if not todo:
            break
        if limit:
            todo=todo[:limit]
        it=iter(todo)
        size=workers if attempt==1 else min(6,workers)
        with ProcessPoolExecutor(size,initializer=setup) as pool:
            jobs={}
            def submit():
                r=next(it,None)
                if r:
                    jobs[pool.submit(one,r)]=r['source_id']
            for _ in range(size*2):
                submit()
            start=time.monotonic()
            while jobs:
                done,_=wait(jobs,timeout=30,return_when=FIRST_COMPLETED)
                for f in done:
                    sid=jobs.pop(f)
                    data=f.result()
                    assert data['source_id']==sid
                    results[sid]=data
                    submit()
                if not jobs or time.monotonic()-start>=60:
                    progress(rows,results,'search',attempt)
                    start=time.monotonic()
        if limit or all(r['complete'] for r in results.values()):
            break
        if attempt<passes:
            time.sleep(30*attempt)
    if limit:
        return
    assert rows.keys()==results.keys()
    ordered=[results[sid] for sid in rows]
    unresolved=[load(OUT/'targets'/(v['source_id']+'.json')) for v in ordered if not v['complete']]
    dump(OUT/'unresolved.json',unresolved)
    if unresolved:
        progress(rows,results,'needs_retry',attempt)
        raise RuntimeError('Retry incomplete targets before closing this trial')
    for x in ordered:
        assert x['searched']+x['unavailable']==x['requested']
        if int(x['source_id']) in CONTROL:
            assert x['tic_id']==CONTROL[int(x['source_id'])]
    write_table(OUT/'source_status.csv',ordered)
    write_table(OUT/'tess_matches.csv',[load(OUT/'targets'/(sid+'.json'))['match'] for sid in rows])
    progress(rows,results,'complete',attempt)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=18)
    cli.add_argument('--passes',type=int,default=3)
    cli.add_argument('--limit',type=int,default=0)
    run(**vars(cli.parse_args()))

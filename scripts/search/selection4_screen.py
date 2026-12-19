"""Incrementally run the same trigger tests as for Selection 3, with bounded memory."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

from scripts.search.selection4_parent import ROOT, BATCH, OUT, read, dump, sha
from scripts.search.selection3_review import process_target, write_table, THRESHOLDS
from scripts.common.pulse_search import PROCESSED

SCREEN=OUT/'screen'


def analyze(row):
    sid=row['source_id']
    path=OUT/'targets'/(sid+'.json')
    result=json.loads(path.read_text())
    match=result.get('match',{})
    basic=dict(source_id=sid,tic_id=match.get('tic_id'),complete=result['complete'],
        searched=result.get('searched_sectors',0),singles=result.get('positive_single_triggers',0),
        periodic=int((result.get('periodic_result') or {}).get('formal_depth_snr',0)>=6))
    if not basic['singles'] and not basic['periodic']:
        return basic,[]
    summary=SCREEN/'targets'/(sid+'.json')
    signature=sha(path)
    if summary.exists() and (old:=json.loads(summary.read_text()))['input_signature']==signature:
        data=old
    else:
        sectors=set(result['coverage']['footprint_sectors'])
        # Supplied products can include sectors outside the footprint query.
        if len(sectors)!=result['requested_sectors']:
            sectors={int(p.stem.split('_s')[-1]) for p in (OUT/'sectors').glob(sid+'_s*.json')}
        records=[json.loads((OUT/'sectors'/f'{sid}_s{k:04d}.json').read_text()) for k in sorted(sectors)]
        good=[r for r in records if r['complete']]
        assert len(good)==basic['searched']
        data=process_target(dict(row=row,sample_path=ROOT/row['orbit_sample_path'],signature=signature,
            result_snapshot=result,sector_snapshots=good,processed=PROCESSED))
        dump(summary,data)
    assert len(data['singles'])==basic['singles'] and int(data['periodic'] is not None)==basic['periodic']
    entries=[]
    for event in data['singles']+([data['periodic']] if data['periodic'] else []):
        raw=event['raw_local_fit'] or {}
        repeat=event['raw_repeat_summary']
        item={k:event.get(k) for k in ['source_id','tic_id','event_id','sector','gaia_period_days','center_btjd',
            'duration_days','amplitude_ppm','expected_amplitude_ppm','expected_duration_days',
            'all_orbit_contact_fraction','compact_contact_fraction','review_priority','repeat_priority',
            'rv_timing_priority','model_scale_priority','photometric_priority']}
        item.update(kind='single' if 'score' in event else 'periodic',
            score=event.get('score',event.get('formal_depth_snr')),period_days=event.get('period_days'),
            m2_min_msun=row['m2_min_msun'],local_snr=raw.get('local_snr'),local_ppm=raw.get('amplitude_ppm'),
            cycles=repeat['local_unique_cycles'],positive_fraction=repeat['positive_fit_fraction'],
            repeated_snr=repeat['local_formal_snr'],reduced_chi2=repeat['constant_amplitude_chi2_per_dof'],
            photometric_orbit=row['other_types'])
        entries.append(item)
    return basic,entries


def safe(row):
    try:return analyze(row)
    except Exception as e:return dict(source_id=row['source_id'],error=repr(e)),[]


def run(watch,workers):
    (SCREEN/'targets').mkdir(exist_ok=True,parents=True)
    lock=(SCREEN/'screen.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows={r['source_id']:r for r in read(OUT/'targets.csv')}
    models={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),
        ROOT/'scripts/search/selection3_review.py',ROOT/'scripts/common/pulse_search.py',OUT/'targets.csv']}
    marker=SCREEN/'manifest.json'
    if marker.exists():assert json.loads(marker.read_text())==models
    else:dump(marker,models)
    done={};entries=[];errors={}
    with ProcessPoolExecutor(workers) as pool:
        while True:
            progress=json.loads((OUT/'progress.json').read_text())
            final=progress['stage']=='search_passes_finished'
            todo=[]
            for p in (OUT/'targets').glob('*.json'):
                if p.stem in done:continue
                if final or json.loads(p.read_text())['complete']:todo.append(rows[p.stem])
            for row,events in pool.map(safe,todo,chunksize=4):
                sid=row['source_id']
                if 'error' in row:
                    errors[sid]=row['error']
                else:
                    errors.pop(sid,None)
                    done[sid]=row
                    entries.extend(events)
            if todo or final:
                entries.sort(key=lambda r:(r['review_priority']!='high',not r['repeat_priority'],
                    not r['rv_timing_priority'],-(r['local_snr'] or 0),r['event_id']))
                counts=Counter((r['kind'],r['review_priority']) for r in entries)
                stats=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),targets=len(rows),processed=len(done),
                    automated_diagnostics_complete=bool(final and len(done)==len(rows) and not errors),
                    full_photometry_execution=progress['search_complete'],errors=errors,thresholds=THRESHOLDS,
                    triggers=len(entries),singles=sum(x['singles'] for x in done.values()),periodic=sum(x['periodic'] for x in done.values()),
                    high_singles=counts['single','high'],high_periodic=counts['periodic','high'],
                    high_repeat_with_rv=sum(bool(r['review_priority']=='high' and r['repeat_priority'] and r['rv_timing_priority']) for r in entries),
                    scientific_vetting_complete=False,
                    scope='Formal triggers and review priorities only. A high score is not an SLB identification.')
                assert stats['triggers']==stats['singles']+stats['periodic']
                high=[r for r in entries if r['review_priority']=='high']
                write_table(SCREEN/'priority.csv',high)
                if final or not watch:
                    write_table(SCREEN/'triggers.csv',entries)
                    write_table(SCREEN/'coverage.csv',list(done.values()))
                dump(SCREEN/'summary.json',stats)
                print(stats['recorded_utc'],len(done),len(entries),'priority',len(high),'errors',len(errors),flush=True)
            if final or not watch:break
            time.sleep(300)
    if errors:raise RuntimeError('Review diagnostic failures in screen/summary.json')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    args=cli.parse_args()
    run(args.watch,args.workers)

"""Test other qualifying orbit and lens hypotheses without duplicating sources."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

from scripts.search.selection5_run import OUT, paths, survey
from scripts.search import selection4_screen as screen
from scripts.search.selection3_review import write_table
from scripts.search.selection4_supplement import selected

DEST = OUT/'alternatives'


def run_one(row):
    sid = row['source_id']
    key = row['orbit_key']
    assert paths.sha(paths.ROOT/row['orbit_sample_path']) == row['sample_sha256']
    base = DEST/key.split('_')[-1]
    survey.OUT = screen.OUT = base
    screen.SCREEN = base/'screen'
    screen.PROCESSED = survey.PROCESSED = base/'processed'
    for name in ['targets','sectors','screen/targets','processed']:
        (base/name).mkdir(exist_ok=True, parents=True)
    result = survey.run_target(row)
    basic, events = screen.analyze(row)
    basic.update(orbit_key=key, mode=row['mode'], period_days=row['period_days'],
                 grid_capped=bool((result.get('periodic_result') or {}).get('period_grid_capped')),
                 error=result.get('error') or result.get('failures') or '')
    if events:
        data = json.loads((screen.SCREEN/'targets'/(sid+'.json')).read_text())
        triggers = data['singles']+([data['periodic']] if data['periodic'] else [])
        supplement = {r['event_id'] for r in triggers if selected(r)}
        for r in events:
            r.update(orbit_key=key, mode=row['mode'], supplement=r['event_id'] in supplement)
    return basic, events


def run(watch):
    DEST.mkdir(exist_ok=True)
    targets = [r for r in paths.read(OUT/'hypotheses.csv') if r['primary']=='False']
    done = {}
    events = []
    with ProcessPoolExecutor(3) as pool:
        while True:
            final = json.loads((OUT/'progress.json').read_text())['stage']=='search_passes_finished'
            batch = []
            for row in targets:
                p = OUT/'targets'/(row['source_id']+'.json')
                if row['orbit_key'] in done or not p.exists():
                    continue
                if final or json.loads(p.read_text())['complete']:
                    batch.append(row)
            for basic, entries in pool.map(run_one, batch):
                done[basic['orbit_key']] = basic
                events.extend(entries)
            if batch or final:
                priority = [e for e in events if e['review_priority']=='high' or e['supplement']]
                write_table(DEST/'coverage.csv', list(done.values()))
                write_table(DEST/'triggers.csv', events)
                write_table(DEST/'priority.csv', priority)
                print('Alternatives',len(done),'of',len(targets),'triggers',len(events),
                      'review',len(priority),'incomplete',sum(not v['complete'] for v in done.values()),flush=True)
            if not watch or final:
                break
            time.sleep(900)
    if final:
        assert len(done)==len(targets)


if __name__=='__main__':
    run('--watch' in sys.argv)

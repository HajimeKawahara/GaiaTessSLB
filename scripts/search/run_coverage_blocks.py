"""Resume the coverage extension in short, non-overlapping worker batches."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from scripts.search.expand_coverage import OUT, dump


def pending(items):
    count = 0
    for item in items:
        for sector in item['missing_sectors']:
            resolved = False
            for suffix in ['', '_ffi']:
                path = OUT/'sectors'/f"{item['source_id']}_s{sector:04d}{suffix}.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    resolved |= row.get('complete', False) or any(s in row.get('error', '') for s in
                        ['outside the CCD science region', 'TESScut unavailable for this target and sector'])
            count += not resolved
    return count


def run_range(args):
    start, stop, items = args
    environment = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
        'GAIA_TESS_FFI_WORKERS': '8', 'GAIA_TESS_FFI_MAX_SECTORS': '64',
        'GAIA_TESS_FFI_START': str(start), 'GAIA_TESS_FFI_STOP': str(stop)}
    stalled = 0
    log = OUT/f'worker_blocks_{start}_{stop}.log'
    for block in range(200):
        before = pending(items)
        if not before:
            break
        with log.open('a') as stream:
            result = subprocess.run([sys.executable, '-u', '-m', 'scripts.search.expand_coverage', 'search'],
                                    env=environment, stdout=stream, stderr=subprocess.STDOUT)
        after = pending(items)
        stalled = stalled+1 if after >= before else 0
        state = {'start': start, 'stop': stop, 'block': block+1, 'remaining_sectors': after,
                 'last_exit_code': result.returncode, 'consecutive_stalled_blocks': stalled}
        dump(OUT/f'worker_progress_{start}_{stop}.json', state)
        print('COVERAGE BLOCK', state, flush=True)
        if stalled >= 3:
            break
    return {'start': start, 'stop': stop, 'remaining_sectors': pending(items)}


if __name__ == '__main__':
    rows = [r for r in json.loads((OUT/'coverage_audit.json').read_text())
            if r.get('complete') and r['missing_sectors']]
    weights = [pending([row]) for row in rows]
    midpoint = sum(weights)/2
    cumulative = 0;split = len(rows)
    for index, weight in enumerate(weights):
        cumulative += weight
        if cumulative >= midpoint:
            split = index+1;break
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(run_range, [(0, split, rows[:split]), (split, len(rows), rows[split:])]))
    dump(OUT/'worker_completion.json', result)
    print('COVERAGE WORKERS FINISHED', result, flush=True)
    sys.exit(int(any(r['remaining_sectors'] for r in result)))

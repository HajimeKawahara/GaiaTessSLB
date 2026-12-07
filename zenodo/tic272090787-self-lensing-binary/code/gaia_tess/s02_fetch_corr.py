"""Stage 2: fetch corr_vec (+ bit_index, C/H errors) for the best-ranked part of the pool.

Small throttled CSV queries (<= ~0.3 MB each) against the Gaia TAP mirror; resumable
(cache/<rel>_corr/chunk_XXXX.csv).  Usage: python s02_fetch_corr.py [N_TOP]
"""
import os, sys, time, csv, io
import numpy as np
import requests
from astropy.table import Table
import config as cfg

NTOP = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
CH = 250
RATE = (cfg.RATE_KBPS or 500) * 1000.0
pool = Table.read(cfg.out('pool.fits'))
pool = pool[pool['n_sectors'] > 0][:NTOP]
ids = np.asarray(pool['source_id'], np.int64)
d = cfg.out('corr'); os.makedirs(d, exist_ok=True)
done_f = os.path.join(d, 'have_ids.txt')
have = set(int(x) for x in open(done_f).read().split()) if os.path.exists(done_f) else set()
todo = [int(i) for i in ids if int(i) not in have]
print(f'pool top {NTOP}: {len(ids)} ids, {len(have)} cached, {len(todo)} to fetch', flush=True)
url = cfg.TAP_URL.rstrip('/') + '/sync'
cols = ('source_id, bit_index, c_thiele_innes_error, h_thiele_innes_error, center_of_mass_velocity_error, '
        'ra_error, dec_error, pmra_error, pmdec_error, astrometric_n_good_obs_al, efficiency, corr_vec')
k0 = len([f for f in os.listdir(d) if f.startswith('chunk_')])
tot = 0; tstart = time.time()
for k in range(0, len(todo), CH):
    chunk = todo[k:k + CH]
    q = f"SELECT {cols} FROM {cfg.TAP_SCHEMA}.nss_two_body_orbit WHERE source_id IN ({','.join(map(str, chunk))})"
    for attempt in range(4):
        try:
            t0 = time.time()
            r = requests.post(url, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=q), timeout=180)
            if r.status_code == 200 and r.text.startswith('source_id'):
                break
        except Exception as e:
            print('retry', str(e)[:80], flush=True)
        time.sleep(10)
    else:
        print('FAILED chunk', k, flush=True); continue
    fn = os.path.join(d, f'chunk_{k0 + k // CH:04d}.csv')
    open(fn, 'w').write(r.text)
    got = [int(row[0]) for row in csv.reader(io.StringIO(r.text)) if row and row[0].isdigit()]
    with open(done_f, 'a') as f:
        f.write('\n'.join(map(str, chunk)) + '\n')
    tot += len(r.content)
    # throttle: keep the average rate below RATE
    wait = len(r.content) / RATE - (time.time() - t0)
    print(f'chunk {k // CH}: {len(got)} rows, {len(r.content)/1e3:.0f} kB, sleeping {max(wait, 0):.1f} s', flush=True)
    if wait > 0:
        time.sleep(wait)
print(f'done: {tot/1e6:.1f} MB in {time.time()-tstart:.0f} s')

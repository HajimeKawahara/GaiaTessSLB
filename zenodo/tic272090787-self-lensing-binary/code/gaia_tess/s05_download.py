"""Stage 5: download QLP light curves for the top-ranked targets, in order of
(conjunction-weighted value) / (file size), throttled and resumable.

Usage: python -u s05_download.py [N_TOP] [--dry]
Bandwidth policy is taken from config (N_CONN, RATE_KBPS, MAX_FILE_MB, DOWNLOAD_BUDGET_MB).
"""
import os, sys, json, time, threading
import numpy as np
import requests
from concurrent.futures import ThreadPoolExecutor
from astropy.table import Table
import config as cfg, qlp

args = [a for a in sys.argv[1:] if not a.startswith('--')]
NTOP = int(args[0]) if args else cfg.N_TARGETS
DRY = '--dry' in sys.argv
rk = Table.read(cfg.out('ranked.fits'))[:NTOP]
ts = Table.read(cfg.out('tsec.fits'))
tic = json.load(open(cfg.out('tic.json')))
rank = {int(s): i for i, s in enumerate(rk['source_id'])}
jobs = []
nomatch = 0
for r in ts:
    sid = int(r['source_id'])
    if sid not in rank:
        continue
    m = tic.get(str(sid), {}).get('match')
    if not m:
        nomatch += 1
        continue
    dens = (float(r['v_sl']) + 0.02 * float(r['v_ecl']) + 1e-9 / (1 + rank[sid])) / float(r['size_kb'])
    jobs.append((dens, int(m['ID']), int(r['sector']), int(r['size_kb']), sid))
jobs.sort(key=lambda x: -x[0])
tot_est = sum(j[3] for j in jobs) / 1e3
have = sum(1 for j in jobs if os.path.exists(qlp.lc_path(j[1], j[2])) or os.path.exists(qlp.miss_path(j[1], j[2])))
print(f'top {NTOP}: {len(jobs)} (target, sector) pairs, est. {tot_est:.0f} MB total; {have} already resolved; '
      f'{nomatch} pairs without TIC match', flush=True)
if DRY:
    cum = np.cumsum([j[3] for j in jobs]) / 1e3
    v = np.cumsum([j[0] * j[3] for j in jobs])
    for mb in (250, 500, 1000, 1500, 2000, 3000, 5000):
        k = int(np.searchsorted(cum, mb))
        print(f'  first {mb} MB -> {k} files, {100*v[min(k, len(v)-1)]/v[-1]:.1f}% of value')
    sys.exit()

lock = threading.Lock()
stat = dict(ok=0, have=0, miss=0, err=0, big=0, bytes=0, t0=time.time())
local = threading.local()

def work(job):
    if stat['bytes'] / 1e6 > cfg.DOWNLOAD_BUDGET_MB:
        return
    if os.path.exists(os.path.join(cfg.BASE, 'STOP_DOWNLOAD')):
        return
    if not hasattr(local, 's'):
        local.s = requests.Session()
    st, nb = qlp.fetch(job[1], job[2], local.s)
    with lock:
        key = {'ok': 'ok', 'have': 'have', '404': 'miss', 'err': 'err', 'big': 'big'}[st]
        stat[key] += 1; stat['bytes'] += nb
        n = stat['ok'] + stat['miss'] + stat['err'] + stat['big']
        if st != 'have' and n % 25 == 0:
            el = time.time() - stat['t0']
            print(f"{time.strftime('%H:%M:%S')} ok={stat['ok']} 404={stat['miss']} err={stat['err']} big={stat['big']} "
                  f"have={stat['have']} {stat['bytes']/1e6:.0f} MB, {stat['bytes']/1e3/max(el,1):.0f} kB/s", flush=True)

with ThreadPoolExecutor(max_workers=cfg.N_CONN) as ex:
    list(ex.map(work, jobs))
print('finished:', {k: v for k, v in stat.items() if k != 't0'}, 'elapsed %.0f s' % (time.time() - stat['t0']), flush=True)

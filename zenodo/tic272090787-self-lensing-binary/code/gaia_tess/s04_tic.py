"""Stage 4: TIC cross-match of the best-ranked systems via small MAST cone queries.

Resumable (cache/<rel>_tic.json).  Usage: python -u s04_tic.py [N_TOP]
"""
import os, sys, json, time
import numpy as np
import requests
from concurrent.futures import ThreadPoolExecutor
from astropy.table import Table
import config as cfg

NTOP = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.N_TARGETS
rk = Table.read(cfg.out('ranked.fits'))[:NTOP]
cache_f = cfg.out('tic.json')
cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
KEEP = ['ID', 'ra', 'dec', 'Tmag', 'GAIA', 'GAIAmag', 'pmRA', 'pmDEC', 'Teff', 'rad', 'mass', 'logg', 'lumclass',
        'contratio', 'numcont', 'disposition', 'eclat', 'eclong', 'dstArcSec', 'Vmag', 'd']
ses = requests.Session()
EPOCH_DT = cfg.REF_EPOCH - 2000.0

def lookup(i):
    r = rk[i]
    sid = str(int(r['source_id']))
    if sid in cache:
        return sid, None
    cosd = np.cos(np.radians(float(r['dec'])))
    pmra = float(r['pmra']) if np.isfinite(r['pmra']) else 0.0
    pmde = float(r['pmdec']) if np.isfinite(r['pmdec']) else 0.0
    ra0 = float(r['ra']) - pmra * EPOCH_DT / 3.6e6 / cosd       # TIC positions are at epoch 2000
    de0 = float(r['dec']) - pmde * EPOCH_DT / 3.6e6
    req = {"service": "Mast.Catalogs.Tic.Cone", "params": {"ra": ra0, "dec": de0, "radius": 0.004},
           "format": "json", "pagesize": 50, "page": 1}
    for k in range(4):
        try:
            resp = ses.post("https://mast.stsci.edu/api/v0/invoke", data={"request": json.dumps(req)}, timeout=60)
            j = resp.json()
            if j.get('status') == 'COMPLETE':
                rows = [{k2: d.get(k2) for k2 in KEEP} for d in j.get('data', [])]
                time.sleep(0.15)
                return sid, dict(rows=rows, G=float(r['phot_g_mean_mag']), T_est=float(r['T_est']))
        except Exception:
            pass
        time.sleep(3 + 3 * k)
    return sid, 'ERR'

todo = [i for i in range(len(rk)) if str(int(rk['source_id'][i])) not in cache]
print(f'TIC lookups: {len(rk)} targets, {len(todo)} to do', flush=True)
t0 = time.time(); n = 0
with ThreadPoolExecutor(max_workers=min(2, cfg.N_CONN)) as ex:
    for sid, res in ex.map(lookup, todo):
        if res is None or res == 'ERR':
            continue
        # choose the TIC entry: same Gaia id if possible, else nearest with consistent magnitude
        best = None
        for d in res['rows']:
            if d.get('GAIA') and str(d['GAIA']) == sid:
                best = d; break
        if best is None:
            cands = [d for d in res['rows'] if d.get('Tmag') is not None and abs(d['Tmag'] - res['T_est']) < 1.0
                     and (d.get('dstArcSec') or 0) < 6.0]
            if cands:
                best = min(cands, key=lambda d: d.get('dstArcSec') or 0)
        cache[sid] = dict(match=best, n_in_cone=len(res['rows']),
                          neighbours=[dict(ID=d['ID'], Tmag=d['Tmag'], sep=d.get('dstArcSec')) for d in res['rows']
                                      if best is None or d['ID'] != best['ID']])
        n += 1
        if n % 50 == 0:
            json.dump(cache, open(cache_f, 'w'))
            print(n, 'done, %.0f s' % (time.time() - t0), flush=True)
json.dump(cache, open(cache_f, 'w'))
nm = sum(1 for s in rk['source_id'] if cache.get(str(int(s)), {}).get('match'))
print(f'matched {nm}/{len(rk)}', flush=True)

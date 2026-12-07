"""Stage 8: injection-recovery of self-lensing pulses (and dips) on the real light curves.

Every injection is a limb-darkened self-lensing pulse (Agol 2003 small-Einstein-radius limit) with
impact parameter b ~ U(0, 0.95) at a random time inside the sector; the full search and all
automated vetting cuts are rerun.  Three kinds per light curve:
  'sysA'/'sysB' : the pulse predicted for THAT system if its companion is dark (amplitude and
                  central-chord duration from the Gaia orbit, conjunction A or B),
  'grid'        : amplitude log-U(1e-4, 2e-2), duration log-U(2, 40 h)  (pulses),
  'dip'         : same grid, negative sign.
Output: cache/<rel>_inject.fits.   Usage: python -u s08_inject.py [N_TOP] [NPROC] [N_GRID] [N_SYS]
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
from astropy.table import Table
import config as cfg, qlp, vet

NTOP = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.N_TARGETS
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 6
N_GRID = int(sys.argv[3]) if len(sys.argv) > 3 else 16
N_SYS = int(sys.argv[4]) if len(sys.argv) > 4 else 8
N_DIP = 4


def one(job):
    sid, tic, sec, sysp = job
    rng = np.random.default_rng((sid % 2 ** 31) * 131 + sec)
    out = []
    try:
        pp = vet.load(qlp.lc_path(tic, sec))
        if pp is None:
            return out
        t1, t2 = float(pp['t'][0]), float(pp['t'][-1])
        todo = []
        for _ in range(N_GRID):
            todo.append(('grid', 10 ** rng.uniform(-4, np.log10(2e-2)), 10 ** rng.uniform(np.log10(2), np.log10(40)), 1.0))
        for _ in range(N_DIP):
            todo.append(('dip', 10 ** rng.uniform(-4, np.log10(2e-2)), 10 ** rng.uniform(np.log10(2), np.log10(40)), -1.0))
        for c in ('A', 'B'):
            amp, dur, w = sysp[c]
            if w > 0 and np.isfinite(amp) and np.isfinite(dur) and amp > 0:
                for _ in range(N_SYS):
                    todo.append(('sys' + c, amp, dur, 1.0))
        for kind, amp, dur, sgn in todo:
            b = rng.uniform(0, 0.95)
            t0 = rng.uniform(t1, t2)
            ev, mp = vet.process(pp, thresh=5.0, inject=(t0, dur, amp, b, sgn),
                                 only_near=(t0, max(0.5 * dur / 24.0, 0.15)))
            best_any = 0.0; best_ok = 0.0; flags = ''
            for e in ev:
                if e['sign'] * sgn < 0:
                    continue
                if e['snr'] > best_any:
                    best_any = e['snr']; flags = e['flags']
                if e['flags'] == 'ok' and e['snr'] > best_ok:
                    best_ok = e['snr']
            out.append((sid, tic, sec, kind, amp, dur, b, t0, best_any, best_ok, flags,
                        float(pp['tmag']) if pp['tmag'] is not None else np.nan))
    except Exception as ex:
        out.append((sid, tic, sec, 'error', 0, 0, 0, 0, 0, 0, str(ex)[:40], np.nan))
    return out


if __name__ == '__main__':
    rk = Table.read(cfg.out('ranked.fits'))[:NTOP]
    ts = Table.read(cfg.out('tsec.fits'))
    tic = json.load(open(cfg.out('tic.json')))
    info = {int(r['source_id']): dict(A=(float(r['ampA_sl']), float(r['durA0_h']), float(r['wA_sl'])),
                                      B=(float(r['ampB_sl']), float(r['durB0_h']), float(r['wB_sl']))) for r in rk}
    jobs = []
    for r in ts:
        sid = int(r['source_id'])
        m = tic.get(str(sid), {}).get('match') if sid in info else None
        if m and os.path.exists(qlp.lc_path(int(m['ID']), int(r['sector']))):
            jobs.append((sid, int(m['ID']), int(r['sector']), info[sid]))
    print(f'{len(jobs)} light curves, ~{len(jobs)*(N_GRID+N_DIP+N_SYS*1.5):.0f} injections', flush=True)
    t0 = time.time(); rows = []
    with Pool(NPROC) as pool:
        for k, res in enumerate(pool.imap_unordered(one, jobs, chunksize=4)):
            rows.extend(res)
            if (k + 1) % 300 == 0:
                print(k + 1, 'LCs, %d injections, %.0f s' % (len(rows), time.time() - t0), flush=True)
    T = Table(rows=rows, names=['source_id', 'tic', 'sector', 'kind', 'amp', 'dur_h', 'b', 't0', 'snr_any', 'snr_ok',
                                'flags', 'tmag'])
    T.write(cfg.out('inject.fits'), overwrite=True)
    print(f'{len(T)} injections in {time.time()-t0:.0f} s', flush=True)
    for kind in ('grid', 'dip', 'sysA', 'sysB'):
        m = T['kind'] == kind
        if m.sum():
            print(f'  {kind}: n={m.sum()}  recovered S/N>=7 (any / passing cuts): '
                  f'{(T["snr_any"][m] >= 7).mean():.3f} / {(T["snr_ok"][m] >= 7).mean():.3f}')

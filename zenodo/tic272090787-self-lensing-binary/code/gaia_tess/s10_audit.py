"""Stage 10: conjunction audit.

For every searched target and every light curve, ask what the Gaia orbit predicted and what TESS
saw: probability that conjunction A / B fell inside the light curve, the nominal predicted time
and its uncertainty, and the outcome inside the prediction window (vetted dips, vetted pulses,
plus a crude deep-dip scan that also catches eclipses truncated by data gaps).

Outputs: cache/<rel>_audit.fits  (one row per target x light curve x conjunction with q >= 0.05)
         cache/<rel>_targets.fits (one row per target: coverage, eclipses, pulses, class)
Usage: python -u s10_audit.py [N_TOP] [NPROC]
"""
import os, sys, json, time, collections
import numpy as np
from multiprocessing import Pool
from astropy.table import Table
import config as cfg, qlp, vet, gaia, orbits as ob

NTOP = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.N_TARGETS
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 6
SNR_DIP = 7.0
SNR_PULSE = 5.5


def deep_scan(pp, t1, t2):
    """Deepest 2-h bin (relative to the segment median) between t1 and t2. Returns (depth, time, sigma_bin)."""
    t, f, orb = pp['t'], pp['f'], pp['orbit']
    best = (0.0, np.nan, np.nan)
    for o in np.unique(orb):
        m = orb == o
        if m.sum() < 30:
            continue
        ts, fs = t[m], f[m]
        med = np.median(fs)
        nb = max(1, int(round((2.0 / 24.0) / pp['dt'])))
        k = len(fs) // nb
        if k < 5:
            continue
        tb = ts[:k * nb].reshape(k, nb).mean(1); fb = fs[:k * nb].reshape(k, nb).mean(1) - med
        sig = 1.4826 * np.median(np.abs(np.diff(fb))) / np.sqrt(2)
        w = (tb >= t1) & (tb <= t2)
        if w.any():
            i = np.argmin(np.where(w, fb, np.inf))
            if fb[i] < best[0]:
                best = (float(fb[i]), float(tb[i]), float(sig))
    return best


def one(job):
    sid, ticid, lcs, evs = job
    rows = []
    try:
        g, mc = gaia.system(sid, nsamp=1000, seed=3)
        is_sb1 = str(g['nss_solution_type']).strip() == 'AstroSpectroSB1'
        for (sec, tmin, tmax, noise) in lcs:
            pp = None
            for c in ('A', 'B'):
                q = ob.prob_conj_in_window(mc['t' + c], mc['P'], tmin, tmax)
                if q < 0.05:
                    continue
                P0 = mc['P'][0]; tc0 = mc['t' + c][0]
                n = np.round((0.5 * (tmin + tmax) - tc0) / P0)
                tpred = tc0 + n * P0
                o = gaia.conj_offsets(mc, tpred)
                sg = o['s' + c]
                tol = max(3 * sg, 1.5)
                w1, w2 = tpred - tol, tpred + tol
                dips = [e for e in evs if e['sector'] == sec and e['sign'] < 0 and e['snr'] >= SNR_DIP and e['flags'] == 'ok'
                        and w1 <= e['t0'] <= w2]
                dips_any = [e for e in evs if e['sector'] == sec and e['sign'] < 0 and e['snr'] >= SNR_DIP and w1 <= e['t0'] <= w2
                            and not e['sidelobe']]
                pulses = [e for e in evs if e['sector'] == sec and e['sign'] > 0 and e['snr'] >= SNR_PULSE and e['flags'] == 'ok'
                          and w1 <= e['t0'] <= w2]
                bd = max(dips, key=lambda e: abs(e['amp'])) if dips else None
                bp = max(pulses, key=lambda e: e['snr']) if pulses else None
                if pp is None:
                    pp = vet.load(qlp.lc_path(ticid, sec))
                ds = deep_scan(pp, w1, w2) if pp is not None else (0.0, np.nan, np.nan)
                # fraction of the +-2 sigma prediction window that has data
                if pp is not None:
                    a1, a2 = tpred - max(2 * sg, 0.5), tpred + max(2 * sg, 0.5)
                    inw = (pp['t'] >= a1) & (pp['t'] <= a2)
                    fcov = float(inw.sum() * pp['dt'] / (a2 - a1))
                else:
                    fcov = 0.0
                # expected dark-companion pulse and the local search noise at the nearest trial duration
                amp_e = float(g['amp%s_sl' % c]); dur_e = float(g['dur%s0_h' % c])
                j = int(np.argmin(np.abs(np.log(np.array(cfg.DUR_GRID_H) / max(dur_e * 0.8, 1.0)))))
                rows.append((sid, ticid, sec, c, q, float(tpred), float(sg), fcov,
                             len(dips), float(bd['amp']) if bd else 0.0, float(bd['t0']) if bd else np.nan,
                             float(bd['fit_dur_h']) if bd else np.nan, float(bd['snr']) if bd else 0.0, len(dips_any),
                             len(pulses), float(bp['amp']) if bp else 0.0, float(bp['t0']) if bp else np.nan,
                             float(bp['fit_dur_h']) if bp else np.nan, float(bp['snr']) if bp else 0.0,
                             ds[0], ds[1], ds[2], amp_e, dur_e, float(noise[j]), float(g['ptr' + c]),
                             1.0 if (c == 'A' or not is_sb1) else 0.0))
    except Exception as ex:
        rows.append((sid, ticid, -1, 'E', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    return rows


if __name__ == '__main__':
    rk = Table.read(cfg.out('ranked.fits'))[:NTOP]
    tic = json.load(open(cfg.out('tic.json')))
    L = Table.read(cfg.out('lcsum.fits')); L = L[L['n'] > 0]
    E = Table.read(cfg.out('events.fits'))
    gaia.load_corr()
    ev_by = collections.defaultdict(list)
    for r in E:
        ev_by[int(r['source_id'])].append(dict(sector=int(r['sector']), t0=float(r['fit_t0']) if np.isfinite(r['fit_t0']) else float(r['t0']),
                                               sign=float(r['sign']), snr=float(r['snr']), amp=float(r['fit_amp']) if np.isfinite(r['fit_amp']) else float(r['amp']),
                                               fit_dur_h=float(r['fit_dur_h']), flags=str(r['flags']).strip(), sidelobe=int(r['sidelobe'])))
    lc_by = collections.defaultdict(list)
    for r in L:
        lc_by[int(r['source_id'])].append((int(r['sector']), float(r['tmin']), float(r['tmax']), np.array(r['noise'], float)))
    jobs = []
    for r in rk:
        sid = int(r['source_id'])
        m = tic.get(str(sid), {}).get('match')
        if m and sid in lc_by:
            jobs.append((sid, int(m['ID']), sorted(lc_by[sid]), ev_by.get(sid, [])))
    print(f'{len(jobs)} targets', flush=True)
    t0 = time.time(); rows = []
    with Pool(NPROC) as pool:
        for k, res in enumerate(pool.imap_unordered(one, jobs, chunksize=2)):
            rows.extend(res)
    names = ['source_id', 'tic', 'sector', 'conj', 'q', 't_pred', 'sig_pred', 'fcov', 'n_dip', 'dip_amp', 'dip_t0', 'dip_dur',
             'dip_snr', 'n_dip_any', 'n_pulse', 'pulse_amp', 'pulse_t0', 'pulse_dur', 'pulse_snr', 'scan_depth', 'scan_t',
             'scan_sig', 'amp_exp', 'dur_exp', 'noise_exp', 'ptr', 'lens_ok']
    A = Table(rows=rows, names=names)
    A = A[A['sector'] > 0]
    A.write(cfg.out('audit.fits'), overwrite=True)
    cov = A[(A['q'] >= 0.5) & (A['fcov'] >= 0.5)]
    print(f'audit rows: {len(A)}; well-covered conjunctions (q>=0.5 and >=50% of the 2-sigma window observed): {len(cov)} '
          f'on {len(set(cov["source_id"]))} targets, {time.time()-t0:.0f} s', flush=True)
    for c in 'AB':
        m = cov['conj'] == c
        print(f'  conj {c}: {m.sum()} covered; with vetted dip: {(m & (cov["n_dip"] > 0)).sum()}; with vetted pulse: {(m & (cov["n_pulse"] > 0)).sum()}; '
              f'deep-scan < -1%: {(m & (cov["scan_depth"] < -0.01)).sum()}')

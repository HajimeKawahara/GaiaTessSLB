"""Stage 9: forward model of the self-lensing yield.

For every searched target, draw orbits from the Gaia solution (full covariance), and for every
draw that transits (|b| < 1 at the lensing conjunction) inject the self-lensing pulse implied by
the dark-companion mass at each predicted conjunction time that falls inside a downloaded light
curve; rerun the search with all automated cuts.  The per-target detection probability

    p_c = (1/N) sum_draws [ |b_c| < 1 ] x [ >= 1 pulse recovered ]         (c = A, B)

therefore contains the transit probability, the ephemeris uncertainty, the TESS window function
(including sectors not downloaded, gaps, edge exclusion) and the detection efficiency on the real
noise.  Expected detections if every companion were dark = sum_i (wA pA + wB pB), with
(wA, wB) = (1, 0) for AstroSpectroSB1 (conjunction resolved) and (0.5, 0.5) otherwise.

Output: cache/<rel>_yield.fits (per target) and cache/<rel>_yield_inj.fits (per injection).
Usage: python -u s09_yield.py [N_TOP] [NPROC] [NSAMP]
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
from astropy.table import Table
import config as cfg, qlp, vet, gaia, orbits as ob

NTOP = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.N_TARGETS
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 6
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 300
THR = (5.5, 7.0)
THR_STACK = 8.0          # stacked (multi-epoch) detection threshold, >= 2 epochs
DG = np.array(cfg.DUR_GRID_H)


def one(job):
    sid, ticid, sectors = job
    out_inj = []
    try:
        g, mc = gaia.system(sid, nsamp=NS, seed=7)
        R1 = float(g['R1']); M1 = float(g['M1'])
        is_sb1 = str(g['nss_solution_type']).strip() == 'AstroSpectroSB1'
        lcs = []
        for sec in sectors:
            pp = vet.load(qlp.lc_path(ticid, sec))
            if pp is not None:
                lcs.append((sec, pp, float(pp['t'][0]), float(pp['t'][-1])))
        res = dict(source_id=sid, tic=ticid, n_lc=len(lcs))
        for c in ('A', 'B'):
            b = np.abs(mc['b' + c]); tr = b < 1.0
            ntr = int(tr.sum()); ncov = 0; ndet = {t: 0 for t in THR}; ndet_dur = {t: 0 for t in THR}
            nstack = 0; nany = 0
            amp_all = ob.sl_amplitude(mc['M2'], mc['a_au'] * mc['r' + c], R1)
            dur_all = ob.sl_duration_h(R1, mc['a_au'], M1 + mc['M2'], mc['v' + c])
            if is_sb1 and c == 'B':
                res.update({f'ptr_{c}': ntr / NS, f'pcov_{c}': np.nan, f'pdet55_{c}': 0.0, f'pdet7_{c}': 0.0,
                            f'pdet55d_{c}': 0.0, f'pdet7d_{c}': 0.0, f'pstack_{c}': 0.0, f'pany_{c}': 0.0})
                continue
            for k in np.where(tr)[0]:
                P = mc['P'][k]; tc = mc['t' + c][k]
                best = 0.0; best_d = 0.0; covered = False
                st_num = 0.0; st_den = 0.0; st_n = 0
                for sec, pp, t1, t2 in lcs:
                    n = np.ceil((t1 - tc) / P)
                    t0 = tc + n * P
                    while t0 <= t2:
                        covered = True
                        ev, mp = vet.process(pp, thresh=5.0, inject=(t0, float(dur_all[k]), float(amp_all[k]), float(b[k]), 1.0),
                                             only_near=(t0, max(0.5 * dur_all[k] / 24.0, 0.15)))
                        # single-epoch statistic at the injected time (for the stacked-search yield)
                        S_inj = np.nan; nz_inj = np.nan
                        if mp is not None:
                            chord = dur_all[k] * np.sqrt(max(1 - b[k] ** 2, 0.01))
                            jj = int(np.argmin(np.abs(np.log(DG / max(chord, 1.0)))))
                            ii = int(np.argmin(np.abs(mp['t'] - t0)))
                            if abs(mp['t'][ii] - t0) < 1.01 * pp['dt']:
                                S_inj = float(mp['S'][jj, ii]); nz_inj = float(mp['noise'][jj])
                        s_any = 0.0; s_ok = 0.0; fd = np.nan; fl = ''
                        for e in ev:
                            if e['sign'] < 0:
                                continue
                            if e['snr'] > s_any:
                                s_any = e['snr']; fl = e['flags']
                            if e['flags'] == 'ok' and e['snr'] > s_ok:
                                s_ok = e['snr']; fd = e.get('fit_dur_h', np.nan)
                        dur_ok = np.isfinite(fd) and (0.25 * dur_all[k] <= fd <= 1.6 * dur_all[k])
                        out_inj.append((sid, c, int(k), sec, float(t0), float(amp_all[k]), float(dur_all[k]), float(b[k]),
                                        s_any, s_ok, float(fd) if np.isfinite(fd) else -1.0, fl, S_inj, nz_inj))
                        if np.isfinite(S_inj) and np.isfinite(nz_inj) and nz_inj > 0 and not (s_any >= 5.0 and fl != 'ok'):
                            st_num += S_inj / nz_inj ** 2; st_den += 1.0 / nz_inj ** 2; st_n += 1
                        best = max(best, s_ok)
                        if dur_ok:
                            best_d = max(best_d, s_ok)
                        t0 += P
                ncov += covered
                zst = st_num / np.sqrt(st_den) if st_n >= 2 else 0.0
                nstack += zst >= THR_STACK
                nany += (zst >= THR_STACK) or (best_d >= 7.0)
                for t in THR:
                    ndet[t] += best >= t; ndet_dur[t] += best_d >= t
            res.update({f'ptr_{c}': ntr / NS, f'pcov_{c}': ncov / NS, f'pdet55_{c}': ndet[5.5] / NS, f'pdet7_{c}': ndet[7.0] / NS,
                        f'pdet55d_{c}': ndet_dur[5.5] / NS, f'pdet7d_{c}': ndet_dur[7.0] / NS,
                        f'pstack_{c}': nstack / NS, f'pany_{c}': nany / NS})
        return res, out_inj
    except Exception as ex:
        return dict(source_id=sid, tic=ticid, n_lc=-1, error=str(ex)[:100]), out_inj


if __name__ == '__main__':
    rk = Table.read(cfg.out('ranked.fits'))[:NTOP]
    ts = Table.read(cfg.out('tsec.fits'))
    tic = json.load(open(cfg.out('tic.json')))
    gaia.load_corr()
    secs = {}
    for r in ts:
        secs.setdefault(int(r['source_id']), []).append(int(r['sector']))
    jobs = []
    for r in rk:
        sid = int(r['source_id'])
        m = tic.get(str(sid), {}).get('match')
        if not m:
            continue
        have = [s for s in sorted(secs.get(sid, [])) if os.path.exists(qlp.lc_path(int(m['ID']), s))]
        if have:
            jobs.append((sid, int(m['ID']), have))
    print(f'{len(jobs)} targets with light curves', flush=True)
    t0 = time.time(); rows = []; inj = []
    with Pool(NPROC) as pool:
        for k, (res, oi) in enumerate(pool.imap_unordered(one, jobs, chunksize=2)):
            rows.append(res); inj.extend(oi)
            if (k + 1) % 50 == 0:
                print(k + 1, 'targets, %d injections, %.0f s' % (len(inj), time.time() - t0), flush=True)
    keys = ['source_id', 'tic', 'n_lc'] + [f'{a}_{c}' for c in 'AB' for a in ('ptr', 'pcov', 'pdet55', 'pdet7', 'pdet55d', 'pdet7d', 'pstack', 'pany')]
    Y = Table(rows=[[r.get(k, np.nan) for k in keys] for r in rows], names=keys)
    Y.write(cfg.out('yield.fits'), overwrite=True)
    if inj:
        Table(rows=inj, names=['source_id', 'conj', 'k', 'sector', 't0', 'amp', 'dur_h', 'b', 'snr_any', 'snr_ok', 'fit_dur',
                               'flags', 'S_inj', 'nz_inj']).write(cfg.out('yield_inj.fits'), overwrite=True)
    print(f'{len(Y)} targets, {len(inj)} injections, {time.time()-t0:.0f} s', flush=True)

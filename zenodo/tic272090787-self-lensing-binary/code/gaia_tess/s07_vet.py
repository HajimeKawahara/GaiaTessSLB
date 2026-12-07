"""Stage 7: event-level vetting against the Gaia predictions and across light curves.

Reads cache/<rel>_events.fits, writes cache/<rel>_vetted.fits (events with S/N >= SNR_MIN that pass
the automated cuts, plus Gaia conjunction offsets, expected self-lensing signal, coincidence and
periodicity flags) and prints a summary.   Usage: python -u s07_vet.py [SNR_MIN]
"""
import sys, json, collections
import numpy as np
from astropy.table import Table
import config as cfg, gaia, orbits as ob

SNR_MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
E = Table.read(cfg.out('events.fits'))
E['flags'] = [str(f).strip() for f in E['flags']]
L = Table.read(cfg.out('lcsum.fits'))

# ---- coincidences: other stars (same sector & camera) with an event within +-0.3 d -------------
key = collections.defaultdict(list)
big = E[(E['snr'] >= 5.0) & (E['sidelobe'] == 0)]
for r in big:
    key[(int(r['sector']), int(r['camera']))].append((float(r['t0']), int(r['tic'])))
nlc_cam = collections.Counter((int(r['sector']), int(r['camera'])) for r in L if r['n'] > 0)
def n_coinc(r):
    lst = key.get((int(r['sector']), int(r['camera'])), [])
    return len(set(tic for (t, tic) in lst if abs(t - r['t0']) < 0.3 and tic != int(r['tic'])))

ok = (E['snr'] >= SNR_MIN) & (E['flags'] == 'ok')
V = E[ok]
V['n_coinc'] = [n_coinc(r) for r in V]
V['n_lc_cam'] = [nlc_cam[(int(r['sector']), int(r['camera']))] for r in V]

# ---- Gaia comparison ----------------------------------------------------------------------------
cols = collections.defaultdict(list)
cache = {}
for r in V:
    sid = int(r['source_id'])
    if sid not in cache:
        cache[sid] = gaia.system(sid, nsamp=1500)
    g, mc = cache[sid]
    o = gaia.conj_offsets(mc, float(r['fit_t0'] if np.isfinite(r['fit_t0']) else r['t0']))
    for k in ('dA', 'sA', 'nA', 'pA', 'dB', 'sB', 'nB', 'pB'):
        cols[k].append(o[k])
    cols['wrapA'].append(o['wrapA']); cols['wrapB'].append(o['wrapB'])
    for k in ('period', 'eccentricity', 'T_est', 'R1', 'M1', 'M2_mc', 'cosi_mc', 'sig_cosi', 'ptrA', 'ptrB',
              'ampA_sl', 'ampB_sl', 'durA0_h', 'durB0_h', 'amrf_class', 'p_wd', 'rank', 'wA_sl', 'evol',
              'goodness_of_fit', 'significance'):
        cols['g_' + k].append(float(g[k]))
    cols['soltype'].append(str(g['nss_solution_type']).strip())
for k, v in cols.items():
    V[k] = v
# "at conjunction": within max(3 sigma, 1.5 d) of a predicted conjunction whose window is informative
tolA = np.maximum(3 * V['sA'], 1.5); tolB = np.maximum(3 * V['sB'], 1.5)
atA = (np.abs(V['dA']) < tolA) & ~np.asarray(V['wrapA'])
atB = (np.abs(V['dB']) < tolB) & ~np.asarray(V['wrapB'])
V['at_conj'] = np.where(atA & atB, np.where(V['nA'] < V['nB'], 'A', 'B'), np.where(atA, 'A', np.where(atB, 'B', '-')))
# chance probability that a random time lands this close to either prediction: 2*(tolA+tolB)/P (capped)
V['p_chance'] = np.clip(2 * (tolA + tolB) / V['g_period'], 0, 1)

# ---- periodicity within a target: >= 3 dips with a common short period (inner/contaminating EB) --
V['n_dips_target'] = 0; V['n_pulses_target'] = 0; V['short_period'] = np.nan
for sid in set(V['source_id']):
    m = V['source_id'] == sid
    dips = np.sort(np.asarray(V['fit_t0'][m & (V['sign'] < 0)], float))
    V['n_dips_target'][m] = len(dips); V['n_pulses_target'][m] = int((m & (V['sign'] > 0)).sum())
    if len(dips) >= 3:
        d = np.diff(dips)
        dmin = d[d > 0.3].min() if (d > 0.3).any() else np.nan
        # test periods dmin/k: all dip times must be at phase 0 or 0.5 within 5%
        bestP = np.nan
        if np.isfinite(dmin) and dmin < 45:
            for k in (1, 2, 0.5):
                Pt = dmin * k
                ph = np.mod((dips - dips[0]) / Pt + 0.25, 0.5) - 0.25
                if np.all(np.abs(ph) < 0.06) and (dips[-1] - dips[0]) / Pt < 400:
                    bestP = Pt; break
        V['short_period'][m] = bestP

V.write(cfg.out('vetted.fits'), overwrite=True)
print(f'events with S/N >= {SNR_MIN} passing automated cuts: {len(V)}  ({(V["sign"]>0).sum()} pulses, {(V["sign"]<0).sum()} dips) '
      f'on {len(set(V["source_id"]))} targets')
for sg, nm in ((+1, 'pulses'), (-1, 'dips')):
    m = V['sign'] == sg
    print(f'  {nm}: at predicted conjunction A: {(m & (V["at_conj"]=="A")).sum()}, B: {(m & (V["at_conj"]=="B")).sum()}, '
          f'elsewhere: {(m & (V["at_conj"]=="-")).sum()};  with coincident events on other stars: {(m & (V["n_coinc"]>=1)).sum()}')

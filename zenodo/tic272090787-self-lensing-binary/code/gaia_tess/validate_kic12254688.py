"""Chain validation on the only self-lensing binary recovered in TESS so far:
KIC 12254688 = TIC 299218362 (Kawahara+ 2018; TESS pulses: Sorabella+ 2024, ApJL 961 L45).
Published TESS pulse times: BTJD 2424.734 (S41) and 2843.449 (S56); P = 418.715 d.
Published system: M_WD ~ 0.6 Msun, R1 ~ 2.57 Rsun, M1 ~ 1.5 Msun -> expected pulse ~ 5e-4, ~ 1 day.

The test exercises the full chain (tess-point -> QLP URL -> download -> read -> clean -> matched
filter -> local fit) and asks: what does the search statistic give at the two published epochs?
"""
import os, json
import numpy as np
import requests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tess_stars2px import tess_stars2px_function_entry as s2p
import config as cfg, qlp, search as sr, orbits as ob, vet

TIC = 299218362
RA, DEC = 289.37381, 50.93434
P = 418.715
T_KNOWN = {41: 2424.734, 56: 2843.449}

secs = sorted(set(int(s) for s in s2p(TIC, RA, DEC)[3] if s <= cfg.QLP_MAX_SECTOR))
ses = requests.Session()
have = [s for s in secs if qlp.fetch(TIC, s, ses)[0] in ('ok', 'have')]
print('sectors on silicon:', secs, ' QLP light curves:', have)

M1, M2, R1 = 1.52, 0.60, 2.57
a = ((M1 + M2) * (P / 365.25) ** 2) ** (1 / 3)
A_exp = ob.sl_amplitude(M2, a, R1); D_exp = ob.sl_duration_h(R1, a, M1 + M2)
print(f'expected: a={a:.2f} AU  amplitude={A_exp*1e6:.0f} ppm  central duration={D_exp:.1f} h')

out = dict(tic=TIC, expected_amp_ppm=A_exp * 1e6, expected_dur_h=D_exp, sectors=have, pulses={}, predicted=[])
fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
comb = {}
for s in have:
    pp = vet.load(qlp.lc_path(TIC, s))
    t, f = pp['t'], pp['f']
    ev, mp = vet.process(pp, thresh=5.0)
    n = np.round((t.mean() - T_KNOWN[41]) / P)
    tp = T_KNOWN[41] + n * P
    inside = (tp > t.min()) and (tp < t.max())
    out['predicted'].append(dict(sector=s, t_pred=float(tp), covered=bool(inside)))
    nok = [e for e in ev if e['flags'] == 'ok' and e['snr'] >= 7]
    print(f'S{s}: N={len(t)} dt={pp["dt"]*1440:.0f} min, sigma_pt={np.nanmedian(mp["sig_pt"])*1e6:.0f} ppm, '
          f'noise(18 h)={mp["noise"][6]*1e6:.0f} ppm; predicted pulse {tp:.2f} {"IN DATA" if inside else "not covered"}; '
          f'blind events S/N>=7 passing cuts: {len(nok)}')
    if s in T_KNOWN:
        t0 = T_KNOWN[s]
        i = int(np.argmin(np.abs(mp['t'] - t0)))
        rows = []
        for j, D in enumerate(cfg.DUR_GRID_H):
            # statistic within +-0.25 d of the published time (published times are not exact for our filter)
            w = np.abs(mp['t'] - t0) < 0.25
            zz = mp['z'][j][w]
            S = mp['S'][j, i]; z = mp['z'][j, i]
            rows.append(dict(D=D, S_ppm=float(S * 1e6), noise_ppm=float(mp['noise'][j] * 1e6), z=float(z),
                             zmax=float(np.nanmax(zz)) if np.isfinite(zz).any() else np.nan))
            comb.setdefault(D, []).append((S, mp['noise'][j]))
            print(f'    at {t0:.3f}: D={D:5.1f} h  S={S*1e6:7.0f} ppm  noise={mp["noise"][j]*1e6:5.0f} ppm  z={z:+.2f}')
        jb = int(np.nanargmax([r['z'] for r in rows]))
        fv = mp['fver'][int(mp['ver'][jb])]
        ref = sr.local_fit(t, fv, t0, cfg.DUR_GRID_H[jb], order=2, sign=+1)
        out['pulses'][s] = dict(t_pub=t0, stat=rows, best_D=cfg.DUR_GRID_H[jb], fit=ref)
        print(f'    best duration {cfg.DUR_GRID_H[jb]} h; local box fit: amp={ref["amp"]*1e6:.0f}+-{ref["amp_err"]*1e6:.0f} ppm, '
              f'D={ref["dur_h"]:.1f} h, t0={ref["t0"]:.3f}')
        k = list(T_KNOWN).index(s)
        ax = axes[0, k]
        ax.plot(t, (f - 1) * 1e3, '.', ms=2, color='0.65')
        bi = np.floor((t - t.min()) / (2 / 24.)).astype(int); ub = np.unique(bi)
        ax.plot([t[bi == u].mean() for u in ub], [(f[bi == u].mean() - 1) * 1e3 for u in ub], 'k.', ms=4)
        ax.axvline(t0, color='r', lw=1, ls='--', label='published pulse time')
        ax.set_title(f'TIC {TIC} (KIC 12254688)  QLP SAP  sector {s}'); ax.set_xlabel('BTJD'); ax.set_ylabel('SAP flux - 1 [ppt]')
        ax.legend(fontsize=8); ax.set_ylim(np.percentile((f - 1) * 1e3, [0.5, 99.5]) * 1.5)
        ax = axes[1, k]
        w = np.abs(t - t0) < 4.0
        ax.plot(t[w] - t0, (f[w] - 1) * 1e3, '.', ms=2, color='0.75')
        bi = np.floor((t[w] - t0) / (3 / 24.)).astype(int); ub = np.unique(bi)
        ax.errorbar([(t[w][bi == u] - t0).mean() for u in ub], [(f[w][bi == u].mean() - 1) * 1e3 for u in ub],
                    [f[w][bi == u].std() * 1e3 / np.sqrt(max(1, (bi == u).sum())) for u in ub], fmt='ko', ms=3)
        if ref:
            half = max(2.0 * ref['dur_h'], 12.0) / 24.0
            mm = np.abs(t - ref['t0']) < half
            x = (t[mm] - ref['t0']) / half
            box = (np.abs(t[mm] - ref['t0']) <= 0.5 * ref['dur_h'] / 24.0).astype(float)
            X = np.column_stack([np.vander(x, 3, increasing=True), box])
            coef, *_ = np.linalg.lstsq(X, f[mm], rcond=None)
            ax.plot(t[mm] - t0, (X @ coef - 1) * 1e3, 'r-', lw=1.5,
                    label=f"box fit: {ref['amp']*1e6:.0f}±{ref['amp_err']*1e6:.0f} ppm, {ref['dur_h']:.0f} h")
        ax.axvspan(-D_exp / 48, D_exp / 48, color='orange', alpha=0.15, label=f'expected {A_exp*1e6:.0f} ppm × {D_exp:.0f} h')
        ax.set_xlabel(f'days from published pulse time {t0}'); ax.set_ylabel('SAP flux - 1 [ppt]'); ax.legend(fontsize=8)
        yy = (f[w] - 1) * 1e3
        ax.set_ylim(np.percentile(yy, 1) * 1.3, np.percentile(yy, 99) * 1.3)
print('combined (inverse-variance) statistic of the two published epochs:')
out['combined'] = []
for D, lst in comb.items():
    if len(lst) == 2 and all(np.isfinite(x[0]) for x in lst):
        wts = np.array([1 / x[1] ** 2 for x in lst]); S = np.array([x[0] for x in lst])
        Sc = np.sum(wts * S) / wts.sum(); sc = 1 / np.sqrt(wts.sum())
        out['combined'].append(dict(D=D, S_ppm=float(Sc * 1e6), sig_ppm=float(sc * 1e6), z=float(Sc / sc)))
        print(f'    D={D:5.1f} h: {Sc*1e6:6.0f} +- {sc*1e6:4.0f} ppm  ({Sc/sc:+.1f} sigma)   [expected {A_exp*1e6:.0f} ppm]')
plt.tight_layout()
fn = os.path.join(cfg.BASE, 'validation_KIC12254688.png')
plt.savefig(fn, dpi=110)
json.dump(out, open(os.path.join(cfg.CACHE, 'validation_kic12254688.json'), 'w'), indent=1, default=float)
print('wrote', fn)

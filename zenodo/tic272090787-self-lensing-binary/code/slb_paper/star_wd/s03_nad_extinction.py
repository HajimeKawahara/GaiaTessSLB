"""s03_nad_extinction.py -- interstellar Na I D absorption towards TIC 272090787 from the three public FEROS spectra,
as a direct bound on the foreground reddening (3D dust-map services were unreachable on 2026-11-15).

Idea: the stellar lines move by 37 km/s between the three epochs (RV = +65.6, +28.5, +49.2 km/s) while interstellar
lines stay fixed in the barycentric frame.  Matched filter: for a trial barycentric velocity v and epoch k, the
stellar spectrum is predicted from the OTHER two epochs shifted to the velocity of epoch k (their own pixels within
+-15 km/s of v masked), and the amplitude of a Gaussian absorption line (FWHM 9 km/s) at v is fitted to
ln F_k - prediction together with a linear continuum, with flux weights; epochs whose stellar core lies within
22 km/s of v are not used.  The per-epoch equivalent widths are averaged.
A real interstellar line must appear at the same velocity in D2 (5889.951) and D1 (5895.924) with ratio 1-2.
The noise is calibrated empirically from the scatter of the statistic over placebo velocities (|v| = 60-200 km/s)
and the response by injection-recovery.  K I 7698.96 is run as a control (no stellar damping wings).
Conversion to reddening: N(NaI) from the linear curve of growth, N(H) from Ferlet, Vidal-Madjar & Gry (1985):
log N(H) = (log N(NaI) + 9.09)/1.04, E(B-V) = N(H)/5.8e21 (Bohlin et al. 1978); ~0.3 dex scatter (quoted, NOT
re-derived here; marked unverified in the results file).
Run: python -I s03_nad_extinction.py
"""
import os, json
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
FER = '/PROJECT_ROOT/discovery/harden/priorart_A_catalogues/cache/feros/'
# RVs (km/s, barycentric) from harden/extend_followup_coverage/data/feros_rv_own.json (line-by-line measurement)
EPOCH = [('ADP.2024-01-07T13_49_12.397.fits', 65.63, 1.885), ('ADP.2024-02-15T03_39_43.363.fits', 28.52, 6.049),
         ('ADP.2024-11-21T14_13_22.797.fits', 49.17, 5.536)]
C = 299792.458
LINES = {'D2': 5889.951, 'D1': 5895.924, 'KI7699': 7698.964}
DV = 1.5
VG = np.arange(-330, 330 + DV, DV)
FWHM = 9.0
SIG = FWHM / 2.3548
VTRIAL = np.arange(-200, 200.1, 2.0)


def load(lam0, inject=None):
    Y = []
    for fn, rv, bc in EPOCH:
        d = fits.open(FER + fn)[1].data
        w, f = np.array(d['WAVE'][0], float), np.array(d['FLUX'][0], float)
        v = (w / lam0 - 1) * C
        y = np.interp(VG, v, f)
        m = np.abs(VG - rv) > 150
        y = y / np.median(y[m])
        if inject is not None:
            v0, ew = inject
            depth = ew * 1e-3 / lam0 * C / (SIG * np.sqrt(2 * np.pi))
            y = y * (1 - depth * np.exp(-0.5 * ((VG - v0) / SIG) ** 2))
        Y.append(y)
    return np.array(Y)


def scan(Y, lam0):
    """EW (mA) of a Gaussian IS line at each trial velocity, averaged over usable epochs"""
    rvs = np.array([e[1] for e in EPOCH])
    L = np.log(np.clip(Y, 0.02, None))
    ew = np.full(len(VTRIAL), np.nan); nuse = np.zeros(len(VTRIAL), int)
    for it, v in enumerate(VTRIAL):
        est = []
        for k in range(3):
            if abs(v - rvs[k]) < 22:
                continue
            preds = []
            for j in range(3):
                if j == k:
                    continue
                lj = L[j].copy()
                lj[np.abs(VG - v) < 15] = np.nan              # possible IS line in epoch j
                lj[Y[j] < 0.02] = np.nan
                # shift epoch j to the stellar velocity of epoch k
                preds.append(np.interp(VG, VG + (rvs[k] - rvs[j]), lj, left=np.nan, right=np.nan))
            with np.errstate(all='ignore'):
                pred = np.nanmean(np.array(preds), axis=0)
            win = (np.abs(VG - v) < 60) & np.isfinite(pred) & (Y[k] > 0.08)
            if win.sum() < 40 or np.sum(win & (np.abs(VG - v) < 6)) < 5:
                continue
            x = (VG[win] - v) / 60.0
            g = np.exp(-0.5 * ((VG[win] - v) / SIG) ** 2)
            A = np.array([np.ones(win.sum()), x, -g]).T
            wgt = np.sqrt(np.clip(Y[k][win], 0.05, 2))
            c, *_ = np.linalg.lstsq(A * wgt[:, None], (L[k][win] - pred[win]) * wgt, rcond=None)
            depth = c[2]                                       # fractional depth of the IS line
            est.append(depth * SIG * np.sqrt(2 * np.pi) / C * lam0 * 1e3)
        if est:
            ew[it] = np.mean(est); nuse[it] = len(est)
    return ew, nuse


out = {}; prof = {}
for name, lam0 in LINES.items():
    Y = load(lam0)
    ew, nuse = scan(Y, lam0)
    pl = np.isfinite(ew) & (np.abs(VTRIAL) > 60) & (np.abs(VTRIAL) < 200) & (nuse == 3)
    sig = 1.4826 * np.median(np.abs(ew[pl] - np.median(ew[pl]))); sd = float(np.std(ew[pl]))
    rec = {}
    for v0 in (-30, -20, -10, 0, 10, 20):
        ewi, _ = scan(load(lam0, inject=(v0, 30.0)), lam0)
        j = np.argmin(np.abs(VTRIAL - v0))
        rec[str(v0)] = float(ewi[j] - ew[j])
    out[name] = dict(ew_noise_mad_mA=float(sig), ew_noise_sd_mA=sd, placebo_n=int(pl.sum()),
                     inj30mA_recovered_mA=rec, recovery_fraction=float(np.mean(list(rec.values())) / 30.0))
    prof[name] = (ew, nuse)
    print(name, 'placebo sigma(EW): MAD %.1f, SD %.1f mA; recovered from 30 mA:' % (sig, sd), {k: round(v, 1) for k, v in rec.items()})

vm = np.abs(VTRIAL) <= 40
rows = []
for it in np.where(vm)[0]:
    rows.append((float(VTRIAL[it]), float(prof['D2'][0][it]), float(prof['D1'][0][it]), float(prof['KI7699'][0][it]),
                 int(prof['D2'][1][it])))
out['scan_abs_v_le_40'] = [dict(v=r[0], EW_D2=r[1], EW_D1=r[2], EW_KI=r[3], n_epochs=r[4]) for r in rows]
s2, s1 = out['D2']['ew_noise_sd_mA'], out['D1']['ew_noise_sd_mA']
comb = (prof['D2'][0] / s2 + prof['D1'][0] / s1) / np.sqrt(2)
pl = np.isfinite(comb) & (np.abs(VTRIAL) > 60) & (np.abs(VTRIAL) < 200)
i = np.nanargmax(np.where(vm & np.isfinite(comb), comb, -np.inf))
f2 = out['D2']['recovery_fraction']; f1 = out['D1']['recovery_fraction']
best = dict(v_bary=float(VTRIAL[i]), EW_D2_mA=float(prof['D2'][0][i] / f2), EW_D1_mA=float(prof['D1'][0][i] / f1),
            sig_D2_mA=float(s2 / f2), sig_D1_mA=float(s1 / f1), combined_snr=float(comb[i]),
            placebo_combined_sd=float(np.nanstd(comb[pl])), placebo_combined_max=float(np.nanmax(comb[pl])),
            frac_placebo_exceeding=float(np.mean(comb[pl] >= comb[i])), n_epochs=int(prof['D2'][1][i]))
out['best_common_velocity'] = best
print('best:', json.dumps(best))
# upper limit over the whole |v|<=40 range: largest (EW + 2 sigma) of the D2/D1-combined doublet estimate
ew_dbl = np.where(np.isfinite(prof['D2'][0]) & np.isfinite(prof['D1'][0]), (prof['D2'][0] / f2 + 2 * prof['D1'][0] / f1) / 2, np.nan)
sig_dbl = 0.5 * np.hypot(s2 / f2, 2 * s1 / f1)


def ew_to_ebv(ew2_mA):
    lam = 5889.951e-8
    N = max(ew2_mA, 1e-3) * 1e-11 / (8.85e-13 * 0.641 * lam ** 2)
    logNH = (np.log10(N) + 9.09) / 1.04
    return float(N), float(logNH), float(10 ** logNH / 5.8e21)


ul = float(np.nanmax(np.where(vm, ew_dbl, np.nan)) + 2 * sig_dbl)
significant = best['combined_snr'] > 3.5 * best['placebo_combined_sd'] and best['frac_placebo_exceeding'] == 0
out['result'] = dict(
    significant_detection=bool(significant),
    EW_D2_equiv_best_mA=float(ew_dbl[i]), EW_D2_equiv_sigma_mA=float(sig_dbl),
    EW_D2_2sigma_upper_mA_any_v=ul,
    EBV_at_best=ew_to_ebv(float(ew_dbl[i]))[2], EBV_2sigma_upper=ew_to_ebv(ul)[2],
    EBV_2sigma_upper_incl_0p3dex=ew_to_ebv(ul)[2] * 2.0,
    note='geocentric rest (telluric/sky Na) falls at v_bary = +1.9, +6.0, +5.5 km/s; Chamaeleon-complex gas '
         '(v_LSR ~ +3 to +5) would fall at v_bary ~ +16 to +19 km/s, where only 2 epochs are usable',
    conversion_unverified=True)
print(json.dumps(out['result'], indent=1))
json.dump(out, open(os.path.join(HERE, 'data/nad_extinction.json'), 'w'), indent=1)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 1, figsize=(7, 3.5))
for name, c in (('D2', '#0072B2'), ('D1', '#D55E00'), ('KI7699', '#009E73')):
    ax.plot(VTRIAL, prof[name][0], color=c, lw=0.9, label=name)
ax.axhline(0, color='0.6', lw=0.5); ax.set_xlabel('barycentric velocity (km/s)'); ax.set_ylabel('fitted EW (mA), uncorrected')
ax.legend(fontsize=7); ax.set_ylim(-150, 150)
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig/nad_extinction.png'), dpi=90)

"""Joint self-lensing fit and diagnostic figures for a periodic pulse candidate.

Usage: python -u candidate_fit.py TIC T0_guess P_guess [D0_guess_h]
Fits a limb-darkened self-lensing pulse train (Agol 2003 small-R_E limit; orbits.ld_pulse) with
parameters (T0, P, D0, b, A0) to all QLP sectors that cover a predicted epoch; each epoch window
(+-WIN d) gets its own quadratic baseline, solved linearly (variable projection).  Uncertainties:
chi2 rescaled to chi2_red = 1, covariance from the numerical Jacobian, and a per-epoch
leave-one-out / individual-amplitude table.
Writes cand_TIC<id>_epochs.png, cand_TIC<id>_fold.png and cache/cand_TIC<id>.json
"""
import os, sys, json, glob
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config as cfg, qlp, vet, search as sr, orbits as ob

TIC = int(sys.argv[1]); T0g = float(sys.argv[2]); Pg = float(sys.argv[3])
D0g = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0
WIN = 1.25
U1, U2 = 0.45, 0.20          # quadratic limb darkening, K dwarf, TESS band (approximate)

files = sorted(glob.glob(os.path.join(cfg.LCDIR, f'{TIC % 1000:03d}', f'qlp_s*_{TIC}.fits')))
ep = []          # per-epoch data
for fn in files:
    pp = vet.load(fn)
    if pp is None:
        continue
    fdec = sr.decorrelate(pp['t'], pp['f'], pp['orbit'], [pp['bkg'], pp['x'], pp['y']])
    n = int(np.round((pp['t'].mean() - T0g) / Pg))
    for nn in (n - 1, n, n + 1):
        tp = T0g + nn * Pg
        m = np.abs(pp['t'] - tp) < WIN
        # require data on both sides of the predicted time and same orbit
        if m.sum() < 30 or (pp['t'][m] < tp - 0.3).sum() < 8 or (pp['t'][m] > tp + 0.3).sum() < 8:
            continue
        orb = pp['orbit'][m]
        o_mid = orb[np.argmin(np.abs(pp['t'][m] - tp))]
        mm = m & (pp['orbit'] == o_mid)
        ep.append(dict(n=nn, sector=int(pp['sector']), cam=pp['camera'], ccd=pp['ccd'], t=pp['t'][mm], f=pp['f'][mm], fdec=fdec[mm],
                       det=pp['det'][mm], bkg=pp['bkg'][mm], x=pp['x'][mm], y=pp['y'][mm], dt=pp['dt']))
ep.sort(key=lambda e: e['n'])
print(f'TIC {TIC}: {len(files)} sectors, {len(ep)} epochs covered:', [(e['n'], e['sector']) for e in ep])
KEY = 'f'       # raw SAP is fitted (decorrelated flux shown for comparison)


def design(e, T0, P, D0, b):
    tc = T0 + e['n'] * P
    x = (e['t'] - tc) / WIN
    pulse = ob.ld_pulse(e['t'], tc, D0, 1.0, b, U1, U2)
    return np.column_stack([np.ones_like(x), x, x * x]), pulse


def solve(p, return_all=False):
    T0, P, D0, b = p
    b = abs(b)
    # global amplitude + per-epoch quadratic baselines: block least squares
    rows = []; ys = []; pulses = []
    ntot = sum(len(e['t']) for e in ep)
    X = np.zeros((ntot, 1 + 3 * len(ep))); y = np.zeros(ntot); w = np.zeros(ntot)
    i = 0
    for k, e in enumerate(ep):
        B, pu = design(e, T0, P, D0, b)
        n = len(pu)
        sig = sr.robust_sigma(e[KEY])
        X[i:i + n, 0] = pu / sig
        X[i:i + n, 1 + 3 * k:4 + 3 * k] = B / sig
        y[i:i + n] = e[KEY] / sig
        i += n
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    if return_all:
        return coef, r, X
    return r


p0 = np.array([T0g, Pg, D0g, 0.4])
lo = [T0g - 0.5, Pg - 0.05, 2.0, 0.0]; hi = [T0g + 0.5, Pg + 0.05, 14.0, 0.98]
best = None
for b0 in (0.1, 0.4, 0.7, 0.9):
    for d0 in (D0g * 0.7, D0g, D0g * 1.4):
        try:
            res = least_squares(solve, [T0g, Pg, d0, b0], bounds=(lo, hi), x_scale=[0.02, 0.002, 1.0, 0.2])
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res
res = best
coef, r, X = solve(res.x, True)
ndata = len(r); npar = 4 + len(coef)
chi2 = float(np.sum(r ** 2)); red = chi2 / (ndata - npar)
# null model: baselines only
coef0, *_ = np.linalg.lstsq(X[:, 1:], X @ coef + r, rcond=None)
chi2_0 = float(np.sum((X @ coef + r - X[:, 1:] @ coef0) ** 2))
J = res.jac
cov = np.linalg.inv(J.T @ J) * red
perr = np.sqrt(np.diag(cov))
A0 = coef[0]
# amplitude error from the linear problem at fixed non-linear parameters (inflated by sqrt(red))
covl = np.linalg.inv(X.T @ X) * red
A0_err = float(np.sqrt(covl[0, 0]))
T0, P, D0, b = res.x
print(f'fit: T0={T0:.4f}±{perr[0]:.4f}  P={P:.5f}±{perr[1]:.5f} d  D0={D0:.2f}±{perr[2]:.2f} h  b={abs(b):.2f}±{perr[3]:.2f}  '
      f'A0={A0*1e6:.0f}±{A0_err*1e6:.0f} ppm (uniform-disc equivalent 2(R_E/R1)^2)')
print(f'chi2={chi2:.1f} for {ndata} points ({npar} params), reduced {red:.3f}; delta chi2 vs no pulse = {chi2_0-chi2:.1f} '
      f'(={(chi2_0-chi2)/red:.1f} after rescaling) -> sqrt = {np.sqrt((chi2_0-chi2)/red):.1f} sigma')
# peak height actually observed (limb darkening at mid-event) and flat-ish duration
mu0 = np.sqrt(max(1 - b * b, 0))
peak = A0 * (1 - U1 * (1 - mu0) - U2 * (1 - mu0) ** 2) / (1 - U1 / 3 - U2 / 6)
dur = D0 * np.sqrt(max(1 - b * b, 0))
print(f'peak pulse height {peak*1e6:.0f} ppm; chord duration {dur:.2f} h')

# profile chi2 over (D0, b) at the best T0, P: D0 and b are degenerate (only the chord D0*sqrt(1-b^2) and
# the limb-darkened shape are constrained), so quote the chord duration and b for a density prior on D0
gD = np.linspace(3.5, 12.0, 52); gb = np.linspace(0.0, 0.97, 40)
prof = np.array([[np.sum(solve([T0, P, d_, b_]) ** 2) for b_ in gb] for d_ in gD])
dchi = (prof - prof.min()) / red
chord_grid = gD[:, None] * np.sqrt(1 - gb[None, :] ** 2)
ok1 = dchi <= 1.0
chord_lo, chord_hi = float(chord_grid[ok1].min()), float(chord_grid[ok1].max())
i0 = np.unravel_index(np.argmin(prof), prof.shape)
print(f'profile: chord duration = {chord_grid[i0]:.2f} h (delta-chi2<=1 range {chord_lo:.2f}-{chord_hi:.2f} h); '
      f'D0 range {gD[ok1.any(axis=1)].min():.1f}-{gD[ok1.any(axis=1)].max():.1f} h, b range {gb[ok1.any(axis=0)].min():.2f}-{gb[ok1.any(axis=0)].max():.2f}')
D0_PRIOR = float(os.environ.get('GT_D0_PRIOR', '0'))
prof_out = dict(chord=float(chord_grid[i0]), chord_lo=chord_lo, chord_hi=chord_hi)
if D0_PRIOR > 0:
    sD = 0.07 * D0_PRIOR
    post = np.exp(-0.5 * dchi) * np.exp(-0.5 * ((gD[:, None] - D0_PRIOR) / sD) ** 2)
    pb = post.sum(axis=0); pb /= pb.sum(); cb = np.cumsum(pb)
    b16, b50, b84 = [float(np.interp(q, cb, gb)) for q in (0.16, 0.5, 0.84)]
    print(f'with a stellar-density prior D0 = {D0_PRIOR:.2f} +- {sD:.2f} h: b = {b50:.2f} (+{b84-b50:.2f} -{b50-b16:.2f})')
    prof_out.update(D0_prior=D0_PRIOR, b50=b50, b16=b16, b84=b84)

# per-epoch amplitudes with the shape fixed
tab = []
for k, e in enumerate(ep):
    B, pu = design(e, T0, P, D0, abs(b))
    sig = sr.robust_sigma(e[KEY])
    Xk = np.column_stack([pu, B])
    ck, *_ = np.linalg.lstsq(Xk, e[KEY], rcond=None)
    rk = e[KEY] - Xk @ ck
    s2 = np.sum(rk ** 2) / max(1, len(rk) - 4)
    ek = float(np.sqrt(s2 * np.linalg.inv(Xk.T @ Xk)[0, 0]))
    # same on the QLP detrended flux and on the decorrelated flux
    out = dict(n=e['n'], sector=e['sector'], cam=e['cam'], ccd=e['ccd'], t_pred=float(T0 + e['n'] * P), amp_ppm=float(ck[0] * 1e6),
               err_ppm=ek * 1e6, npts=len(rk), cadence_min=e['dt'] * 1440)
    for key in ('fdec', 'det'):
        yk = e[key]; okk = np.isfinite(yk)
        if okk.sum() > 20:
            yk = yk[okk] / np.nanmedian(yk[okk])
            c2, *_ = np.linalg.lstsq(Xk[okk], yk, rcond=None)
            r2 = yk - Xk[okk] @ c2
            out[key + '_ppm'] = float(c2[0] * 1e6)
            out[key + '_err'] = float(np.sqrt(np.sum(r2 ** 2) / max(1, len(r2) - 4) * np.linalg.inv(Xk[okk].T @ Xk[okk])[0, 0]) * 1e6)
    # background and centroid response with the same template
    for key in ('bkg', 'x', 'y'):
        yk = e[key]
        if np.all(np.isfinite(yk)):
            c2, *_ = np.linalg.lstsq(Xk, yk, rcond=None)
            r2 = yk - Xk @ c2
            out[key + '_amp'] = float(c2[0]); out[key + '_err'] = float(np.sqrt(np.sum(r2 ** 2) / max(1, len(r2) - 4) * np.linalg.inv(Xk.T @ Xk)[0, 0]))
    tab.append(out)
    print(f"  n={e['n']:3d} S{e['sector']:<3d} cam{e['cam']} ccd{e['ccd']} t={out['t_pred']:.3f}: SAP {out['amp_ppm']:6.0f}±{out['err_ppm']:4.0f} ppm ({out['amp_ppm']/out['err_ppm']:+.1f}σ)"
          f" | decor {out.get('fdec_ppm', np.nan):6.0f}±{out.get('fdec_err', np.nan):4.0f} | QLP-det {out.get('det_ppm', np.nan):6.0f}±{out.get('det_err', np.nan):4.0f}"
          f" | bkg {out.get('bkg_amp', np.nan):+7.1f}±{out.get('bkg_err', np.nan):5.1f} | x {out.get('x_amp', np.nan)*1e3:+.2f}±{out.get('x_err', np.nan)*1e3:.2f} mpix  y {out.get('y_amp', np.nan)*1e3:+.2f}±{out.get('y_err', np.nan)*1e3:.2f} mpix")
amps = np.array([t['amp_ppm'] for t in tab]); errs = np.array([t['err_ppm'] for t in tab])
wm = np.sum(amps / errs ** 2) / np.sum(1 / errs ** 2)
chi_c = float(np.sum((amps - wm) ** 2 / errs ** 2))
print(f'per-epoch amplitudes: weighted mean {wm:.0f} ppm, chi2 for constancy = {chi_c:.1f} / {len(amps)-1} dof; '
      f'quadrature sum of per-epoch S/N = {np.sqrt(np.sum((amps/errs)**2)):.1f}')

# ---- figures --------------------------------------------------------------------------------
ne = len(ep); ncol = 3; nrow = int(np.ceil(ne / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.1 * nrow), squeeze=False)
for k, e in enumerate(ep):
    ax = axes[k // ncol][k % ncol]
    tc = T0 + e['n'] * P
    B, pu = design(e, T0, P, D0, abs(b))
    Xk = np.column_stack([pu, B]); ck, *_ = np.linalg.lstsq(Xk, e[KEY], rcond=None)
    base = B @ ck[1:]
    ax.plot((e['t'] - tc) * 24, (e[KEY] - base) * 1e3, '.', ms=3, color='0.7')
    bw = 1.5 / 24
    bi = np.floor((e['t'] - tc + WIN) / bw).astype(int); ub = np.unique(bi)
    tb = np.array([(e['t'][bi == u] - tc).mean() for u in ub]); fb = np.array([(e[KEY] - base)[bi == u].mean() for u in ub])
    eb = np.array([(e[KEY] - base)[bi == u].std() / np.sqrt(max((bi == u).sum(), 1)) for u in ub])
    ax.errorbar(tb * 24, fb * 1e3, eb * 1e3, fmt='ko', ms=3.5, lw=0.8)
    tt = np.linspace(-WIN, WIN, 600)
    ax.plot(tt * 24, ob.ld_pulse(tt, 0, D0, A0, abs(b), U1, U2) * 1e3, 'r-', lw=1.3)
    ax.axhline(0, color='k', lw=0.4)
    ax.set_xlim(-24, 24); ax.set_ylim(-2.2, 3.0)
    ax.set_title(f"n={e['n']}  S{e['sector']} (cam {e['cam']}, ccd {e['ccd']})  BTJD {tc:.2f}   {tab[k]['amp_ppm']:.0f}±{tab[k]['err_ppm']:.0f} ppm",
                 fontsize=9)
    ax.set_xlabel('hours from predicted mid-pulse', fontsize=8); ax.set_ylabel('SAP − baseline [ppt]', fontsize=8)
for k in range(ne, nrow * ncol):
    axes[k // ncol][k % ncol].axis('off')
fig.suptitle(f'TIC {TIC}: QLP SAP at every covered epoch of T0 = {T0:.3f} + n × {P:.4f} d (grey: cadences; black: 1.5-h bins; red: joint self-lensing fit)',
             fontsize=11)
plt.tight_layout(rect=(0, 0, 1, 0.97))
fn1 = os.path.join(cfg.BASE, f'cand_TIC{TIC}_epochs.png'); plt.savefig(fn1, dpi=100); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
allt = []; allf = []; alld = []
for k, e in enumerate(ep):
    tc = T0 + e['n'] * P
    B, pu = design(e, T0, P, D0, abs(b))
    Xk = np.column_stack([pu, B]); ck, *_ = np.linalg.lstsq(Xk, e[KEY], rcond=None)
    allt.append(e['t'] - tc); allf.append(e[KEY] - B @ ck[1:])
    okk = np.isfinite(e['det'])
    if okk.sum() > 20:
        yk = e['det'] / np.nanmedian(e['det'][okk])
        c2, *_ = np.linalg.lstsq(Xk[okk], yk[okk], rcond=None)
        alld.append((e['t'][okk] - tc, yk[okk] - B[okk] @ c2[1:]))
allt = np.concatenate(allt) * 24; allf = np.concatenate(allf)
ax = axs[0]
ax.plot(allt, allf * 1e3, '.', ms=1.5, color='0.75')
bw = 1.0
bi = np.floor((allt + 30) / bw).astype(int); ub = np.unique(bi)
tb = np.array([allt[bi == u].mean() for u in ub]); fb = np.array([allf[bi == u].mean() for u in ub])
eb = np.array([allf[bi == u].std() / np.sqrt((bi == u).sum()) for u in ub])
ax.errorbar(tb, fb * 1e3, eb * 1e3, fmt='ko', ms=4)
tt = np.linspace(-30, 30, 800)
ax.plot(tt, ob.ld_pulse(tt / 24, 0, D0, A0, abs(b), U1, U2) * 1e3, 'r-', lw=1.6, label=f'self-lensing fit: A0={A0*1e6:.0f}±{A0_err*1e6:.0f} ppm, D0={D0:.1f} h, b={abs(b):.2f}')
ax.set_xlim(-28, 28); ax.set_ylim(-0.8, 1.8); ax.axhline(0, color='k', lw=0.4)
ax.set_xlabel('hours from mid-pulse'); ax.set_ylabel('SAP − baseline [ppt]'); ax.legend(fontsize=8, loc='upper left')
ax.set_title(f'TIC {TIC}: {ne} epochs folded on P = {P:.4f} d (1-h bins)', fontsize=10)
ax = axs[1]
if alld:
    dt_ = np.concatenate([a[0] for a in alld]) * 24; df_ = np.concatenate([a[1] for a in alld])
    bi = np.floor((dt_ + 30) / bw).astype(int); ub = np.unique(bi)
    ax.plot(dt_, df_ * 1e3, '.', ms=1.5, color='0.75')
    ax.errorbar([dt_[bi == u].mean() for u in ub], [df_[bi == u].mean() * 1e3 for u in ub],
                [df_[bi == u].std() * 1e3 / np.sqrt((bi == u).sum()) for u in ub], fmt='o', color='C0', ms=4)
    ax.plot(tt, ob.ld_pulse(tt / 24, 0, D0, A0, abs(b), U1, U2) * 1e3, 'r-', lw=1.2)
ax.set_xlim(-28, 28); ax.set_ylim(-0.8, 1.8); ax.axhline(0, color='k', lw=0.4)
ax.set_xlabel('hours from mid-pulse'); ax.set_ylabel('QLP detrended flux (KSPSAP/DET) − baseline [ppt]')
ax.set_title('same epochs, QLP\'s own detrended flux (independent detrending)', fontsize=10)
ax = axs[2]
nn = np.array([t['n'] for t in tab])
ax.errorbar(nn, amps, errs, fmt='ko', label='QLP SAP')
if all('det_ppm' in t for t in tab):
    ax.errorbar(nn + 0.25, [t['det_ppm'] for t in tab], [t['det_err'] for t in tab], fmt='s', color='C0', ms=4, label='QLP detrended')
ax.axhline(wm, color='r', lw=1, label=f'weighted mean {wm:.0f} ppm')
ax.axhline(0, color='k', lw=0.4)
ax.set_xlabel('epoch number n'); ax.set_ylabel('pulse amplitude A0 [ppm]'); ax.legend(fontsize=8)
ax.set_title(f'per-epoch amplitude (shape fixed); χ² for constancy = {chi_c:.1f}/{len(amps)-1}', fontsize=10)
plt.tight_layout()
fn2 = os.path.join(cfg.BASE, f'cand_TIC{TIC}_fold.png'); plt.savefig(fn2, dpi=100); plt.close(fig)
json.dump(dict(tic=TIC, T0=T0, P=P, D0_h=D0, b=abs(b), A0=A0, A0_err=A0_err, perr=perr.tolist(), chi2=chi2, red=red,
               dchi2=chi2_0 - chi2, nsig=float(np.sqrt((chi2_0 - chi2) / red)), peak=peak, chord_h=dur, epochs=tab,
               wmean_ppm=float(wm), chi2_const=chi_c, quad_snr=float(np.sqrt(np.sum((amps / errs) ** 2))), profile=prof_out),
          open(os.path.join(cfg.CACHE, f'cand_TIC{TIC}.json'), 'w'), indent=1, default=float)
print('wrote', fn1, fn2)

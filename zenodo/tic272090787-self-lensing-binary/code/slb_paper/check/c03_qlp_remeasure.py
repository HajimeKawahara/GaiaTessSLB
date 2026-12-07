"""Independent re-measurement from the QLP light curves (SAP_FLUX, QUALITY == 0) of
 (1) the mean pulse amplitude, (2) the occultation depth and its time offset from phase 0.5.
Method: per-epoch window +-1 d, polynomial baseline (order 1-3 by BIC) fitted together with a fixed-shape template by
linear least squares; red noise from the same fit at event-free positions of all QLP sectors (beta factor); common-parameter
global fit; errors from beta-inflated chi2 AND from the epoch-to-epoch scatter / jackknife.
Run: python -I c03_qlp_remeasure.py      Output: c03_qlp_remeasure.json, c03_qlp_fold.png"""
import glob
import json
import os
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LC = '/PROJECT_ROOT/discovery/gaia_tess/lc/787/'
HERE = os.path.dirname(os.path.abspath(__file__))
T0, P = 1488.75912, 79.603022          # adopted ephemeris, used to place windows only
PULSE_N = [0, 2, 7, 8, 9, 10, 11, 20, 28, 30, 31]
OCC_N = [1.5, 9.5, 10.5, 20.5, 28.5, 29.5]
TCH = 4.80 / 24.0                       # chord duration [d]
B = 0.60
U1, U2 = 0.35, 0.24
WIN = 1.0

# ------------------------------------------------------------------ data
segs = []
for f in sorted(glob.glob(LC + 'qlp_s*_272090787.fits')):
    with fits.open(f) as h:
        d = h[1].data
        t, fl, q = np.array(d['TIME'], float), np.array(d['SAP_FLUX'], float), np.array(d['QUALITY'])
        sec = h[0].header.get('SECTOR')
    ok = np.isfinite(t) & np.isfinite(fl) & (q == 0)
    t, fl = t[ok], fl[ok]
    if len(t) < 50:
        continue
    cad = np.median(np.diff(t))
    brk = np.where(np.diff(t) > 0.1)[0] + 1
    for tt, ff in zip(np.split(t, brk), np.split(fl, brk)):
        if len(tt) > 30:
            keep = tt > tt[0] + 0.1          # drop 0.1 d of settling after a gap
            segs.append(dict(sec=sec, t=tt[keep], f=ff[keep] / np.median(ff[keep]), cad=cad))


def window(tc):
    for s in segs:
        if s['t'][0] < tc < s['t'][-1]:
            m = np.abs(s['t'] - tc) < WIN
            return s['t'][m] - tc, s['f'][m], s['cad'], s['sec']
    return None


def ld_template(x, cad):
    """K-normalised pulse shape I(r)/<I> along a chord with impact parameter B, averaged over the exposure."""
    sub = (np.arange(7) - 3) / 7.0 * cad
    xs = x[:, None] + sub[None, :]
    xi = xs / (TCH / 2) * np.sqrt(1 - B ** 2)
    r2 = xi ** 2 + B ** 2
    mu = np.sqrt(np.clip(1 - r2, 0, None))
    s = (1 - U1 * (1 - mu) - U2 * (1 - mu) ** 2) / (1 - U1 / 3 - U2 / 6)
    return np.where(r2 < 1, s, 0.0).mean(axis=1)


def box_template(x, cad):
    sub = (np.arange(7) - 3) / 7.0 * cad
    return -(np.abs(x[:, None] + sub[None, :]) < TCH / 2).astype(float).mean(axis=1)


def fit_one(x, y, tmpl, order=None):
    """linear LSQ: polynomial + A * template; returns A, formal sigma, rms, order, chi2-ready pieces"""
    best = None
    for k in ([order] if order is not None else [1, 2, 3]):
        A = np.vander(x, k + 1)
        A = np.column_stack([A, tmpl])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        n, p = len(y), A.shape[1]
        rss = float(res @ res)
        bic = n * np.log(rss / n) + p * np.log(n)
        if best is None or bic < best['bic']:
            cov = np.linalg.inv(A.T @ A) * rss / (n - p)
            best = dict(bic=bic, amp=coef[-1], sig=np.sqrt(cov[-1, -1]), rms=np.sqrt(rss / (n - p)), order=k, res=res, base=A[:, :-1] @ coef[:-1])
    return best


def usable(w, tmpl_fn, min_in=4):
    if w is None:
        return False
    x, y, cad, sec = w
    n_exp = 2 * WIN / cad
    tm = tmpl_fn(x, cad)
    return (len(x) > 0.6 * n_exp) and (np.sum(np.abs(tm) > 0) >= min_in) and (x.min() < -0.35) and (x.max() > 0.35)


# ------------------------------------------------------------------ null positions (event-free)
events = [T0 + n * P for n in np.arange(-2, 40, 0.5)]
null_centres = []
for s in segs:
    for tc in np.arange(s['t'][0] + 0.6, s['t'][-1] - 0.6, 0.5):
        if min(abs(tc - e) for e in events) > 0.7:
            null_centres.append(tc)


def null_scan(tmpl_fn):
    z, amps, secs = [], [], []
    for tc in null_centres:
        w = window(tc)
        if not usable(w, tmpl_fn):
            continue
        x, y, cad, sec = w
        r = fit_one(x, y, tmpl_fn(x, cad))
        z.append(r['amp'] / r['sig']); amps.append(r['amp']); secs.append(sec)
    z, amps = np.array(z), np.array(amps)
    beta = 1.4826 * np.median(np.abs(z - np.median(z)))
    return dict(n=len(z), beta_mad=float(beta), beta_std=float(np.std(z)), amp_null_mean_ppm=float(np.mean(amps) * 1e6),
                amp_null_std_ppm=float(np.std(amps) * 1e6), amp_null_mad_ppm=float(1.4826 * np.median(np.abs(amps - np.median(amps))) * 1e6)), np.array(amps), np.array(secs)


out = {}
# ------------------------------------------------------------------ pulses
null_p, _, _ = null_scan(ld_template)
beta_p = max(1.0, null_p['beta_std'])
rows = []
for n in PULSE_N:
    w = window(T0 + n * P)
    if not usable(w, ld_template):
        rows.append(dict(n=n, used=False)); continue
    x, y, cad, sec = w
    tm = ld_template(x, cad)
    r = fit_one(x, y, tm)
    rows.append(dict(n=n, used=True, sector=int(sec), cad_s=float(cad * 86400), n_pts=len(x), n_in=int(np.sum(tm > 0)), order=r['order'],
                     K_ppm=float(r['amp'] * 1e6), sig_formal=float(r['sig'] * 1e6), sig_beta=float(r['sig'] * beta_p * 1e6), rms_ppm=float(r['rms'] * 1e6)))
u = [r for r in rows if r['used']]
K = np.array([r['K_ppm'] for r in u]); e = np.array([r['sig_beta'] for r in u])
wm = np.sum(K / e ** 2) / np.sum(1 / e ** 2); we = 1 / np.sqrt(np.sum(1 / e ** 2))
chi2 = float(np.sum((K - wm) ** 2 / e ** 2))
sem = float(np.std(K, ddof=1) / np.sqrt(len(K)))
ok2 = np.array([r['n'] not in (7, 28) for r in u])
wm2 = np.sum(K[ok2] / e[ok2] ** 2) / np.sum(1 / e[ok2] ** 2); we2 = 1 / np.sqrt(np.sum(1 / e[ok2] ** 2))
ldpk = float((1 - U1 * (1 - np.sqrt(1 - B ** 2)) - U2 * (1 - np.sqrt(1 - B ** 2)) ** 2) / (1 - U1 / 3 - U2 / 6))
out['pulse'] = dict(null=null_p, beta_used=beta_p, epochs=rows, K_weighted_ppm=float(wm), K_err_beta_ppm=float(we), chi2=chi2, dof=len(K) - 1,
                    K_unweighted_ppm=float(K.mean()), K_err_scatter_ppm=sem, K_err_adopted_ppm=float(max(we * max(1, np.sqrt(chi2 / (len(K) - 1))), sem)),
                    K_without_S27_S88_ppm=float(wm2), K_without_S27_S88_err=float(we2),
                    peak_ppm=float(wm * ldpk), limb_factor=ldpk,
                    analysts=dict(K_aRprior=974, K_err=59, peak=1064, peak_err=61, qlp_shift_peak=14.5))
print('PULSE null: n=%d beta(std)=%.2f beta(mad)=%.2f, null amp mean %.0f std %.0f ppm' % (null_p['n'], null_p['beta_std'], null_p['beta_mad'], null_p['amp_null_mean_ppm'], null_p['amp_null_std_ppm']))
for r in u:
    print('  n=%-4s S%-3d cad %4.0f s  n_in %3d  ord %d  K = %6.0f +- %4.0f (formal %4.0f) ppm' % (r['n'], r['sector'], r['cad_s'], r['n_in'], r['order'], r['K_ppm'], r['sig_beta'], r['sig_formal']))
print('  not usable:', [r['n'] for r in rows if not r['used']])
p = out['pulse']
print('PULSE K (QLP, own): weighted %.0f +- %.0f (beta) ppm, chi2 %.1f/%d; unweighted %.0f +- %.0f (scatter); adopted err %.0f; without S27,S88 %.0f +- %.0f; peak %.0f ppm   [analysts K 974 +- 59, peak 1064 +- 61]' % (
    p['K_weighted_ppm'], p['K_err_beta_ppm'], chi2, len(K) - 1, p['K_unweighted_ppm'], sem, p['K_err_adopted_ppm'], wm2, we2, p['peak_ppm']))

# ------------------------------------------------------------------ occultations
null_o, _, _ = null_scan(box_template)
beta_o = max(1.0, null_o['beta_std'])
occ = []
for n in OCC_N:
    w = window(T0 + n * P)
    if not usable(w, box_template):
        occ.append(dict(n=n, used=False)); continue
    x, y, cad, sec = w
    r = fit_one(x, y, box_template(x, cad))
    occ.append(dict(n=n, used=True, sector=int(sec), cad=cad, x=x, y=y, order=r['order'], rms=r['rms'], depth0=r['amp'] * 1e6, sig0=r['sig'] * beta_o * 1e6))
uo = [o for o in occ if o['used']]


def global_fit(eps, delta, tfn=None, beta=None):
    """common box depth at common offset delta [d]; per-epoch polynomial baselines; returns depth, sigma, chi2 (beta-inflated)"""
    tfn = tfn or box_template
    beta = beta or beta_o
    blocks, ys, ws, tms = [], [], [], []
    for o in eps:
        blocks.append(np.vander(o['x'], o['order'] + 1)); ys.append(o['y']); ws.append(np.full(len(o['x']), 1.0 / (o['rms'] * beta)))
        tms.append(tfn(o['x'] - delta, o['cad']))
    ncol = sum(b.shape[1] for b in blocks) + 1
    A = np.zeros((sum(len(y) for y in ys), ncol)); r0 = c0 = 0
    for b, tm in zip(blocks, tms):
        A[r0:r0 + len(b), c0:c0 + b.shape[1]] = b; A[r0:r0 + len(b), -1] = tm; r0 += len(b); c0 += b.shape[1]
    y = np.concatenate(ys); w = np.concatenate(ws)
    Aw, yw = A * w[:, None], y * w
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    res = yw - Aw @ coef
    cov = np.linalg.inv(Aw.T @ Aw)
    return coef[-1] * 1e6, np.sqrt(cov[-1, -1]) * 1e6, float(res @ res)


grid = np.arange(-150, 181, 3.0)


def scan(eps):
    c = np.array([global_fit(eps, g / 1440.0)[2] for g in grid])
    i = int(np.argmin(c))
    # parabola through the minimum for a sub-grid estimate
    if 0 < i < len(grid) - 1:
        pp = np.polyfit(grid[i - 1:i + 2], c[i - 1:i + 2], 2); best = -pp[1] / (2 * pp[0])
    else:
        best = grid[i]
    inside = grid[c < c.min() + 1.0]
    return best, c, (inside.min(), inside.max())


best, chi, (lo, hi) = scan(uo)
d_best, s_best, _ = global_fit(uo, best / 1440.0)
d_zero, s_zero, c_zero = global_fit(uo, 0.0)
d_ana, s_ana, c_ana = global_fit(uo, 27.6 / 1440.0)
jk_off, jk_dep = [], []
for i in range(len(uo)):
    sub = uo[:i] + uo[i + 1:]
    b_i, _, _ = scan(sub)
    jk_off.append(b_i); jk_dep.append(global_fit(sub, 27.6 / 1440.0)[0])
nj = len(uo)
jk_off, jk_dep = np.array(jk_off), np.array(jk_dep)
jk_off_err = float(np.sqrt((nj - 1) / nj * np.sum((jk_off - jk_off.mean()) ** 2)))
jk_dep_err = float(np.sqrt((nj - 1) / nj * np.sum((jk_dep - jk_dep.mean()) ** 2)))
# per-epoch depths at the adopted offset (for scatter)
pe = []
for o in uo:
    r = fit_one(o['x'], o['y'], box_template(o['x'] - 27.6 / 1440.0, o['cad']), order=o['order'])
    pe.append((o['n'], o['sector'], r['amp'] * 1e6, r['sig'] * beta_o * 1e6))
dd = np.array([q[2] for q in pe]); ee = np.array([q[3] for q in pe])
out['occultation'] = dict(null=null_o, beta_used=beta_o, n_epochs=nj,
                          per_epoch_at_27p6=[dict(n=q[0], sector=q[1], depth_ppm=float(q[2]), err_ppm=float(q[3])) for q in pe],
                          depth_at_best_ppm=float(d_best), depth_err_beta_ppm=float(s_best), depth_at_27p6_ppm=float(d_ana), depth_at_zero_offset_ppm=float(d_zero),
                          depth_err_jackknife_ppm=jk_dep_err, depth_err_scatter_ppm=float(np.std(dd, ddof=1) / np.sqrt(nj)),
                          offset_best_min=float(best), offset_dchi2_1_interval_min=[float(lo), float(hi)], offset_err_jackknife_min=jk_off_err,
                          jackknife_offsets_min=[float(v) for v in jk_off],
                          dchi2_zero_offset=float(c_zero - chi.min()), dchi2_at_27p6=float(c_ana - chi.min()),
                          chi2_grid=dict(offset_min=grid.tolist(), dchi2=(chi - chi.min()).tolist()),
                          analysts=dict(depth=513, depth_err=61, offset=27.6, offset_stat=7.7, offset_sys=11.2, qlp_shift_depth=29.5))
o_ = out['occultation']
print('OCC null: n=%d beta(std)=%.2f beta(mad)=%.2f, null depth mean %.0f std %.0f ppm' % (null_o['n'], null_o['beta_std'], null_o['beta_mad'], null_o['amp_null_mean_ppm'], null_o['amp_null_std_ppm']))
for q in pe:
    print('  n=%-5s S%-3d depth(at +27.6 min) = %5.0f +- %4.0f ppm' % q)
print('  not usable:', [o['n'] for o in occ if not o['used']])
print('OCC depth (QLP, own): %.0f +- %.0f (beta) +- %.0f (jackknife) ppm at best offset; %.0f at +27.6 min; %.0f at 0   [analysts 513 +- 61]' % (d_best, s_best, jk_dep_err, d_ana, d_zero))
print('OCC offset: best %+.1f min; dchi2<1: [%+.0f, %+.0f]; jackknife err %.1f min; jackknife values %s; dchi2(0)=%.1f dchi2(27.6)=%.2f   [analysts +27.6 +-7.7 +-11.2]' % (
    best, lo, hi, jk_off_err, np.round(jk_off, 0).tolist(), o_['dchi2_zero_offset'], o_['dchi2_at_27p6']))


# ------------------------------------------------------------------ common time shift of the pulses relative to the adopted ephemeris
pl = []
for n in PULSE_N:
    w = window(T0 + n * P)
    if not usable(w, ld_template):
        continue
    x, y, cad, sec = w
    r = fit_one(x, y, ld_template(x, cad))
    pl.append(dict(n=n, x=x, y=y, cad=cad, order=r['order'], rms=r['rms']))
gp = np.arange(-60, 61, 2.0)
cp = np.array([global_fit(pl, g / 1440.0, tfn=ld_template, beta=beta_p)[2] for g in gp])
i = int(np.argmin(cp)); pp = np.polyfit(gp[i - 1:i + 2], cp[i - 1:i + 2], 2); bp = -pp[1] / (2 * pp[0])
ins = gp[cp < cp.min() + 1]
jk = []
for k in range(len(pl)):
    sub = pl[:k] + pl[k + 1:]
    cc = np.array([global_fit(sub, g / 1440.0, tfn=ld_template, beta=beta_p)[2] for g in gp]); jk.append(gp[int(np.argmin(cc))])
jk = np.array(jk); jke = float(np.sqrt((len(jk) - 1) / len(jk) * np.sum((jk - jk.mean()) ** 2)))
Kc, Kce, _ = global_fit(pl, 0.0, tfn=ld_template, beta=beta_p)
out['pulse']['common_shift_min'] = dict(best=float(bp), dchi2_1=[float(ins.min()), float(ins.max())], jackknife_err=jke, K_common_ppm=float(Kc), K_common_err_ppm=float(Kce))
out['occultation']['offset_minus_pulse_shift_min'] = float(best - bp)
print('PULSE common shift vs analysts ephemeris: %+.1f min, dchi2<1 [%+.0f, %+.0f], jackknife %.1f min; global common K = %.0f +- %.0f ppm' % (bp, ins.min(), ins.max(), jke, Kc, Kce))
print('OCC offset relative to my own pulse timing: %+.1f min' % (best - bp))

# ------------------------------------------------------------------ figure: folded residuals
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, eps_n, tfn, lab in [(ax[0], PULSE_N, ld_template, 'pulse'), (ax[1], OCC_N, box_template, 'occultation')]:
    X, Y = [], []
    for n in eps_n:
        w = window(T0 + n * P)
        if not usable(w, tfn):
            continue
        x, y, cad, sec = w
        r = fit_one(x, y, tfn(x, cad))
        X.append(x); Y.append((y - r['base']) * 1e6)
    X, Y = np.concatenate(X) * 24, np.concatenate(Y)
    bins = np.arange(-12, 12.01, 0.5); xc = 0.5 * (bins[1:] + bins[:-1])
    ib = np.digitize(X, bins) - 1
    ym = np.array([Y[ib == i].mean() if np.sum(ib == i) > 3 else np.nan for i in range(len(xc))])
    ys = np.array([Y[ib == i].std() / np.sqrt(np.sum(ib == i)) if np.sum(ib == i) > 3 else np.nan for i in range(len(xc))])
    a.errorbar(xc, ym, ys, fmt='o', ms=3, color='k')
    a.axhline(0, color='0.6', lw=0.5); a.axvline(0, color='0.6', lw=0.5)
    a.set_xlabel('time from predicted mid-%s (phase %s) [h]' % (lab, '0' if lab == 'pulse' else '0.5')); a.set_ylabel('QLP SAP relative flux - baseline [ppm]')
    a.set_title('checker fold, QLP, %s (30-min bins)' % lab)
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'c03_qlp_fold.png'), dpi=110)
json.dump(out, open(os.path.join(HERE, 'c03_qlp_remeasure.json'), 'w'), indent=1, default=float)

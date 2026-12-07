"""s05_rotation.py -- rotation period of TIC 272090787: 7.4 d or 14.8 d?

Data (all read-only): SPOC 2-min SAP/PDCSAP (S3,4,6,7,10,11,12,13), QLP SAP (all sectors on disk),
ASAS-3 V band (downloaded to cache/ground by hand-run curl; URL in the paper notes).
Methods, chosen to differ from the earlier per-sector Lomb-Scargle (harden/refute_A_astrophysics/s13_rotation.py):
  1. harmonic regression with free per-sector flux offsets: at each trial period P fit
     y = sum_s c_s + A1 sin/cos(2 pi t/P) + A2 sin/cos(4 pi t/P); compare fundamental and first-harmonic amplitudes;
  2. gap-aware autocorrelation function of multi-sector stretches: peak heights at k x 7.4 d;
  3. odd/even test: fold on 7.4 d and compare alternate cycles;
  4. test against the TESS orbital period (13.7 d): power at 13.7 d and behaviour in PDCSAP;
  5. ASAS-3 V-band periodogram by season as an instrument-independent check.
Outputs: data/rotation.json, fig/fig_rotation.{pdf,png}, fig/rotation_stretches.png (diagnostic).
Run: python -I s05_rotation.py

Optional switches (environment variables; without them the script writes exactly the files named above):
 SLB_STYLE=apj   AAS graphics rules for fig_rotation: figure at its printed size (6.40 in), no stroke below 0.5 pt, units as
                 in the ApJ manuscript (days, minute), and solid / dashed / dash-dotted curves in the two lower panels.
                 Writes f5.pdf/.png (200 dpi) to ms/slb_apj/figs_apj; data/rotation.json and the diagnostic figure are not
                 rewritten.  The analysis is the same code path, so no plotted number differs from the default style.
 SLB_OUT=<dir>   every file of this run (json and figures) goes to <dir> instead (no data/ and fig/ subfolders).
"""
import os, glob, json
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/PROJECT_ROOT/discovery'
T0, PORB = 1488.7630, 79.60280
RNG = np.random.default_rng(20261115)
SLB_STYLE, SLB_OUT = os.environ.get('SLB_STYLE', 'aa'), os.environ.get('SLB_OUT', '')
if SLB_STYLE not in ('aa', 'apj'):
    raise SystemExit("SLB_STYLE must be 'aa' (default) or 'apj'")
SLB_APJ = SLB_STYLE == 'apj'
SLB_FIGDIR = SLB_OUT or ('/PROJECT_ROOT/ms/slb_apj/figs_apj' if SLB_APJ else os.path.join(HERE, 'fig'))
SLB_TABDIR = SLB_OUT or (None if SLB_APJ else os.path.join(HERE, 'data'))       # None: rotation.json is not written
os.makedirs(SLB_FIGDIR, exist_ok=True)


def sty(aa, apj):
    """value for the default (A&A) style or for the ApJ style"""
    return apj if SLB_APJ else aa


def mask_events(t, half=0.25):
    """mask the lensing pulses and occultations (+-6 h) so they do not enter the rotation statistics"""
    ph = ((t - T0) / PORB) % 1.0
    d1 = np.minimum(ph, 1 - ph) * PORB
    d2 = np.abs(ph - 0.5) * PORB
    return (d1 > half) & (d2 > half)


def binlc(t, f, dt):
    k = np.floor((t - t.min()) / dt).astype(int)
    u, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    tb = np.bincount(inv, t) / cnt
    fb = np.bincount(inv, f) / cnt
    ok = cnt >= max(1, 0.3 * np.median(cnt))
    return tb[ok], fb[ok]


def load_2min(sector, col='SAP_FLUX'):
    fn = glob.glob(ROOT + '/harden/extend_followup_coverage/dl/mast/tess*-s%04d-0000000272090787-*-s_lc.fits' % sector)
    if not fn:
        return None
    h = fits.open(fn[0]); d = h[1].data
    m = (d['QUALITY'] == 0) & np.isfinite(d[col]) & np.isfinite(d['TIME'])
    t, f = np.array(d['TIME'][m], float), np.array(d[col][m], float)
    crowd = h[1].header.get('CROWDSAP', 1.0)
    if col == 'SAP_FLUX':   # remove the constant diluting flux so that amplitudes are those of the target
        f = f - (1 - crowd) * np.median(f)
    m = mask_events(t)
    t, f = binlc(t[m], f[m], 1 / 24.)
    return t, f / np.median(f)


def load_qlp(sector):
    fn = ROOT + '/gaia_tess/lc/787/qlp_s%04d_272090787.fits' % sector
    if not os.path.exists(fn):
        return None
    d = fits.open(fn)[1].data
    m = (d['QUALITY'] == 0) & np.isfinite(d['SAP_FLUX']) & np.isfinite(d['TIME'])
    t, f = np.array(d['TIME'][m], float), np.array(d['SAP_FLUX'][m], float)
    m = mask_events(t)
    t, f = binlc(t[m], f[m], 1 / 24.)
    return t, f / np.median(f)


def sigclip(t, f, w=49, ns=5):
    """running-median clip of isolated outliers (flares, momentum dumps)"""
    from scipy.ndimage import median_filter
    med = median_filter(f, size=w, mode='nearest')
    r = f - med
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    ok = np.abs(r) < ns * max(s, 1e-5)
    return t[ok], f[ok]


def harmfit(t, y, sid, P, nh=2):
    """linear LSQ: per-sector constants + nh harmonics.  Returns amplitudes (per harmonic), chi2, offsets, model."""
    us = np.unique(sid)
    cols = [(sid == s).astype(float) for s in us]
    for k in range(1, nh + 1):
        cols += [np.sin(2 * np.pi * k * t / P), np.cos(2 * np.pi * k * t / P)]
    A = np.array(cols).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    mod = A @ c
    amps = [float(np.hypot(c[len(us) + 2 * k], c[len(us) + 2 * k + 1])) for k in range(nh)]
    return amps, float(np.sum((y - mod) ** 2)), dict(zip(us.tolist(), c[:len(us)].tolist())), mod


def periodogram(t, y, sid, periods, nh):
    us = np.unique(sid)
    A0 = np.array([(sid == s).astype(float) for s in us]).T
    c0, *_ = np.linalg.lstsq(A0, y, rcond=None)
    chi0 = np.sum((y - A0 @ c0) ** 2)
    pw = np.array([1 - harmfit(t, y, sid, P, nh)[1] / chi0 for P in periods])
    return pw


def acf_gaps(t, y, dt=2 / 24., maxlag=40.0):
    """autocorrelation on a uniform grid ignoring missing samples (no interpolation across gaps)"""
    n = int(np.ceil((t.max() - t.min()) / dt)) + 1
    g = np.full(n, np.nan)
    idx = np.round((t - t.min()) / dt).astype(int)
    s = np.bincount(idx, y, minlength=n); c = np.bincount(idx, minlength=n)
    g[c > 0] = s[c > 0] / c[c > 0]
    g = g - np.nanmean(g)
    K = int(min(maxlag, 0.6 * (t.max() - t.min())) / dt)
    lags = np.arange(K) * dt
    r = np.full(K, np.nan)
    for k in range(K):
        a, b = g[:n - k], g[k:]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() > 50:
            r[k] = np.sum(a[m] * b[m]) / np.sqrt(np.sum(a[m] ** 2) * np.sum(b[m] ** 2))
    return lags, r


def peak_near(x, y, x0, w):
    m = (x > x0 - w) & (x < x0 + w) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan, np.nan
    i = np.argmax(y[m]); xi = x[m]; yi = y[m]
    if 0 < i < len(xi) - 1:
        a, b, c = yi[i - 1], yi[i], yi[i + 1]
        dx = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
        return float(xi[i] + dx * (xi[1] - xi[0])), float(b)
    return float(xi[i]), float(yi[i])     # edge: not a true local maximum


# ------------------------------------------------------------------ load
QLP_SECTORS = sorted(int(os.path.basename(f)[5:9]) for f in glob.glob(ROOT + '/gaia_tess/lc/787/qlp_s*_272090787.fits'))
lc = {}
for s in [3, 4, 6, 7, 10, 11, 12, 13]:
    for col, tag in [('SAP_FLUX', '2min_sap'), ('PDCSAP_FLUX', '2min_pdc')]:
        r = load_2min(s, col)
        if r is not None:
            lc[(tag, s)] = sigclip(*r)
for s in QLP_SECTORS:
    r = load_qlp(s)
    if r is not None:
        lc[('qlp', s)] = sigclip(*r)
print('QLP sectors:', QLP_SECTORS)

STRETCH = {
    'S3-4 (2 min)': ('2min_sap', [3, 4]), 'S6-7 (2 min)': ('2min_sap', [6, 7]),
    'S10-13 (2 min)': ('2min_sap', [10, 11, 12, 13]),
    'S33-34 (QLP)': ('qlp', [33, 34]), 'S36-39 (QLP)': ('qlp', [36, 37, 38, 39]),
    'S63-67 (QLP)': ('qlp', [63, 64, 65, 66, 67]), 'S87-88 (QLP)': ('qlp', [87, 88]),
    'S93-94 (QLP)': ('qlp', [93, 94]),
    # same epochs, other reductions, for the systematics comparison
    'S10-13 (2 min PDCSAP)': ('2min_pdc', [10, 11, 12, 13]), 'S10-13 (QLP)': ('qlp', [10, 11, 12, 13]),
    'S6-7 (2 min PDCSAP)': ('2min_pdc', [6, 7]), 'S3-4 (2 min PDCSAP)': ('2min_pdc', [3, 4]),
}
PGRID = np.exp(np.linspace(np.log(2.0), np.log(40.0), 900))
out = {'stretches': {}, 'per_sector': []}


def get_stretch(tag, secs):
    T, Y, S = [], [], []
    for s in secs:
        if (tag, s) in lc:
            t, f = lc[(tag, s)]
            T.append(t); Y.append(f); S.append(np.full(len(t), s))
    return np.concatenate(T), np.concatenate(Y), np.concatenate(S)


stitched = {}
for name, (tag, secs) in STRETCH.items():
    t, y, sid = get_stretch(tag, secs)
    span = t.max() - t.min()
    # 1. two-harmonic periodogram with per-sector offsets -> best fundamental in 10-20 d and in 5-10 d
    pw2 = periodogram(t, y, sid, PGRID, 2)
    pw1 = periodogram(t, y, sid, PGRID, 1)
    m_long = (PGRID > 10.5) & (PGRID < 20)
    P2 = PGRID[m_long][np.argmax(pw2[m_long])]
    fine = np.linspace(P2 * 0.93, P2 * 1.07, 141)
    P2 = fine[np.argmax(periodogram(t, y, sid, fine, 2))]
    amps, chi2, offs, mod = harmfit(t, y, sid, P2, 2)
    # single-sinusoid best periods in the two windows
    m_s = (PGRID > 5.5) & (PGRID < 9.5)
    P1_short, pw_short = PGRID[m_s][np.argmax(pw1[m_s])], pw1[m_s].max()
    P1_long, pw_long = PGRID[m_long][np.argmax(pw1[m_long])], pw1[m_long].max()
    pw_orbit = float(np.interp(13.7, PGRID, pw1))
    # stitched curve: remove fitted sector offsets
    ys = y.copy()
    for s, c in offs.items():
        ys[sid == s] += (1.0 - c)
    stitched[name] = (t, ys, sid)
    # 2. ACF
    lags, r = acf_gaps(t, ys)
    pk = {}
    for k in (1, 2, 3, 4):
        pk[k] = peak_near(lags, r, k * P2 / 2, 0.22 * P2)
    # 3. odd/even test at P2/2: amplitude of the component with period P2 that is NOT periodic with P2/2
    #    = fundamental amplitude A1; uncertainty by block bootstrap of the residuals (block = P2/2 cycles kept together
    #    would hide the effect; use 3-day blocks) -- an optimistic error, see cross-stretch scatter for the real one.
    res = y - mod
    blk = np.floor((t - t.min()) / 3.0).astype(int); ub = np.unique(blk)
    a1b = []
    for _ in range(300):
        yb = mod.copy()
        pick = RNG.choice(ub, len(ub))
        for b, src in zip(ub, pick):
            mb = blk == b; ms = blk == src
            rr = res[ms]
            yb[mb] += np.resize(rr, mb.sum())
        a1b.append(harmfit(t, yb, sid, P2, 2)[0])
    a1b = np.array(a1b)
    rv = np.percentile(ys, 95) - np.percentile(ys, 5)
    out['stretches'][name] = dict(
        sectors=secs, span_d=float(span), P_fund_2harm_d=float(P2), A1_fund_pct=amps[0] * 100, A2_harm_pct=amps[1] * 100,
        A1_err_boot_pct=float(a1b[:, 0].std() * 100), A2_err_boot_pct=float(a1b[:, 1].std() * 100),
        ratio_A1_A2=amps[0] / amps[1], frac_var_explained_2harm=float(1 - chi2 / np.sum((y - np.mean(y)) ** 2)),
        P_single_5p5_9p5_d=float(P1_short), power_single_short=float(pw_short),
        P_single_10p5_20_d=float(P1_long), power_single_long=float(pw_long), power_single_at_13p7=pw_orbit,
        acf_peaks={str(k): pk[k] for k in pk}, Rvar_95_5_pct=float(rv * 100))
    o = out['stretches'][name]
    print('%-24s span %5.1f d  P2h=%.2f  A1=%.3f+-%.3f%%  A2=%.3f+-%.3f%%  LS1: short %.2f (%.2f) long %.2f (%.2f) @13.7 %.2f  '
          'ACF pk: %s' % (name, span, P2, o['A1_fund_pct'], o['A1_err_boot_pct'], o['A2_harm_pct'], o['A2_err_boot_pct'],
                          P1_short, pw_short, P1_long, pw_long, pw_orbit,
                          ' '.join('%.1f:%.2f' % pk[k] for k in pk)))

# per-sector variability amplitude (all QLP sectors) and single-sector preferred period
for s in QLP_SECTORS:
    t, f = lc[('qlp', s)]
    sid = np.full(len(t), s)
    pg = np.exp(np.linspace(np.log(3), np.log(25), 300))
    pw = periodogram(t, f, sid, pg, 1)
    out['per_sector'].append(dict(sector=s, Rvar_95_5_pct=float((np.percentile(f, 95) - np.percentile(f, 5)) * 100),
                                  rms_pct=float(np.std(f) * 100), P_ls_d=float(pg[np.argmax(pw)]), power=float(pw.max())))
rv = np.array([o['Rvar_95_5_pct'] for o in out['per_sector']])
out['Rvar_median_pct'] = float(np.median(rv)); out['Rvar_range_pct'] = [float(rv.min()), float(rv.max())]
out['Rvar_16_84_pct'] = [float(x) for x in np.percentile(rv, [16, 84])]
print('Rvar (95-5 pct) per QLP sector: median %.2f%%, 16-84 %.2f-%.2f, range %.2f-%.2f' % (
    np.median(rv), *np.percentile(rv, [16, 84]), rv.min(), rv.max()))

# ------------------------------------------------------------------ adopted period
main = ['S3-4 (2 min)', 'S6-7 (2 min)', 'S10-13 (2 min)', 'S33-34 (QLP)', 'S36-39 (QLP)', 'S63-67 (QLP)',
        'S87-88 (QLP)', 'S93-94 (QLP)']
P2 = np.array([out['stretches'][k]['P_fund_2harm_d'] for k in main])
Pacf = np.array([out['stretches'][k]['acf_peaks']['2'][0] for k in main])
w = np.array([out['stretches'][k]['span_d'] for k in main])
longm = w > 90
ratio = np.array([out['stretches'][k]['ratio_A1_A2'] for k in main])
acf1 = np.array([out['stretches'][k]['acf_peaks']['1'][1] for k in main])
acf2 = np.array([out['stretches'][k]['acf_peaks']['2'][1] for k in main])
allP = np.concatenate([P2, Pacf[np.isfinite(Pacf)]])
P_ad = float(np.median(allP)); P_sc = float(1.4826 * np.median(np.abs(allP - P_ad)))
P_long = np.concatenate([P2[longm], Pacf[longm]])
out['adopted'] = dict(
    P_rot_d=P_ad, P_rot_scatter_d=P_sc, P_rot_err_of_median_d=P_sc / np.sqrt(len(main)),
    P_from_long_stretches_d=[float(x) for x in P_long], P_long_mean_d=float(np.mean(P_long)), P_long_std_d=float(np.std(P_long, ddof=1)),
    P_2harm_by_stretch=dict(zip(main, P2.tolist())), P_acf_by_stretch=dict(zip(main, Pacf.tolist())),
    n_stretch_fundamental_gt_harmonic=int(np.sum(ratio > 1)), n_stretch=len(main),
    n_stretch_acf_peak_at_P_higher_than_at_half=int(np.sum(acf2 > acf1)),
    ratio_A1_A2_by_stretch=dict(zip(main, ratio.tolist())),
    method='median over 8 multi-sector stretches of (i) best fundamental of a 2-harmonic fit with free sector offsets and '
           '(ii) ACF peak near that period; scatter = 1.4826 MAD across stretches and methods')
print('adopted P = %.2f, scatter %.2f (err of median %.2f); long stretches: %s' % (P_ad, P_sc, P_sc / np.sqrt(len(main)), np.round(P_long, 2)))
print('fundamental > harmonic in %d/%d stretches; ACF(P) > ACF(P/2) in %d/%d' % (np.sum(ratio > 1), len(main), np.sum(acf2 > acf1), len(main)))

# ------------------------------------------------------------------ ASAS-3
def load_asas3():
    fn = os.path.join(HERE, 'cache/ground/asas3_074259-7711.3.txt')
    T, M, E = [], [], []
    for line in open(fn):
        if line.startswith('#') or not line.strip():
            continue
        p = line.split()
        if len(p) < 13 or p[11] not in ('A', 'B'):
            continue
        mags = np.array(p[1:6], float); errs = np.array(p[6:11], float)
        if mags[0] > 29:
            continue
        T.append(float(p[0])); M.append(mags[0]); E.append(errs[0])     # MAG_2 = recommended mid aperture
    return np.array(T), np.array(M), np.array(E)


try:
    ta, ma, ea = load_asas3()
    med = np.median(ma); s = 1.4826 * np.median(np.abs(ma - med))
    ok = np.abs(ma - med) < 4 * s
    ta, ma, ea = ta[ok], ma[ok], ea[ok]
    # seasons: split at gaps > 60 d
    o = np.argsort(ta); ta, ma, ea = ta[o], ma[o], ea[o]
    season = np.concatenate([[0], np.cumsum(np.diff(ta) > 60)])
    keep = np.array([np.sum(season == s) >= 25 for s in season])
    ta, ma, season = ta[keep], ma[keep], season[keep]
    pg = np.exp(np.linspace(np.log(3.0), np.log(40.0), 1500))
    pw1 = periodogram(ta, ma, season, pg, 1)
    # permutation FAP within seasons
    mx = []
    for _ in range(300):
        mp = ma.copy()
        for s in np.unique(season):
            m = season == s
            mp[m] = RNG.permutation(mp[m])
        mx.append(periodogram(ta, mp, season, pg[::3], 1).max())
    mx = np.array(mx)
    i = np.argmax(pw1)
    win = lambda lo, hi: (float(pg[(pg > lo) & (pg < hi)][np.argmax(pw1[(pg > lo) & (pg < hi)])]), float(pw1[(pg > lo) & (pg < hi)].max()))
    out['asas3'] = dict(n=int(len(ta)), n_seasons=int(len(np.unique(season))), rms_mag=float(np.std(ma)),
                        median_err_mag=float(np.median(ea)), P_peak_d=float(pg[i]), power_peak=float(pw1[i]),
                        perm_power_99=float(np.percentile(mx, 99)), perm_power_max=float(mx.max()),
                        fap_peak=float(np.mean(mx >= pw1[i])), best_6_9=win(6, 9), best_12_18=win(12, 18),
                        amp_at_best_12_18_mmag=float(harmfit(ta, ma, season, win(12, 18)[0], 1)[0][0] * 1000),
                        amp_at_best_6_9_mmag=float(harmfit(ta, ma, season, win(6, 9)[0], 1)[0][0] * 1000))
    asas = (ta, ma, season, pg, pw1, mx)
    print('ASAS-3:', json.dumps(out['asas3']))
except Exception as e:  # noqa
    print('ASAS-3 failed', repr(e)); asas = None

if SLB_TABDIR:
    json.dump(out, open(os.path.join(SLB_TABDIR, 'rotation.json'), 'w'), indent=1)

# ------------------------------------------------------------------ figures
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
CB = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000']
LS3 = sty(['-', '-', '-'], ['-', '--', '-.'])       # line styles of the three stretches in the two lower panels
CADLAB = (lambda s_: s_.replace('2 min)', '2 minute)')) if SLB_APJ else (lambda s_: s_)
fig = plt.figure(figsize=sty((7.1, 5.8), (6.40, 5.228)))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25], hspace=0.50, wspace=0.22, left=sty(0.075, 0.088), right=0.985, top=0.985, bottom=sty(0.075, 0.078))     # ApJ: same fonts in a narrower figure need wider margins
for row, name in enumerate(['S10-13 (2 min)', 'S63-67 (QLP)']):
    ax = fig.add_subplot(gs[row, :])
    t, ys, sid = stitched[name]
    P = out['stretches'][name]['P_fund_2harm_d']
    ax.plot(t, (ys - 1) * 100, '.', ms=1.2, color='k', rasterized=True)
    # mark every rotation: full ticks at multiples of P, short at P/2, anchored to the deepest minimum
    tb, fb = binlc(t, ys, 0.5)
    tmin = tb[np.argmin(fb)]
    for k in range(-12, 13):
        x = tmin + k * P
        if t.min() - 1 < x < t.max() + 1:
            ax.axvline(x, color=CB[0], lw=0.8, alpha=0.8)
        x = tmin + (k + 0.5) * P
        if t.min() - 1 < x < t.max() + 1:
            ax.axvline(x, color=CB[1], lw=0.8, ls=':', alpha=0.9)
    ax.set_ylabel('Flux change (%)')
    ax.text(0.008, 0.06, sty('%s, $P$ = %.1f d', '%s, $P$ = %.1f days') % (CADLAB(name).replace('S', 'Sectors ', 1).replace('-', '–'), P), transform=ax.transAxes,
            fontsize=7.5, bbox=dict(fc='w', ec='none', alpha=0.8, pad=1))
    ax.set_xlim(t.min() - 1, t.max() + 1)
    ax.set_xlabel(sty('BJD $-$ 2457000 (d)', 'BJD $-$ 2457000 (days)'))
ax = fig.add_subplot(gs[2, 0])
for i, name in enumerate(['S10-13 (2 min)', 'S36-39 (QLP)', 'S63-67 (QLP)']):
    t, ys, sid = stitched[name]
    lags, r = acf_gaps(t, ys)
    ax.plot(lags, r, color=CB[i], lw=1.1, ls=LS3[i], label=name.replace('S', 'S', 1).replace('-', '–'))
for k in (1, 2, 3, 4):
    ax.axvline(k * P_ad / 2, color='0.5', lw=0.6, ls='--' if k % 2 else '-')
ax.axhline(0, color='0.7', lw=sty(0.5, 0.6))
ax.set_xlim(0, 40); ax.set_xlabel(sty('Lag (d)', 'Lag (days)')); ax.set_ylabel('Autocorrelation')
ax = fig.add_subplot(gs[2, 1])
for i, name in enumerate(['S10-13 (2 min)', 'S36-39 (QLP)', 'S63-67 (QLP)']):
    t, ys, sid = stitched[name]
    ax.plot(PGRID, periodogram(t, ys, sid, PGRID, 1), color=CB[i], lw=1.1, ls=LS3[i], label='Sectors ' + CADLAB(name)[1:].replace('-', '\u2013'))
ax.legend(loc='upper left', frameon=False, handlelength=sty(1.4, 2.0))      # ApJ: long enough to show the dash patterns
ax.axvline(P_ad, color='0.5', lw=0.6); ax.axvline(P_ad / 2, color='0.5', lw=0.6, ls='--')
ax.axvline(13.7, color=CB[3], lw=0.6, ls=':')
ax.set_xscale('log'); ax.set_xlim(2, 40); ax.set_xticks([2, 3, 5, 7.4, 10, 14.8, 20, 30, 40]); ax.set_xticklabels(['2', '3', '5', '7.4', '10', '14.8', '20', '30', '40'])
ax.set_xlabel(sty('Period (d)', 'Period (days)')); ax.set_ylabel('Variance fraction')
_stem = os.path.join(SLB_FIGDIR, sty('fig_rotation', 'f5'))
fig.savefig(_stem + '.pdf', dpi=300); fig.savefig(_stem + '.png', dpi=200)
plt.close(fig)
if SLB_APJ:
    print('ApJ-style f5 written'); raise SystemExit(0)

# diagnostic: all main stretches
fig, axs = plt.subplots(len(main), 1, figsize=(11, 2.0 * len(main)))
for ax, name in zip(axs, main):
    t, ys, sid = stitched[name]
    P = out['stretches'][name]['P_fund_2harm_d']
    ax.plot(t, (ys - 1) * 100, 'k.', ms=1.5)
    amps, chi2, offs, mod = harmfit(t, ys, sid, P, 2)
    ax.plot(t, (mod - 1) * 100 - (np.mean(list(offs.values())) - 1) * 100, '-', color='r', lw=0.6)
    tb, fb = binlc(t, ys, 0.5); tmin = tb[np.argmin(fb)]
    for k in range(-12, 13):
        ax.axvline(tmin + k * P, color='b', lw=0.5); ax.axvline(tmin + (k + 0.5) * P, color='orange', lw=0.5, ls=':')
    ax.set_xlim(t.min() - 1, t.max() + 1); ax.set_ylabel('%'); ax.set_title('%s  P=%.2f d  A1/A2=%.2f' % (name, P, out['stretches'][name]['ratio_A1_A2']), fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(SLB_FIGDIR, 'rotation_stretches.png'), dpi=80); plt.close(fig)
print('done')

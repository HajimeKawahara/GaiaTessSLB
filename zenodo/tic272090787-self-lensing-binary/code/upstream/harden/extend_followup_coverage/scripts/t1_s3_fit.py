"""n = -1 (BTJD 1409.160, sector 3, non-nominal pointing + scattered-light ramp): amplitude with empirical error.
Inputs: data/s3_tpf_phot.npz (own TPF photometry), SPOC 2-min SAP, TESS-SPOC FFI SAP.
Error: (i) same truncated-window fit slid over pulse-free nominal 2-min data of sectors 3,4,7,10,11,13;
       (ii) spread over apertures / baseline orders / window starts / background decorrelation."""
import numpy as np, warnings, json, sys, glob; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); import pulse_tools as pt
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits
tc = pt.t_pred(-1); print('n=-1 predicted BTJD', tc, '+-', pt.t_err(-1))
from astropy.table import Table
_tab = Table.read('data/s3_tpf_phot.fits'); z = {c: np.array(_tab[c]) for c in _tab.colnames}; t = z['t']; bg = z['bg']
END = 1409.3825
def run(t, f, bgv, exp_d, start, order, decor):
    m = (t >= start) & (t <= END) & np.isfinite(f)
    tt, y = t[m], f[m]/np.nanmedian(f[m]) - 1
    x = (tt - tc)/1.0; pu = pt.ld_pulse_binned(tt, tc, exp_d)
    cols = [pu] + [x**k for k in range(order + 1)]
    if decor: cols.append((bgv[m] - bgv[m].mean())/bgv[m].std())
    X = np.column_stack(cols); c, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ c
    s = 1.4826*np.median(np.abs(r)); g = np.abs(r) < 4*s
    c, *_ = np.linalg.lstsq(X[g], y[g], rcond=None); r = y[g] - X[g] @ c
    cov = np.linalg.inv(X[g].T @ X[g])*np.sum(r**2)/(g.sum() - X.shape[1])
    # red-noise factor: rms of 30-min binned residuals vs white expectation
    nb = max(int(round(0.5/24/exp_d)), 1); nbin = len(r)//nb
    rb = r[:nbin*nb].reshape(nbin, nb).mean(axis=1); beta = np.std(rb)/(np.std(r)/np.sqrt(nb)) if nb > 1 else 1.0
    return c[0], np.sqrt(cov[0, 0]), beta, tt[g], y[g], X[g], c
rows = []
series = {f'own r<{r}px': z[f'own_r{r}'] for r in (1.6, 2.5, 3.5, 4.5)}
series.update({f'pipe-bkg r<{r}px': z[f'pipe_r{r}'] for r in (2.5, 3.5)})
h = fits.open('dl/mast/tess2018263035959-s0003-0000000272090787-0123-s_lc.fits')[1].data
ts = np.array(h['TIME'], float); fs = np.array(h['SAP_FLUX'], float); bs = np.array(h['SAP_BKG'], float); k = np.isfinite(ts) & np.isfinite(fs)
spoc = (ts[k], fs[k], bs[k])
exp2 = 120/86400.
print(f"{'series':20s} {'start':7s} ord dec   A0[ppm]  white   beta  white*beta")
for name, f in list(series.items()) + [('SPOC SAP 17px', None)]:
    for start in (1408.0, 1408.4, 1408.7):
        for order in (1, 2, 3):
            for decor in (False, True):
                if f is None: a, e, beta, *_ = run(spoc[0], spoc[1], spoc[2], exp2, start, order, decor)
                else: a, e, beta, *_ = run(t, f, bg, exp2, start, order, decor)
                rows.append(dict(series=name, start=start, order=order, decor=decor, A0_ppm=a*1e6, white_ppm=e*1e6, beta=beta))
                if name in ('own r<2.5px', 'own r<3.5px', 'SPOC SAP 17px'):
                    print(f'{name:20s} {start:7.1f} {order:3d} {int(decor):3d} {a*1e6:9.0f} {e*1e6:7.0f} {beta:6.2f} {e*beta*1e6:8.0f}')
import pandas as pd
df = pd.DataFrame(rows); df.to_csv('data/s3_nm1_fit_grid.csv', index=False)
sel = df[df.series.isin(['own r<2.5px', 'own r<3.5px', 'SPOC SAP 17px'])]
print('\nGrid summary (own r<2.5, r<3.5, SPOC SAP): median A0 = %.0f ppm, 16-84%% = %.0f .. %.0f, min %.0f max %.0f, N=%d' % (sel.A0_ppm.median(), sel.A0_ppm.quantile(0.16), sel.A0_ppm.quantile(0.84), sel.A0_ppm.min(), sel.A0_ppm.max(), len(sel)))
print('All series: median %.0f, 16-84%% %.0f .. %.0f' % (df.A0_ppm.median(), df.A0_ppm.quantile(0.16), df.A0_ppm.quantile(0.84)))

# (i) empirical error of this truncated geometry on nominal, pulse-free 2-min SPOC SAP data
real = [pt.t_pred(n) for n in range(-2, 5)]
out = {}
for start, order in ((1408.0, 2), (1408.4, 2), (1408.7, 1), (1408.0, 3)):
    dlo, dhi = start - tc, END - tc
    amps = []
    for fn in sorted(glob.glob('dl/mast/tess20*-s_lc.fits')):
        d = fits.open(fn)[1].data; tt = np.array(d['TIME'], float); ff = np.array(d['SAP_FLUX'], float); q = np.array(d['QUALITY'])
        g = np.isfinite(tt) & np.isfinite(ff) & (q == 0); tt, ff = tt[g], ff[g]/np.nanmedian(ff[g]) - 1
        s, sd, ntr, a = pt.empirical_error(tt, ff, exp2, real, win=1.0, order=order, step=0.2, geom=(dlo, dhi), min_frac=0.9)
        amps += list(a)
    amps = np.array(amps)
    out[f'start{start}_order{order}'] = dict(n=len(amps), mad_sigma_ppm=float(1.4826*np.median(np.abs(amps - np.median(amps)))*1e6), std_ppm=float(np.std(amps)*1e6), median_ppm=float(np.median(amps)*1e6))
    print(f'nominal-data empirical scatter for window start {start}, order {order}: N={len(amps)}, 1.4826*MAD = {out[f"start{start}_order{order}"]["mad_sigma_ppm"]:.0f} ppm, std = {np.std(amps)*1e6:.0f} ppm')
json.dump(out, open('data/s3_nm1_nominal_scatter.json', 'w'), indent=1)

# figure: own r<2.5 with best quadratic baseline and with/without pulse
fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for a_, (name, order, decor) in zip(ax, (('own r<2.5px', 2, False), ('own r<2.5px', 2, True))):
    a, e, beta, tt, y, X, c = run(t, series[name], bg, exp2, 1408.0, order, decor)
    base = X[:, 1:] @ c[1:]
    nb = 15; n = len(tt)//nb
    tb = tt[:n*nb].reshape(n, nb).mean(1); yb = (y - base)[:n*nb].reshape(n, nb).mean(1); eb = (y - base)[:n*nb].reshape(n, nb).std(1)/np.sqrt(nb)
    a_.plot(tt, (y - base)*1e3, '.', ms=1.5, color='0.8'); a_.errorbar(tb, yb*1e3, eb*1e3, fmt='ko', ms=3)
    tm = np.linspace(tt.min(), END, 600)
    a_.plot(tm, pt.ld_pulse(tm, tc, c[0])*1e3, 'C3-', label=f'fitted A0 = {c[0]*1e6:.0f} ppm (white err {e*1e6:.0f}, beta {beta:.1f})')
    a_.plot(tm, pt.ld_pulse(tm, tc, 909e-6)*1e3, 'C0--', label='expected A0 = 909 ppm')
    a_.axvspan(tc - pt.CHORD_H/48, tc + pt.CHORD_H/48, color='C1', alpha=0.15); a_.set_ylim(-4, 4); a_.legend(fontsize=8)
    a_.set_title(f'n=-1, sector 3 tail (QUALITY=128), {name}, baseline order {order}' + (' + background term' if decor else ''), fontsize=10); a_.set_ylabel('residual flux (ppt), 30-min bins')
ax[1].set_xlabel('BTJD'); fig.tight_layout(); fig.savefig('plots/s3_nm1_fit.png', dpi=100)

import numpy as np, glob, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
D = '/PROJECT_ROOT/discovery/gaia_tess'
T0, P = 1488.763, 79.6028
def load(path, col):
    with fits.open(path) as h:
        d = h[1].data; t = np.array(d['TIME'], float); f = np.array(d[col], float); q = np.array(d['QUALITY'])
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0); return t[ok], f[ok]
def binned(x, y, w=1.0):
    e = np.arange(-36, 36.01, w); c = 0.5*(e[1:] + e[:-1]); m = np.full(len(c), np.nan); s = np.full(len(c), np.nan)
    for i in range(len(c)):
        k = (x >= e[i]) & (x < e[i+1])
        if k.sum() >= 2: m[i] = np.mean(y[k]); s[i] = np.std(y[k])/np.sqrt(k.sum())
        elif k.sum() == 1: m[i] = y[k][0]
    return c, m, s
sets = [('QLP SAP', sorted(glob.glob(f'{D}/lc/787/qlp_s*_272090787.fits')), 'SAP_FLUX', 'k'), ('SPOC PDCSAP', sorted(glob.glob(f'{D}/cand/spoc_s*.fits')), 'PDCSAP_FLUX', 'C3'), ('SPOC SAP', sorted(glob.glob(f'{D}/cand/spoc_s*.fits')), 'SAP_FLUX', 'C0')]
panels = {}
for label, files, col, color in sets:
    for p in files:
        try: t, f = load(p, col)
        except Exception as e: continue
        for n in range(int(np.ceil((t.min() - T0)/P)), int(np.floor((t.max() - T0)/P)) + 1):
            x = (t - (T0 + n*P))*24; k = np.abs(x) < 36
            if (np.abs(x) < 3).sum() < 3 or k.sum() < 40: continue
            out = k & (np.abs(x) > 5)
            c = np.polyfit(x[out], f[out], 2); y = (f[k]/np.polyval(c, x[k]) - 1)*1e3
            panels.setdefault(n, []).append((label, color, x[k], y))
ns = sorted(panels); fig, ax = plt.subplots(2, 5, figsize=(20, 7.5), sharey=True); ax = ax.ravel()
summary = []
for a, n in zip(ax, ns):
    for j, (label, color, x, y) in enumerate(panels[n]):
        c, m, s = binned(x, y, 1.0); a.errorbar(c + 0.12*j, m, s, fmt='o', ms=3, color=color, lw=0.8, label=label)
        inn = np.abs(x) < 2.0; out = (np.abs(x) > 5); summary.append((n, label, np.mean(y[inn])*1e3, np.std(y[out])/np.sqrt(inn.sum())*1e3, inn.sum()))
    a.axvspan(-2.4, 2.4, color='0.9'); a.axhline(0, color='0.5', lw=0.6); a.set_title(f'n={n}  BTJD {T0 + n*P:.2f}', fontsize=9); a.set_xlim(-30, 30); a.set_ylim(-1.5, 2.5)
    a.legend(fontsize=6, loc='upper right')
for a in ax[len(ns):]: a.axis('off')
fig.supxlabel('hours from predicted mid-pulse (T0 = 1488.763 + n x 79.6028 d)'); fig.supylabel('flux / quadratic baseline - 1 (ppt), 1-h bins')
fig.tight_layout(); fig.savefig('slb_epochs_mycheck.png', dpi=110)
for s in summary: print(f'n={s[0]:2d} {s[1]:12s} in-pulse mean (|dt|<2h) {s[2]:6.0f} +/- {s[3]:4.0f} ppm (white-noise error, n={s[4]})')

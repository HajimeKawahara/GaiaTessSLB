"""Independent check of the TIC 272090787 pulses: simple box statistic at the ephemeris vs a null distribution at off-ephemeris times."""
import numpy as np, glob, sys, warnings
warnings.filterwarnings('ignore')
from astropy.io import fits
D = '/PROJECT_ROOT/discovery/gaia_tess'
T0, P, HALF = 1488.763, 79.6028, 2.0/24          # ephemeris under test; box half-width 2 h
def load(path, kind):
    with fits.open(path) as h:
        d = h[1].data; names = d.columns.names
        t = np.array(d['TIME'], float)
        if kind == 'spoc': f = np.array(d['PDCSAP_FLUX'], float); q = np.array(d['QUALITY'])
        else:
            f = np.array(d['SAP_FLUX'], float); q = np.array(d['QUALITY'])
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
    return t[ok], f[ok]/np.nanmedian(f[ok])
def box_stat(t, f, tc):
    """mean flux in |t-tc|<HALF minus robust local linear baseline from 0.25 d < |t-tc| < 1.25 d; returns (amp, err, n_in)"""
    dt = t - tc; inn = np.abs(dt) < HALF; out = (np.abs(dt) > 0.25) & (np.abs(dt) < 1.25)
    if inn.sum() < 4 or (out & (dt < 0)).sum() < 15 or (out & (dt > 0)).sum() < 15: return None
    c = np.polyfit(dt[out], f[out], 1); r = f[out] - np.polyval(c, dt[out]); s = 1.4826*np.median(np.abs(r - np.median(r)))
    k = np.abs(r - np.median(r)) < 4*s; c = np.polyfit(dt[out][k], f[out][k], 1); s = (f[out][k] - np.polyval(c, dt[out][k])).std()
    a = np.mean(f[inn] - np.polyval(c, dt[inn])); return a, s/np.sqrt(inn.sum()), int(inn.sum())
for kind, pat in (('spoc', f'{D}/cand/spoc_s*.fits'), ('qlp', f'{D}/lc/787/qlp_s*_272090787.fits')):
    on = []; null = []
    for p in sorted(glob.glob(pat)):
        try: t, f = load(p, kind)
        except Exception as e: print('skip', p.split('/')[-1], str(e)[:50]); continue
        n0 = int(np.ceil((t.min() - T0)/P)); n1 = int(np.floor((t.max() - T0)/P))
        for n in range(n0, n1 + 1):
            s = box_stat(t, f, T0 + n*P)
            if s: on.append((p.split('/')[-1], n, T0 + n*P) + s)
        # null: same statistic on a grid of other times in the same light curve, at least 1.5 d from any predicted pulse
        for tc in np.arange(t.min() + 1.3, t.max() - 1.3, 0.2):
            if np.min(np.abs((tc - T0 + P/2) % P - P/2)) < 1.5: continue
            s = box_stat(t, f, tc)
            if s: null.append(s[0]/s[1])
    null = np.array(null)
    print(f'=== {kind}: {len(on)} predicted epochs with data; null trials {len(null)} (rms of S/N {null.std():.2f}, max {null.max():.1f}, min {null.min():.1f}) ===')
    for fn, n, tc, a, e, k in on: print(f'  {fn:28s} n={n:3d} BTJD {tc:9.3f}  box amp {a*1e6:7.0f} +/- {e*1e6:4.0f} ppm  S/N {a/e:5.1f}  (frac of null trials with higher S/N: {(null > a/e).mean():.4f})')
    if on:
        a = np.array([o[3] for o in on]); e = np.array([o[4] for o in on])*max(null.std(), 1.0); w = 1/e**2
        print(f'  weighted mean {np.sum(w*a)/np.sum(w)*1e6:.0f} +/- {1/np.sqrt(w.sum())*1e6:.0f} ppm (errors inflated by null rms) -> {np.sum(w*a)/np.sqrt(w.sum()):.1f} sigma; all positive: {(a > 0).all()}')

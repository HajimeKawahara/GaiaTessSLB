"""Per-epoch amplitudes of a stack candidate in TESS-SPOC FFI light curves versus QLP, same estimator.

Estimator at (t0, D): mean flux inside |t - t0| < D/2 minus a straight-line baseline fitted to the two flanks
D/2 < |t - t0| < D/2 + W, W = max(D, 6 h) (>= 70 % coverage inside, >= 60 % in each flank).
Uncertainty: 1.4826 x MAD of the same estimator evaluated every D/2 along the whole light curve, i.e. it
includes the red noise of that light curve at that time scale (not a white-noise error).
Products compared: TESS-SPOC SAP and PDCSAP (quality 0), QLP SAP and QLP detrended (KSPSAP/DET).
Epoch times and D come from triage_epochs.csv.
Usage: python -I h1_spoc.py CID   -> spoc_<CID>.json
"""
import sys, os, json, glob, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); PIPE = os.path.dirname(HERE)
sys.path.append(PIPE)
import numpy as np
from astropy.io import fits
from astropy.table import Table
import qlp

cid = sys.argv[1]
EP = Table.read(os.path.join(HERE, 'triage_epochs.csv'))
EP = EP[(EP['cid'] == cid) & np.array([str(x).strip() == 'True' for x in EP['in_stack']])]
tic = int(EP['tic'][0])


def est(t, f, t0, D, dt):
    W = max(D, 0.25)
    i = np.abs(t - t0) < D / 2
    l = (t - t0 < -D / 2) & (t - t0 > -D / 2 - W); r = (t - t0 > D / 2) & (t - t0 < D / 2 + W)
    if i.sum() < 0.7 * D / dt or l.sum() < 0.6 * W / dt or r.sum() < 0.6 * W / dt:
        return np.nan
    m = l | r
    p = np.polyfit(t[m] - t0, f[m], 1)
    return float(np.mean(f[i]) - p[1])


def measure(t, f, te, D):
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok] / np.nanmedian(f[ok])
    dt = float(np.median(np.diff(t)))
    grid = np.arange(t[0], t[-1], D / 2)
    a = np.array([est(t, f, g, D, dt) for g in grid])
    a = a[np.isfinite(a)]
    sig = 1.4826 * np.median(np.abs(a - np.median(a))) if len(a) > 20 else np.nan
    return est(t, f, te, D, dt), float(sig), len(a)


rows = []
for r in EP:
    sec = int(r['sector']); te = float(r['te']); D = float(r['D']) / 24.0
    o = dict(sector=sec, te=te, D_h=float(r['D']), z_pipeline=float(r['z']), S_pipeline_ppm=float(r['S']) * 1e6)
    lc = qlp.read_lc(qlp.lc_path(tic, sec))
    for k, key in (('qlp_sap', 'sap'), ('qlp_det', 'det')):
        a, s, n = measure(lc['time'], lc[key], te, D)
        o[k + '_ppm'] = a * 1e6; o[k + '_err_ppm'] = s * 1e6
    fs = glob.glob(os.path.join(HERE, 'data', 'spoc', str(tic), '**', f'*s{sec:04d}*_lc.fits'), recursive=True)
    if fs:
        with fits.open(fs[0], memmap=False) as f:
            d = f[1].data
            t = np.array(d['TIME'], float); q = np.array(d['QUALITY'], int)
            for k, col in (('spoc_sap', 'SAP_FLUX'), ('spoc_pdcsap', 'PDCSAP_FLUX')):
                y = np.array(d[col], float); g = (q == 0)
                a, s, n = measure(t[g], y[g], te, D)
                o[k + '_ppm'] = a * 1e6; o[k + '_err_ppm'] = s * 1e6
    rows.append(o)
out = dict(cid=cid, tic=tic, epochs=rows)
for k in ('qlp_sap', 'qlp_det', 'spoc_sap', 'spoc_pdcsap'):
    for label, sel in (('all', lambda o: True), ('spoc_sectors', lambda o: 'spoc_sap_ppm' in o)):
        v = np.array([[o[k + '_ppm'], o[k + '_err_ppm']] for o in rows if sel(o) and np.isfinite(o.get(k + '_ppm', np.nan)) and np.isfinite(o.get(k + '_err_ppm', np.nan))])
        if len(v):
            w = 1 / v[:, 1] ** 2
            out[f'{k}_{label}'] = dict(n=int(len(v)), mean_ppm=float(np.sum(v[:, 0] * w) / np.sum(w)), err_ppm=float(1 / np.sqrt(np.sum(w))),
                                       z=float(np.sum(v[:, 0] * w) / np.sqrt(np.sum(w))), chi2=float(np.sum((v[:, 0] - np.sum(v[:, 0] * w) / np.sum(w)) ** 2 * w)))
json.dump(out, open(os.path.join(HERE, f'spoc_{cid}.json'), 'w'), indent=1)
for o in rows:
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in o.items()})
print({k: v for k, v in out.items() if isinstance(v, dict)})

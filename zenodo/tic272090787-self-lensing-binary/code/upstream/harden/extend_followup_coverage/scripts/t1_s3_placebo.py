"""Placebo test for n=-1: in the same non-nominal segment (BTJD 1408.0-1409.38) fit a second, fake template at
pulse-free trial centres (real template at 1409.160 fitted simultaneously). The scatter of the fake amplitudes is an
empirical estimate of the red-noise error in this segment for this template shape."""
import numpy as np, sys, json
sys.path.insert(0, 'scripts'); import pulse_tools as pt
from astropy.table import Table
_tab = Table.read('data/s3_tpf_phot.fits'); z = {c: np.array(_tab[c]) for c in _tab.colnames}; t = z['t']; tc = pt.t_pred(-1); END = 1409.3825; exp2 = 120/86400.
out = {}
for key in ('own_r2.5', 'own_r3.5', 'pipe_r2.5'):
    f = z[key]; rows = []
    for order in (2, 3):
        m = (t >= 1408.0) & (t <= END) & np.isfinite(f); tt = t[m]; y = f[m]/np.nanmedian(f[m]) - 1; x = tt - tc
        for c0 in np.arange(1408.12, 1408.86, 0.02):
            X = np.column_stack([pt.ld_pulse_binned(tt, c0, exp2), pt.ld_pulse_binned(tt, tc, exp2)] + [x**k for k in range(order + 1)])
            c, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ c; s = 1.4826*np.median(np.abs(r)); g = np.abs(r) < 4*s
            c, *_ = np.linalg.lstsq(X[g], y[g], rcond=None); rows.append((order, c0, c[0]*1e6, c[1]*1e6))
    a = np.array(rows); fake = a[:, 2]; real = a[:, 3]
    out[key] = dict(fake_std_ppm=float(np.std(fake)), fake_mad_sigma_ppm=float(1.4826*np.median(np.abs(fake - np.median(fake)))), fake_median_ppm=float(np.median(fake)), fake_min=float(fake.min()), fake_max=float(fake.max()), real_median_ppm=float(np.median(real)), real_std_ppm=float(np.std(real)), n_trials=len(fake))
    print(key, out[key])
json.dump(out, open('data/s3_nm1_placebo.json', 'w'), indent=1)

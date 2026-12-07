"""Sanity test of the orbit machinery against DPAC's nsstools (pip install nsstools).

Fetches a handful of NSS rows (incl. corr_vec) from the configured TAP service and compares
(a0, i, omega, Omega) and the Monte-Carlo sigma(i) from orbits.py with nsstools' linear
propagation.  Run this first on a new Gaia release: it fails loudly if the parameter ordering of
corr_vec or the column names changed.

    GT_RELEASE=dr4 GT_TAP_SCHEMA=gaiadr4 python test_orbits.py
"""
import sys
import numpy as np, pandas as pd
from astroquery.utils.tap.core import TapPlus
import config as cfg, orbits as ob

T = TapPlus(url=cfg.TAP_URL)
q = (f"SELECT TOP 6 * FROM {cfg.TAP_SCHEMA}.nss_two_body_orbit WHERE nss_solution_type IN ('Orbital','AstroSpectroSB1') "
     f"AND period BETWEEN 100 AND 800 AND significance > 30")
r = T.launch_job(q).get_results()
rows = []
for row in r:
    d = {}
    for c in r.colnames:
        v = row[c]
        if c == 'corr_vec':
            d[c] = np.asarray(np.ma.filled(v, np.nan), float)
        elif isinstance(v, (str, bytes)):
            d[c] = str(v)
        elif np.ma.is_masked(v):
            d[c] = np.nan
        else:
            d[c] = v.item() if hasattr(v, 'item') else v
    rows.append(d)
df = pd.DataFrame(rows)
from nsstools import NssSource
rng = np.random.default_rng(1)
bad = 0
for k in range(len(df)):
    row = df.iloc[k]
    c = NssSource(df, indice=k).campbell().iloc[0]
    a0, cosi, w, O = ob.ti_to_campbell(*[row[x + '_thiele_innes'] for x in 'abfg'])
    if row['nss_solution_type'] == 'AstroSpectroSB1':
        w, O = ob.orient_with_H(w, O, row['h_thiele_innes'])
    s = ob.draw_samples(dict(row), 6000, rng)
    _, ci, _, _ = ob.ti_to_campbell(s['a_thiele_innes'], s['b_thiele_innes'], s['f_thiele_innes'], s['g_thiele_innes'])
    sig_i = np.degrees(np.std(np.arccos(ci)))
    inc = np.degrees(np.arccos(cosi))
    dw = (np.degrees(w) - c.arg_periastron + 180) % 360 - 180
    ok = (abs(a0 - c.a0) < 1e-4 * c.a0 and abs(inc - c.inclination) < 1e-3 and abs(dw) < 1e-3
          and s['_corr_used'] and abs(sig_i / c.inclination_error - 1) < 0.25)
    bad += not ok
    print(f"{row['source_id']} {row['nss_solution_type']:16s} a0 {a0:.4f}/{c.a0:.4f}  i {inc:.3f}/{c.inclination:.3f}  "
          f"omega {np.degrees(w):.2f}/{c.arg_periastron:.2f}  sigma_i(MC/linear) {sig_i:.2f}/{c.inclination_error:.2f}  "
          f"corr_used={s['_corr_used']}  {'OK' if ok else 'MISMATCH'}")
print('ALL OK' if bad == 0 else f'{bad} MISMATCHES - check orbits.nss_param_order / corr_matrix against the data model')
sys.exit(1 if bad else 0)

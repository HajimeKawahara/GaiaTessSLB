"""Dump the headers and table structure of the three FEROS Phase 3 spectra. Run with python -I."""
import sys, glob
from astropy.io import fits
import numpy as np
D = "/PROJECT_ROOT/discovery/harden/priorart_A_catalogues/cache/feros"
for fn in sorted(glob.glob(D + "/ADP*.fits")):
    print("=" * 100); print(fn)
    with fits.open(fn) as h:
        h.info()
        for i, hd in enumerate(h):
            print("--- HDU", i)
            print(repr(hd.header))
        d = h[1].data
        for n in d.names:
            a = np.array(d[n][0], float)
            print(n, a.shape, a[:3], a[-3:], "nan:", np.sum(~np.isfinite(a)), "min/max", np.nanmin(a), np.nanmax(a))
        w = np.array(d["WAVE"][0], float)
        print("dw: ", np.diff(w)[:3], np.diff(w)[-3:], "unique dw:", np.unique(np.round(np.diff(w), 5))[:5])

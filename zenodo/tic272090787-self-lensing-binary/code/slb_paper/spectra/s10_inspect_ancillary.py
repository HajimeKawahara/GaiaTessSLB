"""Inspect the FEROS-DRS intermediate products in the ESO ancillary archives (compact). Run with python -I."""
import sys, os, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from astropy.io import fits
from common import HERE
ep = sys.argv[1] if len(sys.argv) > 1 else "ep1"
for fn in sorted(glob.glob(os.path.join(HERE, "cache", "eso", ep, "*.fits"))):
    with fits.open(fn) as h:
        s = os.path.basename(fn)[-9:] + f" nHDU={len(h)} "
        for k, x in enumerate(h):
            hd = x.header; d = x.data
            s += f"| HDU{k} {type(x).__name__} " + (str(None) if d is None else (f"{d.shape} {d.dtype} med={np.nanmedian(d):.4g}" if not hasattr(d, 'names') or d.names is None else f"table {d.names[:12]} n={len(d)}"))
            s += " " + str({kk: hd.get(kk) for kk in ("CRVAL1", "CDELT1", "CRPIX1", "CTYPE1", "NORDER", "HIERARCH ESO PRO CATG", "HIERARCH ESO PRO REC1 FIBRE NAME", "EXTNAME") if kk in hd})
        print(s[:700])
        hd = h[0].header
        hist = " ".join(str(c.value) for c in hd.cards if c.keyword == "HISTORY")
        import re
        # MIDAS descriptors of interest
        for key in ("WSTART", "WSTEP", "NPTOT", "NORDER", "REBIN", "COEFF", "FIBRE", "BARY_CORR"):
            m = re.search(r"'" + key + r"[A-Z_]*','[^']*',\d+,\d+,'[^']*'\s+([-+0-9.E\s]{5,400})", hist)
            if m: print("      desc", key, ":", " ".join(m.group(1).split())[:330])
        m = re.findall(r"Converted from: (\S+)", hist); 
        if m: print("      ", m[:3], [l for l in re.findall(r"(REBIN/\S+[^\\]{0,80}|MERGE/\S+[^\\]{0,80}|EXTRACT/\S+[^\\]{0,60})", hist)][:4])

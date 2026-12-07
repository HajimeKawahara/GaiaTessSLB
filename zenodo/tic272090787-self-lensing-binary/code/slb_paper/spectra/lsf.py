"""Instrumental profile model (own code): Gaussian FWHM [km/s] versus wavelength for each epoch from the 25th percentile of
the simultaneous-lamp line widths (data/lsf_lamp.json, s18_lsf_lamp.py), linearly interpolated between range centres;
the three-epoch co-add uses the rms of the three FWHM values."""
import os, json, numpy as np
from common import HERE
_J = json.load(open(os.path.join(HERE, "data", "lsf_lamp.json")))
def fwhm_epoch(epn, lam, key="fwhm_p25"):
    tab = _J[f"epoch{epn}"]["by_range"]
    xc = np.array([0.5*(float(k.split("-")[0]) + float(k.split("-")[1])) for k in tab]); y = np.array([tab[k][key] for k in tab])
    p = np.polyfit(xc, y, 1)                                    # linear trend, extrapolated outside 4400-7400 A
    lam = np.asarray(lam, float)
    return np.where((lam >= xc[0]) & (lam <= xc[-1]), np.interp(lam, xc, y), np.polyval(p, lam))
def fwhm_coadd(lam, key="fwhm_p25"):
    return np.sqrt(np.mean([fwhm_epoch(e, lam, key)**2 for e in (1, 2, 3)], axis=0))

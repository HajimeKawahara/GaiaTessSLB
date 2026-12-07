"""White-dwarf model grid for the joint solution: radius, cooling age, log g and TESS-band flux on (mass, Teff),
for thick-H (DA) and He-atmosphere sequences, plus the primary's dereddened TESS-band flux.
Reuses star_wd/phot.py (Montreal/Bedard et al. 2020 cooling tables, Tremblay et al. 2011 and Cukanovaite et al. 2021
spectra, TESS response) exactly as star_wd/s06_wd.py does; only the mass range is wider (0.40-1.00 Msun).
Output: wd_grid.fits.   Run: python -I j01_wdgrid.py
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SWD = "/PROJECT_ROOT/discovery/slb_paper/star_wd"
sys.path.insert(0, SWD)
import phot as P

MG = np.arange(0.40, 1.001, 0.05); TG = np.arange(4500.0, 16001.0, 250.0)
out = dict(MG=MG, TG=TG)
for atm, kind in (("H", "DA"), ("He", "He")):
    R = np.zeros((len(MG), len(TG))); A = np.zeros_like(R); LG = np.zeros_like(R); Q = np.zeros_like(R)
    for i, m in enumerate(MG):
        for j, t in enumerate(TG):
            logg, rad, age, mbol = P.wd_cool(m, t, atm)
            w, f = P.wd_spectrum(t, logg, kind)
            R[i, j] = rad; A[i, j] = age; LG[i, j] = logg
            Q[i, j] = P.band_fnu(w, f, "TESS") * (rad * P.RSUN) ** 2          # f_nu(surface) R^2 [cgs]
    out.update({f"R_{atm}": R, f"age_{atm}": A, f"logg_{atm}": LG, f"Q_{atm}": Q})
sed = np.loadtxt(os.path.join(SWD, "data/primary_sed_composite_dereddened.csv"), delimiter=",")
f1 = P.band_fnu(sed[:, 0], sed[:, 1], "TESS")
from astropy.io import fits
hd = fits.Header(); hd["F1TESS"] = (float(f1), "primary dereddened TESS-band f_nu [cgs]"); hd["PCCM"] = P.PC
hl = [fits.PrimaryHDU(header=hd)]
for k, v in out.items():
    h = fits.ImageHDU(np.asarray(v, float), name=k.upper()); h.header["KEY"] = k; hl.append(h)
fits.HDUList(hl).writeto(os.path.join(HERE, "wd_grid.fits"), overwrite=True)
i6 = np.argmin(abs(MG - 0.60)); j8 = np.argmin(abs(TG - 8000))
print("primary dereddened TESS AB mag: %.4f (star_wd: 10.3195)" % (-2.5 * np.log10(f1) - 48.6))
print("R(0.60, 8000 K): DA %.5f  He %.5f Rsun; age DA %.3f Gyr" % (out["R_H"][i6, j8], out["R_He"][i6, j8], out["age_H"][i6, j8] / 1e9))

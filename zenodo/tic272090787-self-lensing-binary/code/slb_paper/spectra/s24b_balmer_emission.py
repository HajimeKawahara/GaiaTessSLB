"""Check for emission components or anomalous cores in H-beta (and H-alpha) by comparing the rest-frame co-add and the
individual epochs with the Kurucz solar atlas degraded to the FEROS profile.  Output: data/balmer_check.json.  Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from astropy.table import Table
from common import *
import templates as T, lsf
tab = Table.read(HERE + "/data/coadd_rest.fits"); wl = np.array(tab["wave_air"], float)
sa = np.loadtxt(HERE + "/cache/solar/solarfluxintwl.asc", skiprows=14); sw = sa[:, 0]*10.0; sf = sa[:, 1]
out = {}
for name, lam0, c1, c2 in (("Hbeta", 4861.33, (4845.0, 4850.0), (4873.0, 4877.0)), ("Halpha", 6562.808, (6545.5, 6556.2), (6575.9, 6584.7))):
    m = (wl > lam0 - 22) & (wl < lam0 + 26); w = wl[m]; fw = float(lsf.fwhm_coadd(lam0))
    lg = np.arange(np.log(lam0 - 30), np.log(lam0 + 30), 0.4/C_KMS); sun = np.interp(np.log(w), lg, T.conv(np.interp(lg, np.log(sw), sf), gauss_kernel_kms(fw/2.3548, 0.4)))
    def idx(f):
        f = np.array(f, float); cont = 0.5*(np.nanmean(f[(w > c1[0]) & (w < c1[1])]) + np.nanmean(f[(w > c2[0]) & (w < c2[1])]))
        core = np.nanmean(f[np.abs(w - lam0) <= 0.3])/cont; wing = np.nanmean(f[(np.abs(w - lam0) > 1.5) & (np.abs(w - lam0) < 4.0)])/cont
        # largest positive excursion of (star - Sun) within +-6 A after matching the continuum bands (an emission component would show here)
        return float(core), float(wing), cont
    cs, ws_, ks = idx(np.array(tab["flux"])[m]); cu, wu, ku = idx(sun)
    diff = np.array(tab["flux"], float)[m]/ks - sun/ku; near = np.abs(w - lam0) < 6
    per = [idx(np.array(tab[f"flux_ep{k}"])[m])[0] for k in (1, 2, 3)]
    out[name] = dict(core_0p6A_star=cs, core_0p6A_sun=cu, wing_1p5_4A_star=ws_, wing_1p5_4A_sun=wu, core_per_epoch=per, max_star_minus_sun_within_6A=float(np.nanmax(diff[near])), min_star_minus_sun_within_6A=float(np.nanmin(diff[near])),
                     rms_star_minus_sun_within_6A=float(np.nanstd(diff[near])))
    print(f"{name}: core (0.6 A)/cont star {cs:.3f} Sun {cu:.3f}; per epoch {np.round(per, 3)}; inner wing star {ws_:.3f} Sun {wu:.3f}; star-Sun within +-6 A: max {np.nanmax(diff[near]):+.3f} min {np.nanmin(diff[near]):+.3f} rms {np.nanstd(diff[near]):.3f}")
json.dump(out, open(HERE + "/data/balmer_check.json", "w"), indent=1)

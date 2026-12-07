"""Co-added, velocity-corrected spectrum in the stellar rest frame from the three epochs, built order by order in native
pixels with the re-calibrated wavelengths.
Steps: (1) per epoch and order: template-assisted pseudo-continuum (Legendre degree 7 x broadened PHOENIX 5600/4.5/0.0 fitted
to the order) -> normalised flux and error; (2) masks: non-positive flux, 80 pixels at each order end, order segments where
the reference dispersion relation deviates (> 0.8 km/s in the epoch-3 segment velocities), night-sky emission lines;
(3) cubic-spline resampling to a common rest-frame grid uniform in ln(lambda) (1.0 km/s); (4) outlier rejection across the
contributing spectra (lamp cross-talk spikes, cosmic rays); (5) inverse-variance weighted mean.  Telluric absorption is NOT
removed (it is smeared over three velocities; telluric regions are flagged).
Output: data/coadd_rest.fits (wave_air, flux, err, n, telluric flag, per-epoch fluxes).   Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, pandas as pd
from numpy.polynomial import legendre as L
from scipy.interpolate import CubicSpline
from astropy.table import Table
from common import *
import templates as T, wavecal, tellfit
rv = json.load(open(HERE + "/data/rv_final.json"))
R0 = rv["nominal"]
V_APP = [R0["rv3_topo"] + R0["d1"]["wmean"], R0["rv3_topo"] + R0["d2"]["wmean"], R0["rv3_topo"]]      # apparent topocentric velocity on the re-calibrated scale
lgT, fT = T.phx_broadened(5600, 4.5, 0.0, R=46000, vmac=3, vsini=4, lo=3860, hi=6940)
seg = pd.read_csv(HERE + "/data/rv_segments.csv"); s3 = seg[seg.epoch == 3].set_index(["order", "seg"])["rv_topo"]
DV = 1.0; LG = np.arange(np.log(3900.0), np.log(6955.0), DV/C_KMS); NG = len(LG)
SKY = [5577.338, 6300.304, 6363.776, 5889.951, 5895.924]
ORDERS = range(6, 31)
stack_f = [[] for _ in range(3)]; stack_s = [[] for _ in range(3)]
allf, alls, alle = [], [], []
for o in ORDERS:
    for i in range(3):
        w, f, s = wavecal.order(i + 1, o)
        ok = np.isfinite(f) & np.isfinite(s) & (f > 0); ok[:80] = False; ok[-80:] = False
        for k in range(8):                                   # reference-solution quality from the epoch-3 segment velocities
            v = s3.get((o, k), np.nan)
            if o >= 9 and (not np.isfinite(v) or abs(v - R0["rv3_topo"]) > 0.8): ok[k*512:(k + 1)*512] = False
        for sl_ in SKY: ok &= np.abs(w - sl_) > 0.30
        wr = w/(1 + V_APP[i]/C_KMS)
        inT = (np.log(wr) > lgT[5]) & (np.log(wr) < lgT[-5]); ok &= inT
        if ok.sum() < 800: continue
        x = 2*np.arange(4096)/4095 - 1
        tpl = np.interp(np.log(wr), lgT, fT)
        good = ok.copy()
        for it in range(4):
            A = np.stack([tpl*L.legval(x, np.eye(8)[k]) for k in range(8)], axis=1)
            cf, *_ = np.linalg.lstsq(A[good]/s[good, None], f[good]/s[good], rcond=None)
            mod = A @ cf; r = (f - mod)/s; sc = 1.4826*np.median(np.abs(r[good]))
            good = ok & (np.abs(r) < 4*sc)                    # exclude poorly matched lines from the continuum fit only
        cont = L.legval(x, cf)*np.percentile(tpl[ok], 99.5)   # pseudo-continuum level = template's local maximum
        fn = f/cont; sn = s/cont
        # spikes clearly above the continuum
        spike = ok & (fn > 1.0 + 6*sn) & (fn > 1.12)
        from scipy.ndimage import binary_dilation
        ok &= ~binary_dilation(spike, iterations=4)
        # resample (cubic spline through valid pixels; grid points farther than 1.2 native pixels from a valid pixel are dropped)
        lw = np.log(wr[ok]); cs = CubicSpline(lw, fn[ok]); ce = np.interp(LG, lw, sn[ok])
        gi = np.searchsorted(lw, LG); gi = np.clip(gi, 1, len(lw) - 1)
        gap = lw[gi] - lw[gi - 1]; valid = (LG > lw[0]) & (LG < lw[-1]) & (gap < 1.6*np.median(np.diff(np.log(wr))))
        fo = np.where(valid, cs(LG), np.nan); eo = np.where(valid, ce, np.nan)
        allf.append(fo); alls.append(eo); alle.append(i)
allf = np.array(allf); alls = np.array(alls); alle = np.array(alle)
print("contributions:", allf.shape, " median number per grid point:", np.median(np.sum(np.isfinite(allf), axis=0)))
# outlier rejection against the median of the contributions
med = np.nanmedian(allf, axis=0); nfin = np.sum(np.isfinite(allf), axis=0)
dev = (allf - med)/alls
rej = (np.abs(dev) > 5) & (nfin >= 3)
print("rejected fraction:", rej.sum()/np.isfinite(allf).sum())
allf[rej] = np.nan; alls[rej] = np.nan
def combine(F, S):
    w = 1/S**2; w[~np.isfinite(F)] = 0; Fz = np.where(np.isfinite(F), F, 0.0)
    sw = w.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(sw > 0, (w*Fz).sum(axis=0)/sw, np.nan); e = np.where(sw > 0, 1/np.sqrt(sw), np.nan)
    return m, e, (w > 0).sum(axis=0)
flux, err, n = combine(allf, alls)
per = [combine(allf[alle == i], alls[alle == i]) for i in range(3)]
# empirical check of the errors: scatter between the per-epoch spectra relative to the propagated errors
d12 = (per[0][0] - per[1][0])/np.hypot(per[0][1], per[1][1]); d13 = (per[0][0] - per[2][0])/np.hypot(per[0][1], per[2][1])
wl = np.exp(LG)
for lo, hi in ((4400, 4800), (5000, 5400), (5600, 5850), (6000, 6270), (6600, 6860)):
    m = (wl > lo) & (wl < hi) & np.isfinite(d12) & np.isfinite(d13)
    print(f"  {lo}-{hi}: robust sd of (ep1-ep2)/sigma = {1.4826*np.median(np.abs(d12[m]-np.median(d12[m]))):.2f}, (ep1-ep3)/sigma = {1.4826*np.median(np.abs(d13[m]-np.median(d13[m]))):.2f}; median S/N per 1 km/s bin of the co-add = {np.nanmedian(flux[m]/err[m]):.0f}")
# telluric flag: any of the three epochs has transmission < 0.985 at this rest wavelength (SkyCalc model, airmass 1.5, PWV 3.5 mm scaled x3 for the wet nights)
from astropy.io import fits as _fits
_d = _fits.getdata(HERE + "/cache/skycalc/skytable_lasilla_am1.5_pwv3.5_air_R300000.fits")
_lam = np.array(_d["lam"], float)*10.0; _tma = np.array(_d["trans_ma"], float)          # molecular absorption only (no Rayleigh/ozone continuum)
# degrade to the instrumental resolution before thresholding
_lg = np.arange(np.log(_lam[0]), np.log(_lam[-1]), 0.5/C_KMS); _t = T.conv(np.interp(_lg, np.log(_lam), _tma)**2.5, gauss_kernel_kms(6.4/2.3548, 0.5))
tflag = np.zeros(NG, bool); tdepth = np.zeros(NG)
for i in range(3):
    lam_topo = wl*(1 + V_APP[i]/C_KMS)
    tr = np.interp(np.log(lam_topo), _lg, _t, left=1.0, right=1.0)
    tflag |= (tr < 0.985); tdepth = np.maximum(tdepth, 1 - tr)
tab = Table(dict(wave_air=wl, flux=flux.astype("f4"), err=err.astype("f4"), n=n.astype("i2"), telluric=tflag, telluric_depth=tdepth.astype("f4"),
                 flux_ep1=per[0][0].astype("f4"), err_ep1=per[0][1].astype("f4"), flux_ep2=per[1][0].astype("f4"), err_ep2=per[1][1].astype("f4"),
                 flux_ep3=per[2][0].astype("f4"), err_ep3=per[2][1].astype("f4")))
tab.meta["VAPP1"] = V_APP[0]; tab.meta["VAPP2"] = V_APP[1]; tab.meta["VAPP3"] = V_APP[2]; tab.meta["DVKMS"] = DV
tab.write(HERE + "/data/coadd_rest.fits", overwrite=True)
print("written; finite fraction", np.isfinite(flux).mean(), " telluric-flagged fraction", tflag.mean())

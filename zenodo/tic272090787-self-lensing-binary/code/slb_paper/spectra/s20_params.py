"""Stellar parameters (Teff, log g, [M/H], v sin i) of the co-added spectrum by PHOENIX grid fitting in telluric-free
windows, calibrated differentially on the Sun: the identical procedure is applied to the Kurucz (2005) Kitt Peak solar flux
atlas degraded to the FEROS instrumental profile; pixels where PHOENIX at the solar parameters fails to reproduce the Sun by
more than 4 per cent (bad atomic data) are masked for both stars, and the offsets of the solar fit from the true solar
parameters are subtracted.  Output: data/params_fit.json, plots/params_windows.png.   Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from astropy.table import Table
from scipy.ndimage import binary_dilation
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import templates as T, specfit as SF, lsf
ERR_INFL = 1.25           # propagated errors are ~25 per cent too small (epoch-to-epoch scatter test in s19_coadd.py)
tab = Table.read(HERE + "/data/coadd_rest.fits"); wl = np.array(tab["wave_air"], float); LG = np.log(wl)
flux = np.array(tab["flux"], float); err = np.array(tab["err"], float)*ERR_INFL; tell = np.array(tab["telluric"], bool)
WINDOWS = [(4990, 5100), (5100, 5200), (5200, 5300), (5300, 5450), (5450, 5600), (5600, 5720), (6000, 6200), (6330, 6460), (6590, 6790)]
CORE_MASK = [(5167.32, 0.3), (5172.68, 0.35), (5183.60, 0.35), (6707.8, 0.8), (5577.34, 0.5), (6300.3, 0.5), (6363.8, 0.4), (6761.0, 7.0)]   # 6754-6768 A: co-add artefact (lamp cross-talk at an order overlap, single contribution)
SUN = dict(teff=5772.0, logg=4.438, mh=0.0, vsini=1.8)
# ---------- solar atlas -> same grid, FEROS-like profile
sa = np.loadtxt(HERE + "/cache/solar/solarfluxintwl.asc", skiprows=14); sw = sa[:, 0]*10.0; sf = sa[:, 1]
lgs = np.arange(np.log(4950.0), np.log(6850.0), 0.4/C_KMS); sfl = np.interp(lgs, np.log(sw), sf)
def sun_window(lo, hi, fwhm):
    y = T.conv(sfl, gauss_kernel_kms(fwhm/2.354820045, 0.4))
    m = (LG >= np.log(lo)) & (LG < np.log(hi))
    return np.interp(LG[m], lgs, y)
# telluric mask for the solar atlas (lines at rest in the atlas frame): SkyCalc molecular transmission at FEROS resolution
from astropy.io import fits as _fits
_d = _fits.getdata(HERE + "/cache/skycalc/skytable_lasilla_am1.5_pwv3.5_air_R300000.fits"); _lam = np.array(_d["lam"], float)*10; _tm = np.array(_d["trans_ma"], float)
_lg = np.arange(np.log(_lam[0]), np.log(_lam[-1]), 0.5/C_KMS); _t = T.conv(np.interp(_lg, np.log(_lam), _tm), gauss_kernel_kms(6.4/2.3548, 0.5))
tell_sun = np.interp(LG, _lg, _t, left=1, right=1) < 0.99
def make_windows(vmac_star, vmac_sun, fwhm_scale=1.0, badmask=None):
    Wst, Wsu = [], []
    for k, (lo, hi) in enumerate(WINDOWS):
        m = (LG >= np.log(lo)) & (LG < np.log(hi)); lam_c = 0.5*(lo + hi); fw = float(lsf.fwhm_coadd(lam_c))*fwhm_scale
        use = ~tell[m] & ~tell_sun[m]
        for c, hw in CORE_MASK: use &= np.abs(wl[m] - c) > hw
        if badmask is not None: use &= ~badmask[k]
        Wst.append(SF.Window(lo, hi, LG[m], flux[m], err[m], use.copy(), fw, vmac_star))
        e_sun = np.where(np.isfinite(err[m]), err[m], np.nanmedian(err[m]))
        Wsu.append(SF.Window(lo, hi, LG[m], sun_window(lo, hi, fw), e_sun, use.copy(), fw, vmac_sun))
    return Wst, Wsu
VMAC_SUN = SF.vmac_doyle(5772, 4.438); VMAC_STAR = SF.vmac_doyle(5600, 4.5)
print(f"vmac (Doyle+2014): Sun {VMAC_SUN:.2f}, star (5600, 4.5) {VMAC_STAR:.2f} km/s")
# ---------- step 1: bad-model mask from the Sun at its true parameters
Wst, Wsu = make_windows(VMAC_STAR, VMAC_SUN)
bad = []
for w in Wsu:
    best = None
    for dv in np.arange(-2, 2.01, 0.1):
        r = w.resid(SUN["teff"], SUN["logg"], SUN["mh"], SUN["vsini"], dv); c = np.sum(r**2)
        if best is None or c < best[0]: best = (c, dv)
    mod = w.model(SUN["teff"], SUN["logg"], SUN["mh"], SUN["vsini"], best[1])
    b = np.abs(w.f - mod) > 0.04; b = binary_dilation(b, iterations=5); bad.append(b)
    print(f"  Sun window {w.name}: dv = {best[1]:+.1f} km/s (atlas is in air if ~0..+1), masked fraction {b[w.m].mean():.3f}, rms(data-model) {np.std((w.f - mod)[w.m]):.4f} -> after mask {np.std((w.f - mod)[w.m & ~b]):.4f}")
Wst, Wsu = make_windows(VMAC_STAR, VMAC_SUN, badmask=bad)
out = dict(windows=[list(w) for w in WINDOWS], err_inflation=ERR_INFL, vmac_sun=VMAC_SUN, vmac_star=VMAC_STAR, sun_true=SUN,
           lsf_fwhm_kms=[float(lsf.fwhm_coadd(0.5*(a + b))) for a, b in WINDOWS], bad_fraction=[float(b.mean()) for b in bad])
def show(tag, r):
    print(f"   {tag:34s}: Teff {r['teff']:7.1f}  logg {r['logg']:.3f}  [M/H] {r['mh']:+.3f}  vsini {r['vsini']:.2f}  redchi {r['redchi']:.2f}  bound {r['at_bound']}  dv {np.round(r['dv'], 2)}")
# ---------- step 2: per-window and joint fits, Sun and star
res = dict(sun_win=[], star_win=[])
for ws, wt in zip(Wsu, Wst):
    rs = SF.fit([ws], p0=(5750, 4.4, 0.0, 2.0)); rt = SF.fit([wt], p0=(5600, 4.5, 0.2, 4.0))
    res["sun_win"].append(rs); res["star_win"].append(rt)
    show("Sun  " + ws.name, rs); show("star " + wt.name, rt)
res["sun_joint"] = SF.fit(Wsu, p0=(5750, 4.4, 0.0, 2.0)); show("Sun  joint, all free", res["sun_joint"])
res["star_joint"] = SF.fit(Wst, p0=(5600, 4.5, 0.2, 4.0)); show("star joint, all free", res["star_joint"])
# log g fixed: Sun at 4.438; star at the parallax-based value (R = 0.905 +- 0.03 Rsun, M = 0.95 +- 0.07 Msun -> 4.50 +- 0.04)
LOGG_PLX = 4.438 + np.log10(0.95) - 2*np.log10(0.905)
res["sun_joint_gfix"] = SF.fit(Wsu, p0=(5750, 4.438, 0.0, 2.0), fix=dict(logg=4.438)); show("Sun  joint, logg fixed 4.438", res["sun_joint_gfix"])
res["star_joint_gfix"] = SF.fit(Wst, p0=(5600, LOGG_PLX, 0.2, 4.0), fix=dict(logg=float(LOGG_PLX))); show(f"star joint, logg fixed {LOGG_PLX:.3f}", res["star_joint_gfix"])
res["sun_win_gfix"] = [SF.fit([w], p0=(5750, 4.438, 0.0, 2.0), fix=dict(logg=4.438)) for w in Wsu]
res["star_win_gfix"] = [SF.fit([w], p0=(5600, LOGG_PLX, 0.2, 4.0), fix=dict(logg=float(LOGG_PLX))) for w in Wst]
for ws, a, b in zip(Wsu, res["sun_win_gfix"], res["star_win_gfix"]): show("Sun  gfix " + ws.name, a); show("star gfix " + ws.name, b)
out.update(res); out["logg_parallax"] = float(LOGG_PLX)
json.dump(out, open(HERE + "/data/params_fit_raw.json", "w"), indent=1)
# ---------- plot of the joint fit
fig, ax = plt.subplots(len(Wst), 1, figsize=(16, 2.3*len(Wst)))
r = res["star_joint"]
for a, w, dv in zip(ax, Wst, r["dv"]):
    mod = w.model(r["teff"], r["logg"], r["mh"], r["vsini"], dv)
    lam = np.exp(w.lnw); a.plot(lam, w.f, "k", lw=0.5); a.plot(lam, mod, "r", lw=0.5); a.plot(lam[~w.m], w.f[~w.m], ".", color="0.6", ms=1.5); a.plot(lam, w.f - mod + 0.3, "b", lw=0.4); a.set_xlim(w.lo, w.hi); a.set_ylim(0.1, 1.15)
fig.tight_layout(); fig.savefig(HERE + "/plots/params_windows.png", dpi=70)

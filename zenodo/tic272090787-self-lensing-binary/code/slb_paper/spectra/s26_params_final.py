"""Final stellar parameters: solar-differential calibration of the PHOENIX grid fits of s20_params.py, window-to-window
scatter, and sensitivity of the star's fit to the instrumental-profile width (the Sun's profile is known exactly, the
star's only to ~7 per cent).  Output: data/params_final.json.     Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from astropy.table import Table
from scipy.ndimage import binary_dilation
from common import *
import templates as T, specfit as SF, lsf
raw = json.load(open(HERE + "/data/params_fit_raw.json")); SUN = raw["sun_true"]; ERR_INFL = raw["err_inflation"]
tab = Table.read(HERE + "/data/coadd_rest.fits"); wl = np.array(tab["wave_air"], float); LG = np.log(wl)
flux = np.array(tab["flux"], float); err = np.array(tab["err"], float)*ERR_INFL; tell = np.array(tab["telluric"], bool)
WINDOWS = [tuple(w) for w in raw["windows"]]
CORE_MASK = [(5167.32, 0.3), (5172.68, 0.35), (5183.60, 0.35), (6707.8, 0.8), (5577.34, 0.5), (6300.3, 0.5), (6363.8, 0.4), (6761.0, 7.0)]   # 6754-6768 A: co-add artefact (lamp cross-talk at an order overlap, single contribution)
sa = np.loadtxt(HERE + "/cache/solar/solarfluxintwl.asc", skiprows=14); sw = sa[:, 0]*10.0; sf = sa[:, 1]
lgs = np.arange(np.log(4950.0), np.log(6850.0), 0.4/C_KMS); sfl = np.interp(lgs, np.log(sw), sf)
from astropy.io import fits as _fits
_d = _fits.getdata(HERE + "/cache/skycalc/skytable_lasilla_am1.5_pwv3.5_air_R300000.fits"); _lam = np.array(_d["lam"], float)*10; _tm = np.array(_d["trans_ma"], float)
_lg = np.arange(np.log(_lam[0]), np.log(_lam[-1]), 0.5/C_KMS); _t = T.conv(np.interp(_lg, np.log(_lam), _tm), gauss_kernel_kms(6.4/2.3548, 0.5))
tell_sun = np.interp(LG, _lg, _t, left=1, right=1) < 0.99
def windows(which, scale=1.0, bad=None, vmac=None):
    out = []
    for k, (lo, hi) in enumerate(WINDOWS):
        m = (LG >= np.log(lo)) & (LG < np.log(hi)); fw0 = float(lsf.fwhm_coadd(0.5*(lo + hi)))
        use = ~tell[m] & ~tell_sun[m]
        for c, hw in CORE_MASK: use &= np.abs(wl[m] - c) > hw
        if bad is not None: use &= ~bad[k]
        if which == "star":
            out.append(SF.Window(lo, hi, LG[m], flux[m], err[m], use, fw0*scale, vmac if vmac is not None else raw["vmac_star"]))
        else:
            y = np.interp(LG[m], lgs, T.conv(sfl, gauss_kernel_kms(fw0/2.354820045, 0.4)))
            out.append(SF.Window(lo, hi, LG[m], y, np.where(np.isfinite(err[m]), err[m], np.nanmedian(err[m])), use, fw0, raw["vmac_sun"]))
    return out
Wsu = windows("sun"); bad = []
for w in Wsu:
    best = None
    for dv in np.arange(-2, 2.01, 0.1):
        c = np.sum(w.resid(SUN["teff"], SUN["logg"], SUN["mh"], SUN["vsini"], dv)**2)
        if best is None or c < best[0]: best = (c, dv)
    mod = w.model(SUN["teff"], SUN["logg"], SUN["mh"], SUN["vsini"], best[1]); bad.append(binary_dilation(np.abs(w.f - mod) > 0.04, iterations=5))
LOGG_PLX = raw["logg_parallax"]
sens = {}
for sc in (0.93, 0.86):
    Wst = windows("star", scale=sc, bad=bad)
    a = SF.fit(Wst, p0=(5500, 4.5, 0.3, 2.0)); b = SF.fit(Wst, p0=(5500, LOGG_PLX, 0.3, 2.0), fix=dict(logg=float(LOGG_PLX)))
    sens[f"lsf_x{sc}"] = dict(free=a, gfix=b)
    print(f"star, LSF x{sc}: free: Teff {a['teff']:.0f} logg {a['logg']:.3f} [M/H] {a['mh']:+.3f} vsini {a['vsini']:.2f} redchi {a['redchi']:.2f} | logg fixed: Teff {b['teff']:.0f} [M/H] {b['mh']:+.3f} vsini {b['vsini']:.2f}")
# ---- calibrated values
def cal(star, sun): return dict(teff=star["teff"] - sun["teff"] + SUN["teff"], logg=star["logg"] - sun["logg"] + SUN["logg"], mh=star["mh"] - sun["mh"] + SUN["mh"])
out = dict(sun_true=SUN, sun_fit_joint=raw["sun_joint"], star_fit_joint=raw["star_joint"], sun_fit_joint_gfix=raw["sun_joint_gfix"], star_fit_joint_gfix=raw["star_joint_gfix"], lsf_sensitivity=sens)
out["solar_offsets_joint"] = {k: raw["sun_joint"][k] - SUN[k] for k in ("teff", "logg", "mh")}
out["calibrated_joint_free"] = cal(raw["star_joint"], raw["sun_joint"]); out["calibrated_joint_gfix"] = cal(raw["star_joint_gfix"], raw["sun_joint_gfix"]); out["calibrated_joint_gfix"]["logg"] = LOGG_PLX
out["calibrated_joint_free_lsf093"] = cal(sens["lsf_x0.93"]["free"], raw["sun_joint"]); out["calibrated_joint_gfix_lsf093"] = cal(sens["lsf_x0.93"]["gfix"], raw["sun_joint_gfix"])
per = np.array([[cal(s_, u_)[k] for k in ("teff", "logg", "mh")] for s_, u_ in zip(raw["star_win"], raw["sun_win"])])
perg = np.array([[cal(s_, u_)[k] for k in ("teff", "mh")] for s_, u_ in zip(raw["star_win_gfix"], raw["sun_win_gfix"])])
out["per_window_calibrated_free"] = dict(windows=raw["windows"], teff=per[:, 0].tolist(), logg=per[:, 1].tolist(), mh=per[:, 2].tolist(),
                                         mean=per.mean(axis=0).tolist(), sd=per.std(axis=0, ddof=1).tolist(), sem=(per.std(axis=0, ddof=1)/3).tolist(), median=np.median(per, axis=0).tolist())
out["per_window_calibrated_gfix"] = dict(teff=perg[:, 0].tolist(), mh=perg[:, 1].tolist(), mean=perg.mean(axis=0).tolist(), sd=perg.std(axis=0, ddof=1).tolist(), sem=(perg.std(axis=0, ddof=1)/3).tolist())
rawstar = np.array([[s_[k] for k in ("teff", "logg", "mh")] for s_ in raw["star_win"]]); rawsun = np.array([[s_[k] for k in ("teff", "logg", "mh")] for s_ in raw["sun_win"]])
out["per_window_raw_sd"] = dict(star=rawstar.std(axis=0, ddof=1).tolist(), sun=rawsun.std(axis=0, ddof=1).tolist(), sun_mean_minus_true=(rawsun.mean(axis=0) - np.array([SUN["teff"], SUN["logg"], SUN["mh"]])).tolist())
print("per-window calibrated (free): Teff %.0f sd %.0f | logg %.3f sd %.3f | [M/H] %+.3f sd %.3f" % (per[:, 0].mean(), per[:, 0].std(ddof=1), per[:, 1].mean(), per[:, 1].std(ddof=1), per[:, 2].mean(), per[:, 2].std(ddof=1)))
print("per-window calibrated (logg fixed %.3f): Teff %.0f sd %.0f | [M/H] %+.3f sd %.3f" % (LOGG_PLX, perg[:, 0].mean(), perg[:, 0].std(ddof=1), perg[:, 1].mean(), perg[:, 1].std(ddof=1)))
print("joint calibrated free:", {k: round(v, 3) for k, v in out["calibrated_joint_free"].items()}, " gfix:", {k: round(v, 3) for k, v in out["calibrated_joint_gfix"].items()})
print("joint calibrated free, star LSF x0.93:", {k: round(v, 3) for k, v in out["calibrated_joint_free_lsf093"].items()}, " gfix:", {k: round(v, 3) for k, v in out["calibrated_joint_gfix_lsf093"].items()})
# ---- adopted: mean of the free-logg and parallax-logg calibrated joint solutions; errors = quadrature of (half the difference between
#      those two, window scatter (sd), LSF sensitivity, solar-offset size/2) with floors 100 K / 0.15 dex / 0.10 dex
A, B = out["calibrated_joint_free"], out["calibrated_joint_gfix"]; A2 = out["calibrated_joint_free_lsf093"]
teff = 0.5*(A["teff"] + B["teff"]); mh = 0.5*(A["mh"] + B["mh"]); logg = A["logg"]
e_teff = np.sqrt((0.5*(A["teff"] - B["teff"]))**2 + per[:, 0].std(ddof=1)**2 + (A2["teff"] - A["teff"])**2 + (0.5*out["solar_offsets_joint"]["teff"])**2)
e_logg = np.sqrt(per[:, 1].std(ddof=1)**2 + (A2["logg"] - A["logg"])**2 + (0.5*out["solar_offsets_joint"]["logg"])**2)
e_mh = np.sqrt((0.5*(A["mh"] - B["mh"]))**2 + per[:, 2].std(ddof=1)**2 + (A2["mh"] - A["mh"])**2 + (0.5*out["solar_offsets_joint"]["mh"])**2)
out["adopted"] = dict(teff=float(teff), e_teff=float(max(e_teff, 100.0)), e_teff_internal=float(e_teff), logg=float(logg), e_logg=float(max(e_logg, 0.15)), e_logg_internal=float(e_logg),
                      mh=float(mh), e_mh=float(max(e_mh, 0.10)), e_mh_internal=float(e_mh), logg_parallax=float(LOGG_PLX),
                      note="[M/H] is the PHOENIX scaled-solar metallicity, i.e. [Fe/H] to the extent that the alpha/Fe ratio is solar")
print("ADOPTED: Teff = %.0f +- %.0f (internal %.0f) K; log g = %.2f +- %.2f (internal %.2f); [M/H] = %+.2f +- %.2f (internal %.2f)" % (teff, max(e_teff, 100), e_teff, logg, max(e_logg, 0.15), e_logg, mh, max(e_mh, 0.10), e_mh))
json.dump(out, open(HERE + "/data/params_final.json", "w"), indent=1)

"""Projected rotation velocity.  The broadening of the co-added spectrum is compared with PHOENIX models at the fitted
parameters, broadened by (i) the instrumental profile (lamp-line widths, anchored in the object fibre by the telluric O2 B
band), (ii) radial-tangential macroturbulence zeta, (iii) rotation v sin i.  Because (ii) and (iii) are nearly degenerate at
this resolution, v sin i is derived as a function of the assumed zeta, and the whole chain is calibrated on the Kurucz solar
atlas degraded with the same instrumental profile (true v sin i = 1.8, zeta = 3.2 km/s) and tested by injecting extra rotation
into the solar atlas.  Output: data/vsini.json, plots/vsini.png.    Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from numpy.polynomial import legendre as L
from astropy.table import Table
from scipy.ndimage import binary_dilation
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import templates as T, specfit as SF, lsf
raw = json.load(open(HERE + "/data/params_fit_raw.json"))
ERR_INFL = raw["err_inflation"]
tab = Table.read(HERE + "/data/coadd_rest.fits"); wl = np.array(tab["wave_air"], float); LG = np.log(wl)
flux = np.array(tab["flux"], float); err = np.array(tab["err"], float)*ERR_INFL; tell = np.array(tab["telluric"], bool)
WINDOWS = [tuple(w) for w in raw["windows"]]
CORE_MASK = [(5167.32, 0.3), (5172.68, 0.35), (5183.60, 0.35), (6707.8, 0.8), (5577.34, 0.5), (6300.3, 0.5), (6363.8, 0.4), (6761.0, 7.0)]   # 6754-6768 A: co-add artefact (lamp cross-talk at an order overlap, single contribution)
sa = np.loadtxt(HERE + "/cache/solar/solarfluxintwl.asc", skiprows=14); sw = sa[:, 0]*10.0; sf = sa[:, 1]
DVF = 0.4; lgs = np.arange(np.log(4950.0), np.log(6850.0), DVF/C_KMS); sfl = np.interp(lgs, np.log(sw), sf)
from astropy.io import fits as _fits
_d = _fits.getdata(HERE + "/cache/skycalc/skytable_lasilla_am1.5_pwv3.5_air_R300000.fits"); _lam = np.array(_d["lam"], float)*10; _tm = np.array(_d["trans_ma"], float)
_lg = np.arange(np.log(_lam[0]), np.log(_lam[-1]), 0.5/C_KMS); _t = T.conv(np.interp(_lg, np.log(_lam), _tm), gauss_kernel_kms(6.4/2.3548, 0.5))
tell_sun = np.interp(LG, _lg, _t, left=1, right=1) < 0.99
P_STAR = raw["star_joint"]; P_SUN = raw["sun_joint"]
wa_ln = np.log(T.wave_air())
def native_interp(teff, logg, mh, lg):
    """spline-interpolated PHOENIX spectrum at native resolution on the fine ln-lambda grid lg"""
    wt = SF._WT(teff); wg = SF._WG(logg); wz = SF._WZ(mh)
    i0, i1 = np.searchsorted(wa_ln, [lg[0], lg[-1]]); i0 = max(i0 - 2, 0); i1 = min(i1 + 2, len(wa_ln))
    y = np.zeros(i1 - i0)
    for a, t in enumerate(SF.TEFF):
        if abs(wt[a]) < 1e-4: continue
        for b, g in enumerate(SF.LOGG):
            for c, z in enumerate(SF.MH):
                w = wt[a]*wg[b]*wz[c]
                if abs(w) < 1e-6: continue
                y += w*SF.native(t, g, z)[i0:i1]
    return np.interp(lg, wa_ln[i0:i1], y)
class W:
    def __init__(self, k, lo, hi, which, extra_rot=0.0, lsf_scale_data=1.0):
        m = (LG >= np.log(lo)) & (LG < np.log(hi)); self.lnw = LG[m]; self.lo, self.hi = lo, hi
        self.fw0 = float(lsf.fwhm_coadd(0.5*(lo + hi)))
        use = ~tell[m] & ~tell_sun[m]
        for c, hw in CORE_MASK: use &= np.abs(wl[m] - c) > hw
        e = np.where(np.isfinite(err[m]), err[m], np.nanmedian(err[m]))
        if which == "star":
            f = flux[m]; p = P_STAR
        else:
            y = T.conv(sfl, gauss_kernel_kms(self.fw0*lsf_scale_data/2.354820045, DVF))
            if extra_rot > 0: y = T.conv(y, rot_kernel_kms(extra_rot, DVF))
            f = np.interp(self.lnw, lgs, y); p = P_SUN
        self.f, self.e = f, e
        self.lgf = np.arange(self.lnw[0] - 80/C_KMS, self.lnw[-1] + 80/C_KMS, DVF/C_KMS)
        self.nat = native_interp(p["teff"], p["logg"], p["mh"], self.lgf)
        self.x = 2*(np.exp(self.lnw) - lo)/(hi - lo) - 1
        self.m = use & np.isfinite(f)
        self.badset = False
    def model(self, fwhm, zeta, vsini, dv):
        k = gauss_kernel_kms(fwhm/2.354820045, DVF)
        if zeta > 0.05: k = np.convolve(k, macro_kernel_kms(zeta, DVF))
        if vsini > 0.05: k = np.convolve(k, rot_kernel_kms(vsini, DVF))
        y = np.interp(self.lnw - np.log1p(dv/C_KMS), self.lgf, T.conv(self.nat, k))
        A = np.stack([y*L.legval(self.x, np.eye(4)[j]) for j in range(4)], axis=1); m = self.m
        cf, *_ = np.linalg.lstsq(A[m]/self.e[m, None], self.f[m]/self.e[m], rcond=None)
        return A @ cf
    def chi2(self, fwhm, zeta, vsini, dv):
        return float(np.sum((((self.f - self.model(fwhm, zeta, vsini, dv))/self.e)[self.m])**2))
    def best_dv(self, fwhm, zeta, vsini):
        dvs = np.arange(-0.6, 0.61, 0.1); c = [self.chi2(fwhm, zeta, vsini, d) for d in dvs]; return float(dvs[int(np.argmin(c))])
def setup(which, **kw):
    ws = [W(k, lo, hi, which, **kw) for k, (lo, hi) in enumerate(WINDOWS)]
    return ws
VS = np.arange(0.0, 9.01, 0.25)
def scan(ws, zeta, lsf_scale=1.0, bad=None):
    """chi2(vsini) per window (array [nwin, nvs]) with dv optimised once per window"""
    out = np.zeros((len(ws), len(VS)))
    for i, w in enumerate(ws):
        if bad is not None and not w.badset: w.m = w.m & ~bad[i]; w.badset = True
        dv = w.best_dv(w.fw0*lsf_scale, zeta, 2.0)
        out[i] = [w.chi2(w.fw0*lsf_scale, zeta, v, dv) for v in VS]
    return out
def vbest(c):
    i = int(np.argmin(c))
    if i == 0: return 0.0
    if i == len(c) - 1: return float(VS[-1])
    p = np.polyfit(VS[i-1:i+2], c[i-1:i+2], 2); return float(-p[1]/(2*p[0]))
# bad-model mask: where PHOENIX at the solar best fit misses the degraded Sun by > 4 per cent (same rule as s20)
sun = setup("sun"); star = setup("star")
bad = []
for w in sun:
    dv = w.best_dv(w.fw0, 3.2, 1.8); mod = w.model(w.fw0, 3.2, 1.8, dv); bad.append(binary_dilation(np.abs(w.f - mod) > 0.04, iterations=5))
out = dict(vs_grid=VS.tolist(), windows=[list(w) for w in WINDOWS], lsf_fwhm=[w.fw0 for w in star])
ZETAS = [0.0, 1.5, 2.0, 2.5, 3.0, 3.5]
SCALES = (0.95, 1.0, 1.05); OUTTAG = ""
if len(sys.argv) > 2:                      # e.g.  s21_vsini.py 0.85,0.90 _narrow   (extra LSF scales; skips the injection tests)
    SCALES = tuple(float(x) for x in sys.argv[1].split(",")); OUTTAG = sys.argv[2]
res = {}
for name, ws in (("sun", sun), ("star", star)):
    for z in ZETAS:
        for sc in SCALES:
            if name == "sun" and (sc != 1.0 or OUTTAG): continue
            c = scan(ws, z, sc, bad); tot = c.sum(axis=0)
            npix = sum(int(w.m.sum()) for w in ws); red = tot.min()/(npix - 5*len(ws))
            vb = vbest(tot); per = [vbest(ci) for ci in c]
            # 95% upper limit from Delta chi2 = 2.71 * redchi (errors rescaled to the model mismatch)
            dchi = (tot - tot.min())/red; i0 = int(np.argmin(tot)); up = VS[i0:][dchi[i0:] > 2.71]; ul = float(up[0]) if len(up) else float("nan")
            res[f"{name}|zeta{z}|lsf{sc}"] = dict(vsini=vb, per_window=per, redchi=float(red), ul95=ul, chi2=tot.tolist())
            print(f"{name:4s} zeta {z:.1f} LSF x{sc:.2f}: vsini = {vb:.2f} (95% UL {ul:.2f}); per window {np.round(per, 2)}; median {np.median(per):.2f}; redchi {red:.2f}")
out["scans"] = res
if OUTTAG:
    json.dump(out, open(HERE + f"/data/vsini_scans{OUTTAG}.json", "w"), indent=1); sys.exit(0)
# ---- injection test: extra rotation added to the solar atlas before the instrumental degradation is undone by the fit
inj = {}
for vinj in (0.0, 3.1, 6.2):
    ws = setup("sun", extra_rot=vinj)
    c = scan(ws, 3.2, 1.0, bad); tot = c.sum(axis=0); vb = vbest(tot); per = [vbest(ci) for ci in c]
    expect = float(np.sqrt(vinj**2 + 1.8**2))
    inj[str(vinj)] = dict(recovered=vb, expected_quadrature=expect, per_window=per)
    print(f"injection into the Sun: extra v sin i {vinj:.1f} -> recovered {vb:.2f} (quadrature expectation {expect:.2f}); per window {np.round(per, 2)}")
# sensitivity to a wrong LSF: data degraded with LSF x1.05 or x0.95 but modelled with the nominal LSF
for sc in (0.95, 1.05):
    ws = setup("sun", lsf_scale_data=sc); c = scan(ws, 3.2, 1.0, bad); inj[f"lsf_data_x{sc}"] = dict(recovered=vbest(c.sum(axis=0)))
    print(f"Sun degraded with LSF x{sc:.2f}, modelled with nominal LSF: recovered v sin i {inj[f'lsf_data_x{sc}']['recovered']:.2f} (true 1.8)")
out["injection"] = inj
json.dump(out, open(HERE + "/data/vsini_scans.json", "w"), indent=1)

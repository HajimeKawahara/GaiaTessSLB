"""Joint star + telluric model fit in one echelle order window (own code).
F(lambda) = Legendre(lambda) x S(lambda/(1+v_s/c)) x [T^alpha (x) Gauss(R)](lambda/(1+v_t/c))
S: broadened PHOENIX template (rest frame); T: ESO SkyCalc transmission (air, R = 300000, airmass 1.5).
Free: v_s, v_t, alpha (column scaling), R (resolving power of the telluric lines = instrumental profile)."""
import os, numpy as np
from numpy.polynomial import legendre as L
from scipy.optimize import least_squares
from scipy.ndimage import binary_dilation
from astropy.io import fits
from common import HERE, C_KMS, gauss_kernel_kms
import templates as T
_sky = None
DV_T = 0.25
def sky():
    global _sky
    if _sky is None:
        d = fits.getdata(os.path.join(HERE, "cache", "skycalc", "skytable_lasilla_am1.5_pwv3.5_air_R300000.fits"))
        lam = np.array(d["lam"], float)*10.0
        lg = np.arange(np.log(lam[0]), np.log(lam[-1]), DV_T/C_KMS)
        _sky = dict(lg=lg, trans=np.interp(lg, np.log(lam), np.array(d["trans"], float)), emis=np.interp(lg, np.log(lam), np.array(d["flux"], float)))
    return _sky
def tell_model(lnw, v_t, alpha, R):
    s = sky(); i0, i1 = np.searchsorted(s["lg"], [lnw.min() - 3e-4, lnw.max() + 3e-4])
    t = np.clip(s["trans"][i0:i1], 1e-6, 1)**alpha
    t = T.conv(t, gauss_kernel_kms(C_KMS/R/2.354820045, DV_T))
    return np.interp(lnw - np.log1p(v_t/C_KMS), s["lg"][i0:i1], t)
def fit(w, f, sig, lo, hi, lgT=None, fT=None, vs0=0.0, ndeg=3, fit_star=True, p0=None, mask=(), fix_R=None):
    m = (w >= lo) & (w < hi) & np.isfinite(f) & np.isfinite(sig) & (f > 0)
    for c, hw in mask: m &= np.abs(w - c) > hw
    ww, ff, ss = w[m], f[m], sig[m]; lnw = np.log(ww); x = 2*(ww - lo)/(hi - lo) - 1
    good = np.ones(len(ww), bool)
    def model(p, sel=slice(None), full=False):
        v_s, v_t, alpha, R = p
        if fix_R: R = fix_R
        tm = tell_model(lnw, v_t, alpha, R)
        st = np.interp(lnw - np.log1p(v_s/C_KMS), lgT, fT) if lgT is not None else np.ones(len(ww))
        base = tm*st
        A = np.stack([base*L.legval(x, np.eye(ndeg + 1)[k]) for k in range(ndeg + 1)], axis=1)
        g = good if not full else np.ones(len(ww), bool)
        cf, *_ = np.linalg.lstsq(A[good]/ss[good, None], ff[good]/ss[good], rcond=None)
        return A @ cf
    def resid(p): return ((ff - model(p))/ss)[good]
    p = np.array(p0 if p0 is not None else [vs0, 0.0, 1.0, 48000.0])
    lb = [vs0 - 15 if fit_star else vs0 - 1e-6, -15, 0.05, 20000]; ub = [vs0 + 15 if fit_star else vs0 + 1e-6, 15, 8, 120000]
    for it in range(3):
        r = least_squares(resid, p, bounds=(lb, ub), x_scale=[1, 1, 0.3, 5000], diff_step=[1e-3, 1e-3, 1e-3, 1e-3])
        p = r.x; mod = model(p); rr = (ff - mod)/ss
        sc = 1.4826*np.median(np.abs(rr[good]))
        spike = (rr > 5*sc) & (ff > 1.05*np.percentile(mod, 97))
        good = ~binary_dilation(spike, iterations=4)
    ndof = good.sum() - 4 - (ndeg + 1); redchi = np.sum(rr[good]**2)/ndof
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac)*redchi; err = np.sqrt(np.diag(cov))
    except Exception:
        err = np.full(4, np.nan)
    return dict(v_s=p[0], v_t=p[1], alpha=p[2], R=p[3], e_v_s=err[0], e_v_t=err[1], e_alpha=err[2], e_R=err[3], redchi=redchi, npix=int(good.sum()),
                w=ww, f=ff, model=mod, good=good, depth=float(1 - np.min(tell_model(lnw, p[1], p[2], p[3]))))

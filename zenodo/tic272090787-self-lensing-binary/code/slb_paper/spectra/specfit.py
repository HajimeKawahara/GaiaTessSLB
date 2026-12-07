"""Grid fitting of stellar parameters with PHOENIX-ACES spectra (own code).
Node spectra (Teff 5000..6200/100, log g 4.0/4.5/5.0, [M/H] -0.5/0/+0.5/+1.0) are broadened once per window with the Gaussian
instrumental profile and radial-tangential macroturbulence, spline-interpolated in (Teff, log g, [M/H]), rotationally
broadened (v sin i), shifted (dv) and multiplied by a Legendre continuum fitted linearly."""
import os, numpy as np
from numpy.polynomial import legendre as L
from scipy.optimize import least_squares
from common import HERE, C_KMS, gauss_kernel_kms, rot_kernel_kms, macro_kernel_kms
import templates as T
TEFF = np.arange(5000, 6300, 100); LOGG = np.array([4.0, 4.5, 5.0]); MH = np.array([-0.5, 0.0, 0.5, 1.0])
from scipy.interpolate import CubicSpline as _CS
_WT = _CS(TEFF, np.eye(len(TEFF)), bc_type="natural"); _WG = _CS(LOGG, np.eye(len(LOGG)), bc_type="natural"); _WZ = _CS(MH, np.eye(len(MH)), bc_type="natural")
_native = {}
def native(t, g, z):
    k = (int(t), float(g), float(z))
    if k not in _native: _native[k] = T.phx_native(*k).astype(np.float32)
    return _native[k]
def vmac_doyle(teff, logg):
    """Doyle et al. (2014, MNRAS 444, 3592) radial-tangential macroturbulence calibration [km/s]."""
    return 3.21 + 2.33e-3*(teff - 5777) + 2.00e-6*(teff - 5777)**2 - 2.00*(logg - 4.44)
class Window:
    def __init__(self, lo, hi, lnw, flux, err, mask, fwhm_kms, vmac, ndeg=3, name=""):
        """lnw: uniform ln-lambda grid (step DV km/s) of the window; mask: True = use."""
        self.lo, self.hi, self.lnw, self.f, self.e, self.m, self.ndeg, self.name = lo, hi, lnw, flux, err, mask & np.isfinite(flux) & np.isfinite(err), ndeg, name or f"{lo:.0f}-{hi:.0f}"
        self.dv = float(np.median(np.diff(lnw)))*C_KMS
        self.x = 2*(np.exp(lnw) - lo)/(hi - lo) - 1
        self.fwhm, self.vmac = fwhm_kms, vmac
        self.build()
    def build(self):
        wa = np.log(T.wave_air()); dvf = T.DV_FINE
        lg = np.arange(self.lnw[0] - 60/C_KMS, self.lnw[-1] + 60/C_KMS, dvf/C_KMS)
        i0, i1 = np.searchsorted(wa, [lg[0], lg[-1]]); i0 = max(i0 - 2, 0); i1 = min(i1 + 2, len(wa))
        kern = np.convolve(gauss_kernel_kms(self.fwhm/2.354820045, dvf), macro_kernel_kms(self.vmac, dvf))
        cube = np.empty((len(TEFF), len(LOGG), len(MH), len(self.lnw)), np.float32)
        for a, t in enumerate(TEFF):
            for b, g in enumerate(LOGG):
                for c, z in enumerate(MH):
                    y = np.interp(lg, wa[i0:i1], native(t, g, z)[i0:i1])
                    y = T.conv(y, kern)
                    # extended by 40 km/s on both sides to allow rotational broadening and shifts
                    cube[a, b, c] = np.interp(self.lnw, lg, y)
        self.cube = cube; self._lg_ext = None
    def interp(self, teff, logg, mh):
        """Smooth interpolation in the grid: natural cubic splines along Teff (13 nodes) and [M/H] (4 nodes), quadratic
        (3-node spline) along log g; implemented as weights on the node spectra (no kinks at the nodes)."""
        wa = _WT(np.clip(teff, TEFF[0], TEFF[-1])); wb = _WG(np.clip(logg, LOGG[0], LOGG[-1])); wc = _WZ(np.clip(mh, MH[0], MH[-1]))
        y = np.tensordot(wa.astype(np.float32), self.cube, axes=(0, 0)); y = np.tensordot(wb.astype(np.float32), y, axes=(0, 0))
        return (wc.astype(np.float32) @ y).astype(float)
    def model(self, teff, logg, mh, vsini, dv, return_cont=False):
        y = self.interp(teff, logg, mh)
        if vsini > 0.05: y = T.conv(y, rot_kernel_kms(vsini, self.dv))
        if dv != 0: y = np.interp(self.lnw - np.log1p(dv/C_KMS), self.lnw, y)
        A = np.stack([y*L.legval(self.x, np.eye(self.ndeg + 1)[k]) for k in range(self.ndeg + 1)], axis=1)
        m = self.m
        cf, *_ = np.linalg.lstsq(A[m]/self.e[m, None], self.f[m]/self.e[m], rcond=None)
        mod = A @ cf
        return (mod, L.legval(self.x, cf)*np.max(y)) if return_cont else mod
    def resid(self, teff, logg, mh, vsini, dv):
        return ((self.f - self.model(teff, logg, mh, vsini, dv))/self.e)[self.m]
BOUNDS = ([5000, 4.0, -0.5, 0.0], [6200, 5.0, 1.0, 15.0])
def fit(windows, p0=(5600, 4.5, 0.2, 4.0), fix=None, prior=None):
    """Joint fit of (Teff, logg, [M/H], vsini) + one dv per window. fix: dict name->value held fixed.
    prior: dict name->(mean, sigma) Gaussian priors.  Returns dict with best fit, formal errors (scaled by sqrt(redchi))."""
    names = ["teff", "logg", "mh", "vsini"]; fix = fix or {}; prior = prior or {}
    free = [n for n in names if n not in fix]
    scale = dict(teff=100.0, logg=0.2, mh=0.2, vsini=1.0)
    def unpack(q):
        th = dict(fix); k = 0
        for n in free: th[n] = q[k]*scale[n]; k += 1
        return th, q[k:]
    def res(q):
        th, dvs = unpack(q)
        r = [w.resid(th["teff"], th["logg"], th["mh"], th["vsini"], dv) for w, dv in zip(windows, dvs)]
        for n, (mu, sg) in prior.items():
            if n in free: r.append(np.array([(th[n] - mu)/sg]))
        return np.concatenate(r)
    q0 = [dict(zip(names, p0))[n]/scale[n] for n in free] + [0.0]*len(windows)
    lb = [BOUNDS[0][names.index(n)]/scale[n] for n in free] + [-3.0]*len(windows); ub = [BOUNDS[1][names.index(n)]/scale[n] for n in free] + [3.0]*len(windows)
    q0 = np.clip(q0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
    r = least_squares(res, q0, bounds=(lb, ub), diff_step=2e-3, x_scale=1.0)
    th, dvs = unpack(r.x); npix = sum(int(w.m.sum()) for w in windows); ndof = npix - len(r.x) - sum(w.ndeg + 1 for w in windows)
    chi2 = float(np.sum(r.fun**2)); redchi = chi2/ndof
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac)*redchi; err = np.sqrt(np.diag(cov))
    except Exception:
        err = np.full(len(r.x), np.nan)
    out = dict(th); out.update({f"e_{n}": float(err[k]*scale[n]) for k, n in enumerate(free)})
    out.update(dv=[float(x) for x in dvs], chi2=chi2, redchi=redchi, npix=npix, at_bound=[n for k, n in enumerate(free) if (abs(r.x[k] - lb[k]) < 1e-3 or abs(r.x[k] - ub[k]) < 1e-3)])
    return out

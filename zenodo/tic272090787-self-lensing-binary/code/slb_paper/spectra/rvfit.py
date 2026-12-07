"""Chunk-wise template matching for radial velocities (own code).
model(lambda) = Legendre continuum(lambda) x template(lambda / (1 + v/c)); chi^2(v) scanned, parabola at the minimum.
Emission spikes (lamp cross-talk, cosmic rays) are clipped iteratively; sky-line and bad-template regions can be masked."""
import numpy as np
from numpy.polynomial import legendre as L
from scipy.ndimage import binary_dilation
from common import C_KMS

def design(x, tpl, ndeg):
    return np.stack([tpl*L.legval(x, np.eye(ndeg + 1)[k]) for k in range(ndeg + 1)], axis=1)

def _solve(v, lw, f, wt, x, lgT, fT, ndeg):
    tpl = np.interp(lw - np.log1p(v/C_KMS), lgT, fT)
    A = design(x, tpl, ndeg)
    coef, *_ = np.linalg.lstsq(A*wt[:, None], f*wt, rcond=None)
    mod = A @ coef
    return np.sum(((f - mod)*wt)**2), mod, coef, tpl

def fit_chunk(w, f, lo, hi, lgT, fT, v0, ndeg=4, vwide=40.0, mask_obs=(), mask_rest=(), min_pix=300, return_model=False):
    """w, f: observed wavelength (A) and flux. lgT, fT: ln(lambda) and flux of the template (rest frame).
    mask_obs: list of (centre, halfwidth) in the observed frame; mask_rest: same in the stellar rest frame (uses v0).
    Returns dict with rv, formal error (Delta chi2 = 1 after rescaling, x sqrt(2) for 2x-oversampled bins) or None."""
    m = (w >= lo) & (w < hi) & np.isfinite(f) & (f > 0)
    for c, hw in mask_obs: m &= np.abs(w - c) > hw
    for c, hw in mask_rest: m &= np.abs(w/(1 + v0/C_KMS) - c) > hw
    if m.sum() < min_pix: return None
    ww, ff = w[m], f[m]; lw = np.log(ww); x = 2*(ww - lo)/(hi - lo) - 1
    good = np.ones(len(ww), bool); wt = np.ones(len(ww)); vbest = v0
    for it in range(4):
        if it == 0:
            vs = np.arange(v0 - vwide, v0 + vwide + 0.5, 1.0)
        else:
            vs = np.arange(vbest - 2.5, vbest + 2.5 + 0.125, 0.25)
        c = np.array([_solve(v, lw[good], ff[good], wt[good], x[good], lgT, fT, ndeg)[0] for v in vs])
        i = int(np.argmin(c))
        if i < 2 or i > len(c) - 3: return None
        pp = np.polyfit(vs[i-2:i+3], c[i-2:i+3], 2)
        if pp[0] <= 0: return None
        vbest = -pp[1]/(2*pp[0])
        c2, mod, coef, tpl = _solve(vbest, lw[good], ff[good], wt[good], x[good], lgT, fT, ndeg)
        tall = np.interp(lw - np.log1p(vbest/C_KMS), lgT, fT)
        cont = L.legval(x, coef); modall = cont*tall
        r = ff - modall
        sc = 1.4826*np.median(np.abs(r[good]/np.sqrt(np.clip(modall[good], 1e-9, None))))
        sig = sc*np.sqrt(np.clip(modall, 1e-9, None)); wt = 1/sig
        spike = (r > 5*sig) & (ff > 1.06*cont*np.percentile(tall, 99))          # above the continuum: not a line-depth mismatch
        good = ~binary_dilation(spike, iterations=6)
        contrast = (c.max() - c.min())/max(c.min(), 1e-30)
    ndof = good.sum() - (ndeg + 1) - 1
    redchi = c.min()/ndof
    eform = np.sqrt(redchi/pp[0])*np.sqrt(2.0)
    out = dict(lo=lo, hi=hi, rv=float(vbest), e_formal=float(eform), redchi=float(redchi), npix=int(good.sum()), fbad=float(1 - good.mean()),
               snr=float(np.median(modall/sig)), chi2_contrast=float((c.max() - c.min())/c.min()))
    if return_model:
        out.update(w=ww, f=ff, model=modall, cont=cont, good=good, sig=sig)
    return out

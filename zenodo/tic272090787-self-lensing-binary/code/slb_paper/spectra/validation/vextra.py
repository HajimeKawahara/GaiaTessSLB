"""Additional frame-generic pieces transcribed from the target analysis (own code):
 - skyline(): night-sky [O I] emission line in the object fibre (as in ../s13_telluric_check.py);
 - recover_drs(): dispersion relation applied by the FEROS DRS to an order, recovered by matching the extracted (stage 5)
   and rebinned (stage 6) spectra (as in ../s11_dispersion.py)."""
import os, sys
import numpy as np
from numpy.polynomial import chebyshev as Ch
from scipy.optimize import curve_fit
import vcal
from vcal import C_KMS, NPX, drs, rvfit
X = np.arange(NPX); XN = 2*X/(NPX - 1) - 1; DEG = 6

def skyline(label, lam0, lgT, fT, v_star_topo, wave_func=None):
    """Gaussian fit to the sky emission line after subtracting a local stellar model; returns list of dicts (one per order
    that contains the line), velocities in the observatory frame."""
    out = []
    for o in range(39):
        w, f, s = vcal.order(label, o)
        if wave_func is not None: w = wave_func(label, o)
        if not (w[150] < lam0 < w[-150]): continue
        rr = rvfit.fit_chunk(w, f, lam0 - 7, lam0 + 7, lgT, fT, v_star_topo, ndeg=3, vwide=25, mask_obs=[(lam0, 0.45)], return_model=True, min_pix=150)
        if rr is None: continue
        m = (w > lam0 - 1.5) & (w < lam0 + 1.5)
        tpl = np.interp(np.log(w[m]) - np.log1p(rr["rv"]/C_KMS), lgT, fT)
        ratio = np.interp(w[m], rr["w"], rr["model"]/np.interp(np.log(rr["w"]) - np.log1p(rr["rv"]/C_KMS), lgT, fT))
        resid = f[m] - ratio*tpl; vel = (w[m]/lam0 - 1)*C_KMS; cont = np.median(ratio*tpl)
        g = lambda v, A, mu, sg: A*np.exp(-0.5*((v - mu)/sg)**2)
        try:
            pg, cv = curve_fit(g, vel, resid, p0=[resid.max(), 0.0, 2.8], sigma=s[m], absolute_sigma=True, bounds=([0, -12, 1.5], [np.inf, 12, 6]))
            eg = np.sqrt(np.diag(cv))
        except Exception: continue
        snr = pg[0]/eg[0] if eg[0] > 0 else 0
        # nearest strong stellar feature: depth of the template at the line position (blend indicator)
        tdepth = 1 - np.interp(np.log(lam0) - np.log1p(rr["rv"]/C_KMS), lgT, fT)/np.percentile(np.interp(np.log(rr["w"]) - np.log1p(rr["rv"]/C_KMS), lgT, fT), 95)
        out.append(dict(order=o, v=float(pg[1]), e_v=float(eg[1]), amp_over_cont=float(pg[0]/cont), sigma_kms=float(pg[2]), snr=float(snr),
                        pixel=float(np.interp(lam0, w, X)), template_depth_at_line=float(tdepth), v_star_local=float(rr["rv"])))
    return out

def _recover(ext, reb, ws, n):
    wl = ws + 0.03*np.arange(n); r = reb[:n]
    lam = ws + (wl[-1] - ws)*X/(NPX - 1)
    coef = None
    for it, (hw, smax, ds) in enumerate([(150, 160, 1.0), (120, 30, 0.5), (100, 6, 0.25), (100, 2.0, 0.1), (100, 1.0, 0.05)]):
        xs, ls, q = [], [], []
        for xc in range(120, NPX - 119, 80):
            seg = slice(max(0, xc - hw), min(NPX, xc + hw + 1)); e = ext[seg]
            if np.sum(e != 0) < 0.8*len(e) or np.std(e) == 0: continue
            sh = np.arange(-smax, smax + ds/2, ds); cc = np.full(len(sh), np.nan)
            xx = X[seg].astype(float)
            for k, s in enumerate(sh):
                lw = np.interp(xx + s, X, lam, left=np.nan, right=np.nan)
                if np.any(~np.isfinite(lw)) or lw.min() < wl[0] or lw.max() > wl[-1]: continue
                m = np.interp(lw, wl, r)
                a = e - e.mean(); b = m - m.mean(); den = np.sqrt(np.sum(a*a)*np.sum(b*b))
                cc[k] = np.sum(a*b)/den if den > 0 else np.nan
            if np.all(np.isnan(cc)): continue
            i = int(np.nanargmax(cc))
            if i < 1 or i > len(sh) - 2 or not np.isfinite(cc[i-1]) or not np.isfinite(cc[i+1]): continue
            den = cc[i-1] - 2*cc[i] + cc[i+1]
            s_best = sh[i] + (0.5*ds*(cc[i-1] - cc[i+1])/den if den < 0 else 0.0)
            xs.append(xc); ls.append(np.interp(xc + s_best, X, lam)); q.append(cc[i])
        xs, ls, q = np.array(xs), np.array(ls), np.array(q)
        if len(xs) < DEG + 4: return None
        good = q > max(0.5, np.median(q) - 0.3)
        for _ in range(3):
            if good.sum() < DEG + 4: return None
            coef = Ch.chebfit(2*xs[good]/(NPX - 1) - 1, ls[good], DEG)
            res = ls - Ch.chebval(2*xs/(NPX - 1) - 1, coef)
            sd = 1.4826*np.median(np.abs(res[good])); good = (q > 0.5) & (np.abs(res) < max(5*sd, 1e-4))
        lam = Ch.chebval(XN, coef)
    disp = np.gradient(lam)
    return coef, float(np.std(res[good])/np.median(disp)), int(good.sum()), float(np.median(q[good]))
def recover_drs(label, fibre=1, orders=range(39)):
    """Chebyshev coefficients [39, 7] of the wavelengths the DRS assigned to the pixels of each order of this frame
    (as written by the DRS, i.e. including its barycentric shift), and the rms of the recovery in pixels. Cached in out/."""
    fn = os.path.join(vcal.F.OUT, f"drsdisp_{label}_f{fibre}.npz")
    if os.path.exists(fn):
        z = np.load(fn); return z["coef"], z["rms"]
    ext, _ = vcal.image(label, f"105{fibre}"); reb, h = vcal.image(label, f"106{fibre}")
    ws = drs.descriptor(h, "WSTART"); npt = drs.descriptor(h, "NPTOT", typ=int)
    C = np.full((39, DEG + 1), np.nan); rms = np.full(39, np.nan)
    for o in orders:
        r = _recover(ext[o], reb[o], ws[o], npt[o])
        if r is None: continue
        C[o], rms[o] = r[0], r[1]
    np.savez(fn, coef=C, rms=rms); return C, rms
def wave_drs_topo(label, o, x=X.astype(float)):
    """Wavelengths of the archive (pipeline) solution of this frame, with the pipeline's barycentric shift removed."""
    if vcal.is_target(label):
        return vcal.wavecal.wave_drs(int(label[-1]), o, x)/(1 + vcal.epoch_info(label)["bc_header"]/C_KMS)
    C, rms = recover_drs(label)
    return Ch.chebval(2*x/(NPX - 1) - 1, C[o])/(1 + vcal.epoch_info(label)["bc_header"]/C_KMS)

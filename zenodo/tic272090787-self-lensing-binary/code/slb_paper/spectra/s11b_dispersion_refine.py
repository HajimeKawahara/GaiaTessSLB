"""Second pass of the dispersion-relation recovery for the reference epoch (3), object fibre: orders whose first-pass fit
(s11_dispersion.py) was poor are re-done starting from a global echelle model  m*lambda = F(x, m)  (2-D Chebyshev fitted to the
well-recovered orders; m = 63 - order index), followed by the same local cross-correlation refinement in narrow windows.
Updates data/dispersion_recovered.npz in place (coef_e3_f1, rmspix_e3_f1); keeps the first-pass result as coef_e3_f1_pass1.
Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from numpy.polynomial import chebyshev as Ch
from common import *
import drs
NPX = 4096; X = np.arange(NPX); XN = 2*X/(NPX - 1) - 1; DEG = 6
d = dict(np.load(HERE + "/data/dispersion_recovered.npz"))
C = d["coef_e3_f1_pass1"].copy() if "coef_e3_f1_pass1" in d else d["coef_e3_f1"].copy()
rms = d["rmspix_e3_f1_pass1"].copy() if "rmspix_e3_f1_pass1" in d else d["rmspix_e3_f1"].copy()
d["coef_e3_f1_pass1"] = C.copy(); d["rmspix_e3_f1_pass1"] = rms.copy()
good = np.where(np.isfinite(rms) & (rms < 0.012))[0]; good = good[(good >= 9) & (good <= 38)]
print("well-recovered orders used for the global model:", good)
xs = np.linspace(-1, 1, 41); m_of = lambda o: 63 - o
def vander(xn, mn):
    return np.stack([Ch.chebval(xn, np.eye(7)[i])*Ch.chebval(mn, np.eye(5)[k]) for i in range(7) for k in range(5)], axis=-1)
mnorm = lambda m: 2*(m - 25)/38 - 1
XX, YY, ZZ = [], [], []
for o in good:
    XX.append(xs); YY.append(np.full(len(xs), mnorm(m_of(o)))); ZZ.append(m_of(o)*Ch.chebval(xs, C[o]))
XX, YY, ZZ = map(np.concatenate, (XX, YY, ZZ))
cf, *_ = np.linalg.lstsq(vander(XX, YY), ZZ, rcond=None)
res = ZZ - vander(XX, YY) @ cf
print("global model residual on good orders: rms %.4f A*m -> %.4f A at m=40 (%.3f px)" % (res.std(), res.std()/40, res.std()/40/0.045))
def predict(o): return vander(XN, np.full(NPX, mnorm(m_of(o)))) @ cf/m_of(o)
ext, _ = drs.image(3, "1051"); reb, h = drs.image(3, "1061"); ws = drs.descriptor(h, "WSTART"); npt = drs.descriptor(h, "NPTOT", typ=int)
def refine(e, r, ws_, n, lam):
    wl = ws_ + 0.03*np.arange(n); r = r[:n]; coef = None; out = None
    for hw, smax, ds in [(120, 12, 0.25), (100, 3.0, 0.1), (100, 1.0, 0.05), (100, 0.6, 0.03)]:
        xs_, ls, q = [], [], []
        for xc in range(120, NPX - 119, 80):
            seg = slice(max(0, xc - hw), min(NPX, xc + hw + 1)); ee = e[seg]
            if np.sum(ee != 0) < 0.8*len(ee) or np.std(ee) == 0: continue
            sh = np.arange(-smax, smax + ds/2, ds); cc = np.full(len(sh), np.nan); xx = X[seg].astype(float)
            for k, s in enumerate(sh):
                lw = np.interp(xx + s, X, lam, left=np.nan, right=np.nan)
                if np.any(~np.isfinite(lw)) or lw.min() < wl[0] or lw.max() > wl[-1]: continue
                mm = np.interp(lw, wl, r); a = ee - ee.mean(); b = mm - mm.mean(); den = np.sqrt(np.sum(a*a)*np.sum(b*b))
                cc[k] = np.sum(a*b)/den if den > 0 else np.nan
            if np.all(np.isnan(cc)): continue
            i = int(np.nanargmax(cc))
            if i < 1 or i > len(sh) - 2 or not np.isfinite(cc[i-1]) or not np.isfinite(cc[i+1]): continue
            den = cc[i-1] - 2*cc[i] + cc[i+1]; sb = sh[i] + (0.5*ds*(cc[i-1] - cc[i+1])/den if den < 0 else 0.0)
            xs_.append(xc); ls.append(np.interp(xc + sb, X, lam)); q.append(cc[i])
        xs_, ls, q = np.array(xs_), np.array(ls), np.array(q)
        if len(xs_) < DEG + 6: return None
        g = q > 0.9
        if g.sum() < DEG + 6: g = q > np.percentile(q, 40)
        for _ in range(4):
            coef = Ch.chebfit(2*xs_[g]/(NPX - 1) - 1, ls[g], DEG); rr = ls - Ch.chebval(2*xs_/(NPX - 1) - 1, coef)
            sd = 1.4826*np.median(np.abs(rr[g])); g2 = (q > 0.5) & (np.abs(rr) < max(4*sd, 2e-4))
            if g2.sum() < DEG + 6: break
            g = g2
        lam = Ch.chebval(XN, coef); out = (coef, float(np.std(rr[g])/np.median(np.gradient(lam))), int(g.sum()))
    return out
for o in range(5, 39):
    if o in good: continue
    lam0 = predict(o)
    r = refine(ext[o], reb[o], ws[o], npt[o], lam0)
    if r is None: print(f"order {o}: refinement failed; keeping pass-1 (rms {rms[o]})"); continue
    dl = (Ch.chebval(XN, r[0]) - lam0)/np.gradient(lam0)
    print(f"order {o}: pass-1 rms {rms[o]:.3f} px -> refined rms {r[1]:.4f} px ({r[2]} segments); refined minus global model: median {np.median(dl):+.3f} px, range {dl.min():+.2f}..{dl.max():+.2f} px")
    if r[1] < 0.03: C[o] = r[0]; rms[o] = r[1]
d["coef_e3_f1"] = C; d["rmspix_e3_f1"] = rms
np.savez(HERE + "/data/dispersion_recovered.npz", **d)
print("final rms per order (px):", np.round(rms, 3))

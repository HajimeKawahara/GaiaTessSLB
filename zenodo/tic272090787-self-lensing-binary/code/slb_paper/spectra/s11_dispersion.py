"""Recover the dispersion relation lambda(x) that the FEROS DRS applied to each order, fibre and epoch, by matching the
flat-fielded extracted spectrum in pixel space (stage 5) to the same spectrum after the DRS rebinning (stage 6).
Both are the same data, so the mapping is recovered to ~0.01 pixel.  Output: data/dispersion_recovered.npz
(Chebyshev degree-6 coefficients on x in [0,4095], one set per epoch/fibre/order, wavelengths as written by the DRS,
i.e. including the pipeline barycentric shift) and plots/dispersion_error_map.png.   Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from numpy.polynomial import chebyshev as Ch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import drs
NPX = 4096; X = np.arange(NPX); XN = 2*X/(NPX - 1) - 1
DEG = 6
def recover(ext, reb, ws, n):
    wl = ws + 0.03*np.arange(n); r = reb[:n]
    lam = ws + (wl[-1] - ws)*X/(NPX - 1)                 # first guess: linear between the ends of the rebinned order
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
out = {}
for epn in (1, 2, 3):
    for fib in (1, 2):
        ext, _ = drs.image(epn, f"105{fib}"); reb, h = drs.image(epn, f"106{fib}")
        ws = drs.descriptor(h, "WSTART"); npt = drs.descriptor(h, "NPTOT", typ=int)
        C = np.full((39, DEG + 1), np.nan); rms = np.full(39, np.nan); ng = np.zeros(39, int)
        for o in range(39):
            r = recover(ext[o], reb[o], ws[o], npt[o])
            if r is None: continue
            C[o], rms[o], ng[o] = r[0], r[1], r[2]
        out[f"coef_e{epn}_f{fib}"] = C; out[f"rmspix_e{epn}_f{fib}"] = rms; out[f"wstart_e{epn}_f{fib}"] = ws; out[f"nptot_e{epn}_f{fib}"] = npt
        print(f"epoch {epn} fibre {fib}: orders recovered {np.sum(np.isfinite(rms))}/39, median rms of segment points {np.nanmedian(rms):.4f} px, max {np.nanmax(rms):.4f} px; n segments median {np.median(ng)}")
        print("    rms px per order:", np.round(rms, 3))
        print("    end check (lambda(0)-WSTART, lambda(4095)-WEND) for orders 10,20,30:", [(round(float(Ch.chebval(-1, C[o]) - ws[o]), 3), round(float(Ch.chebval(1, C[o]) - ws[o] - 0.03*(npt[o]-1)), 3)) for o in (10, 20, 30)])
np.savez(HERE + "/data/dispersion_recovered.npz", **out)

# ---- error maps: solution of epoch e relative to epoch 3 at fixed pixel, in km/s, after removing the difference in barycentric shift
ep = json.load(open(HERE + "/data/epochs.json")); bc = [e["barycorr_header_kms"] for e in ep]
fig, ax = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
for a_, fib in zip(ax, (1, 2)):
    for b_, epn in zip(a_, (1, 2)):
        for o in range(1, 39):
            l_e = Ch.chebval(XN, out[f"coef_e{epn}_f{fib}"][o]); l_3 = Ch.chebval(XN, out[f"coef_e3_f{fib}"][o])
            dv = (l_e/l_3 - 1)*C_KMS - (bc[epn-1] - bc[2])
            b_.plot(l_3, dv, lw=0.8)
        b_.set_title(f"fibre {fib} ({'object' if fib == 1 else 'lamp'}): DRS solution epoch {epn} minus epoch 3 at fixed pixel, minus d(barycorr)"); b_.set_ylim(-45, 45) if fib == 1 else b_.set_ylim(-8, 8)
        b_.axhline(0, color="k", lw=0.5); b_.set_ylabel("km/s")
ax[1, 0].set_xlabel("wavelength [A]"); ax[1, 1].set_xlabel("wavelength [A]")
fig.tight_layout(); fig.savefig(HERE + "/plots/dispersion_error_map.png", dpi=90)

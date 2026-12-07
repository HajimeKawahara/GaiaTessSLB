"""Instrumental drift of the spectral format between epochs, measured in PIXEL space from the simultaneous ThAr+Ne lamp
spectra in the second fibre (DRS stage 4 products, EXTR_SCI_2): cross-correlation of epoch e against epoch 3 in segments
of each order. No wavelength solution is involved.  Output: data/lamp_drift.npz (+ smooth 2-D model), plots/lamp_drift.png.
Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from numpy.polynomial import chebyshev as Ch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import drs
NPX = 4096; X = np.arange(NPX)
def prep(y):
    y = np.clip(y, 0, None)
    return np.log10(1 + y/np.maximum(np.median(y[y > 0]) if np.any(y > 0) else 1.0, 1e-9))     # compress the dynamic range
def seg_shift(a, b, smax=6.0, ds=0.1):
    """shift s (pixels) such that b(x) ~ a(x - s): feature at x in a appears at x + s in b"""
    x = np.arange(len(a), dtype=float); inner = slice(8, len(a) - 8)
    sh = np.arange(-smax, smax + ds/2, ds); cc = np.empty(len(sh))
    bb = b[inner] - b[inner].mean()
    for k, s in enumerate(sh):
        aa = np.interp(x[inner] - s, x, a); aa = aa - aa.mean()
        cc[k] = np.sum(aa*bb)/np.sqrt(np.sum(aa*aa)*np.sum(bb*bb))
    i = int(np.argmax(cc))
    if i < 2 or i > len(sh) - 3: return np.nan, cc[i]
    p = np.polyfit(sh[i-2:i+3], cc[i-2:i+3], 2)
    return -p[1]/(2*p[0]), cc[i]
lamp3, _ = drs.image(3, "1042")
res = {}
fig, ax = plt.subplots(2, 2, figsize=(15, 9))
for j, epn in enumerate((1, 2)):
    lamp, _ = drs.image(epn, "1042")
    rows = []
    for o in range(1, 39):
        a = prep(lamp3[o]); b = prep(lamp[o])
        for xc in range(256, NPX - 255, 256):
            sl = slice(xc - 256, xc + 256)
            if np.sum(lamp3[o][sl] > 0) < 60 or np.sum(lamp[o][sl] > 0) < 60: continue
            s, pk = seg_shift(a[sl], b[sl])
            rows.append((o, xc, s, pk))
    r = np.array(rows); ok = np.isfinite(r[:, 2]) & (r[:, 3] > 0.9) & (r[:, 0] <= 31) & (r[:, 0] >= 6) & (r[:, 1] > 300) & (r[:, 1] < 3800)
    # robust smooth model fitted to orders 6-31 only (saturated Ar lines spoil the redder orders): Chebyshev deg 3 in x
    # times deg 2 in order index; for orders > 31 the order coordinate is clamped to 31 when the model is evaluated.
    xn = 2*r[:, 1]/(NPX - 1) - 1; on = 2*(np.clip(r[:, 0], 6, 31) - 6)/25 - 1
    V = np.stack([Ch.chebval(xn, np.eye(4)[i])*Ch.chebval(on, np.eye(3)[k]) for i in range(4) for k in range(3)], axis=1)
    good = ok.copy()
    for _ in range(5):
        cf, *_ = np.linalg.lstsq(V[good], r[good, 2], rcond=None); rr = r[:, 2] - V @ cf
        sd = 1.4826*np.median(np.abs(rr[good])); good = ok & (np.abs(rr) < 4*max(sd, 0.005))
    red = (r[:, 0] > 31) & (r[:, 3] > 0.9) & np.isfinite(r[:, 2])
    print(f"   red orders (>31, not fitted): median residual from clamped model {np.median(rr[red]):+.3f} px, MAD-sigma {1.4826*np.median(np.abs(rr[red]-np.median(rr[red]))):.3f} (n={red.sum()})")
    res[f"red_resid_e{epn}"] = np.array([np.median(rr[red]), 1.4826*np.median(np.abs(rr[red]-np.median(rr[red]))), red.sum()])
    print(f"epoch {epn} vs 3: {good.sum()} of {len(r)} segments used; median shift {np.median(r[good,2]):+.3f} px; range of model {np.min(V[good]@cf):+.3f}..{np.max(V[good]@cf):+.3f} px; residual MAD-sigma {sd:.4f} px")
    for o in (3, 8, 13, 18, 23, 28, 33, 37):
        m = good & (r[:, 0] == o); print(f"   order {o}: mean shift {np.mean(r[m, 2]):+.3f} px  sd {np.std(r[m, 2]):.3f}  (n={m.sum()})")
    res[f"seg_e{epn}"] = r; res[f"good_e{epn}"] = good; res[f"cheb2d_e{epn}"] = cf; res[f"sd_e{epn}"] = sd
    sc = ax[0, j].scatter(r[good, 1], r[good, 0], c=r[good, 2], s=25, cmap="RdBu_r"); plt.colorbar(sc, ax=ax[0, j], label="shift [px]")
    ax[0, j].set_title(f"lamp-fibre pixel shift, epoch {epn} relative to epoch 3"); ax[0, j].set_xlabel("pixel"); ax[0, j].set_ylabel("order index")
    ax[1, j].plot(r[good, 0] + (r[good, 1]/NPX - 0.5)*0.8, rr[good], ".", ms=3); ax[1, j].set_xlabel("order index (+ position in order)"); ax[1, j].set_ylabel("residual from smooth model [px]")
fig.tight_layout(); fig.savefig(HERE + "/plots/lamp_drift.png", dpi=90)
np.savez(HERE + "/data/lamp_drift.npz", **res)

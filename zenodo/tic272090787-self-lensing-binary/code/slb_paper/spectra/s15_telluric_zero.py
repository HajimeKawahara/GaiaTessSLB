"""Telluric zero points with the re-calibrated wavelengths in all usable bands, per epoch, from joint star + telluric fits
in native pixel space (tellfit.py). The quantity of interest is the telluric velocity of epochs 1 and 2 relative to epoch 3
in the same band and order (cancels local errors of the reference dispersion relation).
Bands in orders > 31 use the lamp drift extrapolated from order 31 and are reported as checks only.
Output: data/telluric_zero.json.   Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from common import *
import templates as T, tellfit, wavecal
ep = json.load(open(HERE + "/data/epochs.json"))
lgB, fB = T.phx_broadened(5600, 4.5, 0.0, R=48000, vmac=3, vsini=4)
# red extension of the same template
wr = vac_to_air(np.load(HERE + "/cache/phoenix/wave_vac_red.npy")); fr = np.load(HERE + "/cache/phoenix/phxred_5600_4.5_+0.0.npy").astype(float)
lgR = np.arange(np.log(6945.0), np.log(8940.0), T.DV_FINE/C_KMS); yR = np.interp(lgR, np.log(wr), fr)
yR = T.conv(T.conv(T.conv(yR, gauss_kernel_kms(C_KMS/48000/2.354820045, T.DV_FINE)), macro_kernel_kms(3.0, T.DV_FINE)), rot_kernel_kms(4.0, T.DV_FINE))
m = lgB < lgR[0]; lgT = np.concatenate([lgB[m], lgR]); fT = np.concatenate([fB[m]*(yR[0]/fB[m][-1]), yR])
RVB = [66.5, 27.9, 49.15]
VS0 = [RVB[i] - ep[i]["barycorr_astropy_kms"] for i in range(3)]
BANDS = [("O2 gamma", 27, 6274.0, 6322.0, True), ("O2 B", 30, 6864.0, 6956.0, True), ("H2O 7200 (o31)", 31, 7160.0, 7200.0, False),
         ("H2O 7200 (o32)", 32, 7166.0, 7340.0, False), ("O2 A (o33)", 33, 7592.0, 7678.0, False), ("O2 A (o34)", 34, 7660.0, 7705.0, False),
         ("H2O 8200 (o35)", 35, 8130.0, 8226.0, False), ("H2O 8200 (o36)", 36, 8228.0, 8350.0, False)]
out = {}
for name, o, lo, hi, primary in BANDS:
    res = []
    for i in range(3):
        w, f, s = wavecal.order(i + 1, o)
        try:
            r = tellfit.fit(w, f, s, lo, hi, lgT, fT, vs0=VS0[i], ndeg=4, mask=[(6300.304, 0.5), (6363.776, 0.5)])
            res.append(r)
        except Exception as ex:
            print("fail", name, i + 1, ex); res.append(None)
    for i, r in enumerate(res):
        if r is None: continue
        out[f"{name}|e{i+1}"] = {k: float(r[k]) for k in ("v_s", "v_t", "alpha", "R", "e_v_s", "e_v_t", "e_R", "redchi", "depth")}
    if all(r is not None for r in res):
        d1 = res[0]["v_t"] - res[2]["v_t"]; d2 = res[1]["v_t"] - res[2]["v_t"]
        e1 = np.hypot(res[0]["e_v_t"], res[2]["e_v_t"]); e2 = np.hypot(res[1]["e_v_t"], res[2]["e_v_t"])
        out[f"{name}|diff"] = dict(d1=float(d1), e1=float(e1), d2=float(d2), e2=float(e2), primary=primary, order=o)
        print(f"{name:16s} order {o}: v_tell = " + "  ".join(f"{r['v_t']:+.3f}+-{r['e_v_t']:.3f}" for r in res) + f" | e1-e3 = {d1:+.3f}+-{e1:.3f}  e2-e3 = {d2:+.3f}+-{e2:.3f} | v_star-v_tell = " + "  ".join(f"{r['v_s']-r['v_t']:.2f}+-{np.hypot(r['e_v_s'], r['e_v_t']):.2f}" for r in res) + " | R = " + " ".join(f"{r['R']:.0f}" for r in res) + " | alpha " + " ".join(f"{r['alpha']:.2f}" for r in res))
# weighted means of the primary bands (orders with measured lamp drift)
for key, ekey in (("d1", "e1"), ("d2", "e2")):
    v = np.array([out[k][key] for k in out if k.endswith("|diff") and out[k]["primary"]]); e = np.array([out[k][ekey] for k in out if k.endswith("|diff") and out[k]["primary"]])
    wm = np.sum(v/e**2)/np.sum(1/e**2); we = 1/np.sqrt(np.sum(1/e**2)); chi2 = np.sum(((v - wm)/e)**2)
    va = np.array([out[k][key] for k in out if k.endswith("|diff")]); ea = np.array([out[k][ekey] for k in out if k.endswith("|diff")])
    out[f"mean_{key}"] = dict(primary_wmean=float(wm), primary_err=float(we), chi2=float(chi2), all_bands_median=float(np.median(va)), all_bands_sd=float(np.std(va, ddof=1)), n_all=int(len(va)))
    print(f"epoch {key[1]} - epoch 3 telluric zero point: primary bands weighted mean {wm:+.3f} +- {we:.3f} km/s (chi2 {chi2:.2f}); all {len(va)} bands: median {np.median(va):+.3f}, sd {np.std(va, ddof=1):.3f}")
json.dump(out, open(HERE + "/data/telluric_zero.json", "w"), indent=1)

"""Robustness of the relative velocities against the extraction flavour: repeat the segment velocities for orders 16-29
with the two alternative extractions in the DRS archives (stage-5 products 2051 and 3051) and compare the epoch differences
with those from the default products (1051).  Output: data/rv_extraction_check.json.   Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from common import *
import templates as T, rvfit, wavecal
ep = json.load(open(HERE + "/data/epochs.json")); rv = json.load(open(HERE + "/data/rv_final.json"))
lgT, fT = T.phx_broadened(5600, 4.5, 0.0, R=48000, vmac=3, vsini=4)
V0 = [rv["epochs"][i]["rv_topo"] for i in range(3)]
out = {}
for var in ("1", "2", "3"):
    d = {1: [], 2: []}; a3 = []
    for o in range(16, 30):
        ws = [wavecal.order(e, o, variant=var) for e in (1, 2, 3)]
        for k in range(1, 7):
            sl = slice(k*512, (k + 1)*512); r = []
            for i in range(3):
                w, f, s = ws[i]
                x = rvfit.fit_chunk(w[sl], f[sl], w[sl][0], w[sl][-1] + 1e-6, lgT, fT, V0[i], ndeg=3, vwide=20, mask_obs=[(l, 0.5) for l in (5577.338, 6300.304, 6363.776, 5889.951, 5895.924)], mask_rest=[(6707.8, 0.7)], min_pix=250)
                r.append(np.nan if x is None else x["rv"])
            if np.all(np.isfinite(r)): d[1].append(r[0] - r[2]); d[2].append(r[1] - r[2]); a3.append(r[2])
    res = {}
    for e in (1, 2):
        v = np.array(d[e]); med = np.median(v); k = np.abs(v - med) < 5*1.4826*np.median(np.abs(v - med))
        res[f"d{e}"] = dict(mean=float(v[k].mean()), sem=float(v[k].std(ddof=1)/np.sqrt(k.sum())), n=int(k.sum()))
    a3 = np.array(a3); k = np.abs(a3 - np.median(a3)) < 5*1.4826*np.median(np.abs(a3 - np.median(a3))); res["rv3"] = dict(mean=float(a3[k].mean()), sem=float(a3[k].std(ddof=1)/np.sqrt(k.sum())))
    out["variant" + var] = res
    print(f"extraction variant {var}: RV1-RV3 = {res['d1']['mean']:.3f} +- {res['d1']['sem']:.3f}; RV2-RV3 = {res['d2']['mean']:.3f} +- {res['d2']['sem']:.3f}; RV3(topo) = {res['rv3']['mean']:.3f} +- {res['rv3']['sem']:.3f} (n = {res['d1']['n']})")
json.dump(out, open(HERE + "/data/rv_extraction_check.json", "w"), indent=1)

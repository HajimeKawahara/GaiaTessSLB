"""Regression test: the frame-generic module vcal.py must reproduce the stored results of the target analysis
(lamp-drift model, segment velocities, absolute and relative velocities, telluric zero points).
Output: out/regression.json.   Run with python -I."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, csv
import vcal, frames as F
S = F.SPEC; out = {}
L = np.load(S + "/data/lamp_drift.npz")
for e in (1, 2):
    d = vcal.measure_drift(f"target_e{e}")
    out[f"drift_e{e}"] = dict(max_abs_coef_diff=float(np.max(np.abs(d["cf"] - L[f"cheb2d_e{e}"]))), median_px=d["median"], sd_px=d["sd"], n_good=d["n_good"],
                             stored_sd_px=float(L[f"sd_e{e}"]), wavecal_vs_vcal_max_px=float(np.max(np.abs(vcal.drift_px(f"target_e{e}", 20) - vcal.wavecal.drift_px(e, 20)))))
    print(f"drift epoch {e}: max |coef diff| {out[f'drift_e{e}']['max_abs_coef_diff']:.2e}; median {d['median']:.4f} px, sd {d['sd']:.4f}")
ep = json.load(open(S + "/data/epochs.json"))
lgT, fT = vcal.template()
V0 = [65.0 - ep[0]["barycorr_header_kms"], 28.5 - ep[1]["barycorr_header_kms"], 49.2 - ep[2]["barycorr_header_kms"]]
stored = {}
for r in csv.DictReader(open(S + "/data/rv_segments.csv")): stored[(int(r["epoch"]), int(r["order"]), int(r["seg"]))] = float(r["rv_topo"])
rows = {}
for e in (1, 2, 3):
    rows[e] = vcal.segment_rvs(f"target_e{e}", lgT, fT, V0[e - 1])
    mine = {(e, r["order"], r["seg"]): r["rv_topo"] for r in rows[e]}
    keys = [k for k in stored if k[0] == e]
    dd = [mine[k] - stored[k] for k in keys if k in mine]
    out[f"segments_e{e}"] = dict(n_stored=len(keys), n_mine=len(mine), n_common=len(dd), max_abs_diff_kms=float(np.max(np.abs(dd))))
    print(f"segments epoch {e}: stored {len(keys)}, mine {len(mine)}, max |diff| {np.max(np.abs(dd)):.2e} km/s")
json.dump({str(e): rows[e] for e in rows}, open(F.OUT + "/segments_target.json", "w"))
fin = json.load(open(S + "/data/rv_final.json"))
rng = np.random.default_rng(7)
common = set(vcal.select(rows[1])) & set(vcal.select(rows[2])) & set(vcal.select(rows[3]))
r3 = {k: v for k, v in vcal.select(rows[3]).items() if k in common}
a3 = vcal.absolute(list(r3.values()))
out["abs_e3"] = dict(mine=a3["mean"], stored=fin["nominal"]["rv3_topo"], diff=a3["mean"] - fin["nominal"]["rv3_topo"], sem=a3["sem"], stored_sem=fin["nominal"]["rv3_sem"])
print("RV3 topo: mine %.5f stored %.5f" % (a3["mean"], fin["nominal"]["rv3_topo"]))
for e in (1, 2):
    re_ = vcal.relative([v for k, v in vcal.select(rows[e]).items() if k in common], list(r3.values()), rng)
    out[f"rel_e{e}"] = dict(mine=re_["wmean"], stored=fin["nominal"][f"d{e}"]["wmean"], diff=re_["wmean"] - fin["nominal"][f"d{e}"]["wmean"], e_mine=re_["e_wmean"], e_stored=fin["nominal"][f"d{e}"]["e_wmean"])
    print(f"RV{e}-RV3: mine {re_['wmean']:.5f} stored {fin['nominal'][f'd{e}']['wmean']:.5f}")
tz = json.load(open(S + "/data/telluric_zero.json"))
RVB = [66.5, 27.9, 49.15]; dmax = 0
for e in (1, 2, 3):
    tb = vcal.telluric_bands(f"target_e{e}", RVB[e - 1] - ep[e - 1]["barycorr_astropy_kms"])
    json.dump(tb, open(F.OUT + f"/telluric_target_e{e}.json", "w"), indent=1)
    for name in tb:
        k = f"{name}|e{e}"
        if k in tz and "v_t" in tb[name]: dmax = max(dmax, abs(tb[name]["v_t"] - tz[k]["v_t"]))
out["telluric_max_abs_diff_kms"] = float(dmax); print("telluric v_t: max |diff| %.2e km/s" % dmax)
json.dump(out, open(F.OUT + "/regression.json", "w"), indent=1)

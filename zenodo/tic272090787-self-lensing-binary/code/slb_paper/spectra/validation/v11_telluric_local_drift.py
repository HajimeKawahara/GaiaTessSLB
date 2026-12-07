"""Is the telluric zero-point offset of nights 1 and 2 (the correction applied to the target) a property of the whole spectrum,
or a local error of the smooth lamp-drift model in the red orders where the telluric bands lie?
(1) Lamp-drift residuals (measured minus smooth 2-D model) per order for every frame.
(2) O2 B band (order 30) re-fitted with wavelengths that use the LOCAL lamp drift of order 30 (smooth model + linear fit to the
    residuals of that order's lamp segments) instead of the smooth model alone.
Output: out/telluric_local_drift.json.    Run with python -I."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from numpy.polynomial import chebyshev as Ch
import vcal, frames as F
from vcal import C_KMS, NPX, X, tellfit
labels = ["target_e1", "target_e2", "target_e3"] + [l for l in list(F.FRAMES) + list(F.EXTRA) if os.path.exists(os.path.join(F.OUT, f"measure_{l}.json")) and l not in F.WEAK_GROUP]
out = {"frames": {}}
def resid_by_order(lab):
    d = vcal.drift_info(lab)
    if d is None: return None, None
    r = d["seg"]; rr = d["resid"]; ok = np.isfinite(r[:, 2]) & (r[:, 3] > 0.9) & (r[:, 1] > 300) & (r[:, 1] < 3800) & np.isfinite(rr)
    return r[ok], rr[ok]
def local_poly(lab, o):
    r, rr = resid_by_order(lab)
    if r is None: return np.zeros(2), 0
    m = r[:, 0] == o
    if m.sum() < 5: return np.zeros(2), int(m.sum())
    return np.polyfit(r[m, 1] - 2048.0, rr[m], 1), int(m.sum())
def wave_local(lab, o):
    p, n = local_poly(lab, o)
    c3 = vcal._D["coef_e3_f1"][o]
    xx = X - (vcal.drift_px(lab, o, X) + np.polyval(p, X - 2048.0))
    return Ch.chebval(2*xx/(NPX - 1) - 1, c3)/(1 + vcal.BC3_HEADER/C_KMS)
lgT, fT = vcal.template_red()
for lab in labels:
    m = json.load(open(os.path.join(F.OUT, f"measure_{lab}.json")))
    r, rr = resid_by_order(lab); rec = dict(star=m["star"], night=m["night"], mjd_night=int(np.floor(m["info"]["mjd_mid"] - 0.5)))
    if r is not None:
        grp = {"o9_22": (9, 22), "o23_29": (23, 29), "o27": (27, 27), "o30": (30, 30), "o31": (31, 31)}
        rec["resid_px"] = {k: (float(np.mean(rr[(r[:, 0] >= a) & (r[:, 0] <= b)])) if np.any((r[:, 0] >= a) & (r[:, 0] <= b)) else None) for k, (a, b) in grp.items()}
        rec["resid_n"] = {k: int(np.sum((r[:, 0] >= a) & (r[:, 0] <= b))) for k, (a, b) in grp.items()}
        mm = (r[:, 0] >= 9) & (r[:, 0] <= 29); rec["resid_sd_o9_29_px"] = float(np.std(rr[mm])); rec["resid_err_mean_o9_29_kms"] = float(np.std(rr[mm])/np.sqrt(mm.sum())*2.6)
    else:
        rec["resid_px"] = {k: 0.0 for k in ("o9_22", "o23_29", "o27", "o30", "o31")}
    # O2 B band with smooth-model wavelengths (stored) and with local order-30 drift
    v0 = m["templates"]["t5600p00"]["absolute"]["mean"]
    w, f, s = vcal.order(lab, 30); wl = wave_local(lab, 30)
    fit = tellfit.fit(wl, f, s, 6864.0, 6956.0, lgT, fT, vs0=v0, ndeg=4, mask=[(6300.304, 0.5), (6363.776, 0.5)])
    rec["O2B_smooth"] = dict(v_t=m["telluric"]["O2 B"]["v_t"], e=m["telluric"]["O2 B"]["e_v_t"]); rec["O2B_local"] = dict(v_t=float(fit["v_t"]), e=float(fit["e_v_t"]))
    # shift expected from the local residual inside the band (pixels 2027-3585), km/s
    p, n = local_poly(lab, 30); xb = np.arange(2027, 3586, dtype=float); wb = vcal.wave_topo(lab, 30, xb)
    rec["O2B_expected_shift_kms"] = float(np.mean((wave_local(lab, 30)[2027:3586]/wb - 1)*C_KMS))
    out["frames"][lab] = rec
    print(f"{lab:14s} lamp residual px: o9-22 {rec['resid_px']['o9_22']:+.4f} o23-29 {rec['resid_px']['o23_29']:+.4f} o30 {rec['resid_px']['o30']:+.4f} | O2 B: smooth {rec['O2B_smooth']['v_t']:+.3f}+-{rec['O2B_smooth']['e']:.3f}  local {rec['O2B_local']['v_t']:+.3f}  (expected change {rec['O2B_expected_shift_kms']:+.3f})", flush=True)
fr = out["frames"]
def diff(a, b, key): return fr[a][key]["v_t"] - fr[b][key]["v_t"], float(np.hypot(fr[a][key]["e"], fr[b][key]["e"]))
res = {}
for star in ("target", "wd569", "wd661"):
    for n in (1, 2):
        a = f"{star}_{'e' if star == 'target' else 'n'}{n}"; b = f"{star}_{'e' if star == 'target' else 'n'}3"
        ds, es = diff(a, b, "O2B_smooth"); dl, el = diff(a, b, "O2B_local"); res[f"{star}_night{n}_minus_night3"] = dict(smooth=ds, local=dl, err=es)
        print(f"O2 B {star:7s} night {n} - night 3: smooth model {ds:+.3f}  local drift {dl:+.3f}  (+-{es:.3f})")
for n in (1, 2):
    vs = np.array([res[f"{s}_night{n}_minus_night3"]["smooth"] for s in ("target", "wd569", "wd661")]); vl = np.array([res[f"{s}_night{n}_minus_night3"]["local"] for s in ("target", "wd569", "wd661")])
    e = np.array([res[f"{s}_night{n}_minus_night3"]["err"] for s in ("target", "wd569", "wd661")]); w = 1/e**2
    res[f"faint_night{n}"] = dict(smooth=float(np.sum(w*vs)/w.sum()), local=float(np.sum(w*vl)/w.sum()), err=float(1/np.sqrt(w.sum())))
    print(f"   three faint stars, night {n} - night 3: smooth {res[f'faint_night{n}']['smooth']:+.3f}, local {res[f'faint_night{n}']['local']:+.3f} +- {res[f'faint_night{n}']['err']:.3f}")
bright = [l for l in labels if fr[l]["star"] in ("tauCet", "hd72673")]
byn = {}
for l in bright: byn.setdefault(fr[l]["mjd_night"], []).append(l)
ref_s = np.mean([fr[l]["O2B_smooth"]["v_t"] for l in byn[60398]]); ref_l = np.mean([fr[l]["O2B_local"]["v_t"] for l in byn[60398]])
res["bright_rel_night3"] = {str(n): dict(smooth=float(np.mean([fr[l]["O2B_smooth"]["v_t"] for l in ls]) - ref_s), local=float(np.mean([fr[l]["O2B_local"]["v_t"] for l in ls]) - ref_l), star=fr[ls[0]]["star"]) for n, ls in sorted(byn.items())}
for n, v in res["bright_rel_night3"].items(): print(f"O2 B bright standard night {n} ({v['star']}) - night 3: smooth {v['smooth']:+.3f}  local {v['local']:+.3f}")
vv = np.array([v["smooth"] for k, v in res["bright_rel_night3"].items() if k != "60398"]); vl = np.array([v["local"] for k, v in res["bright_rel_night3"].items() if k != "60398"])
res["bright_rms_rel_night3"] = dict(smooth=float(np.sqrt(np.mean(vv**2))), local=float(np.sqrt(np.mean(vl**2)))); print("   rms over the other nights: smooth %.3f, local %.3f" % (res["bright_rms_rel_night3"]["smooth"], res["bright_rms_rel_night3"]["local"]))
# summary of lamp residuals in the orders used for stellar velocities on drifted nights
rs = np.array([fr[l]["resid_px"]["o9_22"] for l in labels if l != "target_e3"]); rb = np.array([fr[l]["resid_px"]["o23_29"] for l in labels if l != "target_e3"]); r30 = np.array([fr[l]["resid_px"]["o30"] for l in labels if l != "target_e3"])
res["lamp_residual_summary_px"] = dict(o9_22_mean=float(rs.mean()), o9_22_maxabs=float(np.abs(rs).max()), o23_29_mean=float(rb.mean()), o23_29_maxabs=float(np.abs(rb).max()), o30_mean=float(r30.mean()), o30_min=float(r30.min()), o30_max=float(r30.max()), kms_per_px=2.6)
print("lamp residuals (px): orders 9-22 mean %+.4f (max |.| %.4f); 23-29 mean %+.4f (max %.4f); order 30 mean %+.4f (range %+.4f..%+.4f)" % (rs.mean(), np.abs(rs).max(), rb.mean(), np.abs(rb).max(), r30.mean(), r30.min(), r30.max()))
out["results"] = res
json.dump(out, open(F.OUT + "/telluric_local_drift.json", "w"), indent=1)

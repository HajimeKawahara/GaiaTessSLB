"""Velocity standards reduced with the target's procedure: zero points per night, same-night tie between the two standards,
telluric zero points, and the night-to-night scatter of the re-calibrated scale with and without a telluric correction.
Literature: Soubiran et al. (2018; Gaia RV standards) tau Cet -16.597, HD 72673 +14.718 km/s; Nidever et al. (2002): -16.619, +14.785.
Z = RV(measured, barycentric) - RV(literature).  Z is not expected to be zero (PHOENIX template scale: no gravitational
redshift / convective shift conventions of the catalogues); only its constancy from night to night matters.
Output: out/standards.json, out/standards.png.    Run with python -I."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import vcal, frames as F
LIT = {"soubiran2018": {"tauCet": -16.597, "hd72673": 14.718}, "nidever2002": {"tauCet": -16.619, "hd72673": 14.785}}
rng = np.random.default_rng(101)
M = {}
for lab in list(F.FRAMES) + list(F.EXTRA):
    fn = os.path.join(F.OUT, f"measure_{lab}.json")
    if os.path.exists(fn) and vcal.ALL[lab][2] in ("tauCet", "hd72673"): M[lab] = json.load(open(fn))
REF = {"tauCet": "tauCet_a", "hd72673": "hd72673_a"}
def mjd_night(m): return int(np.floor(m["info"]["mjd_mid"] - 0.5))
# ---------------- per frame
frames = {}
for lab, m in M.items():
    star = m["star"]; rec = dict(star=star, mjd_night=mjd_night(m), date_obs=m["info"]["date_obs"], exptime=m["info"]["exptime"], airmass=m["info"]["airmass"],
                                 bc=m["info"]["bc"], weak_lamp=lab in F.WEAK_GROUP, drift_from=F.DRIFT_FROM.get(lab),
                                 drift_median_px=(m["drift"] or {}).get("median_px", (m["drift"] or {}).get("adopted_centre_px")), drift_sd_px=(m["drift"] or {}).get("sd_px"))
    for t in ("t5600p00", "t5300m05"):
        a = m["templates"][t]["absolute"]
        rec[t] = dict(rv_bary=m["templates"][t]["rv_bary"], sem=a["sem"], n=a["n"], Z=m["templates"][t]["rv_bary"] - LIT["soubiran2018"][star],
                      blue_Z=vcal.to_bary(a["blue_mean"], m["info"]["bc"]) - LIT["soubiran2018"][star], red_Z=vcal.to_bary(a["red_mean"], m["info"]["bc"]) - LIT["soubiran2018"][star])
        # same procedure as for the target: velocity relative to a reference frame of the same star on identical pixel segments
        if lab != REF[star]:
            r = vcal.relative(m["templates"][t]["rows"], M[REF[star]]["templates"][t]["rows"], rng)
            # barycentric: both to the barycentre; difference of barycentric velocities
            dbary = (vcal.to_bary(M[REF[star]]["templates"][t]["absolute"]["mean"] + r["wmean"], m["info"]["bc"])
                     - vcal.to_bary(M[REF[star]]["templates"][t]["absolute"]["mean"], M[REF[star]]["info"]["bc"]))
            rec[t]["rel_to_ref"] = dict(ref=REF[star], d_bary=float(dbary), e=float(max(r["e_wmean"], r["boot"])), n=r["n"], sd=r["sd"], blue_minus_red=r["blue_mean"] - r["red_mean"], slope_per_1000A=r["slope_per_1000A"])
    rec["telluric"] = {k: dict(v_t=v["v_t"], e=v["e_v_t"], R=v["R"], depth=v["depth"]) for k, v in m["telluric"].items() if "v_t" in v}
    frames[lab] = rec
# ---------------- telluric zero point of each frame relative to the bright night-3 reference (hd72673_a), target's selection rules
TREF = frames["hd72673_a"]["telluric"]
def tell_offset(rec, bands=None):
    v, e, names = [], [], []
    for b, t in rec["telluric"].items():
        if b not in TREF or (bands is not None and b not in bands): continue
        d = t["v_t"] - TREF[b]["v_t"]; ee = np.hypot(t["e"], TREF[b]["e"])
        if ee < 0.5 and abs(d) < 1.5 and TREF[b]["R"] > 30000: v.append(d); e.append(ee); names.append(b)
    v, e = np.array(v), np.array(e)
    if len(v) == 0: return None
    wm = np.sum(v/e**2)/np.sum(1/e**2); chi2 = np.sum(((v - wm)/e)**2); dof = max(len(v) - 1, 1)
    return dict(wmean=float(wm), err=float(np.sqrt(1/np.sum(1/e**2))*np.sqrt(max(chi2/dof, 1.0))), sd=float(v.std(ddof=1)) if len(v) > 1 else None, n=int(len(v)),
                values=dict(zip(names, [float(x) for x in v])), errors=dict(zip(names, [float(x) for x in e])))
for lab, rec in frames.items():
    rec["tell_all"] = tell_offset(rec); rec["tell_O2"] = tell_offset(rec, bands=("O2 B", "O2 A (o33)")); rec["tell_O2B"] = tell_offset(rec, bands=("O2 B",))
# ---------------- per night (frames of one star in one night averaged)
nights = {}
for lab, rec in frames.items():
    nights.setdefault((rec["star"], rec["mjd_night"]), []).append(lab)
tab = []
for (star, n), labs in sorted(nights.items(), key=lambda x: x[0][1]):
    row = dict(star=star, mjd_night=n, frames=labs, weak_lamp=frames[labs[0]]["weak_lamp"], date=frames[labs[0]]["date_obs"][:10], drift_median_px=frames[labs[0]]["drift_median_px"])
    for t in ("t5600p00", "t5300m05"):
        z = np.array([frames[l][t]["Z"] for l in labs]); row[t] = dict(Z=float(z.mean()), frame_sd=float(z.std(ddof=1)) if len(z) > 1 else None, n_frames=len(z),
                                                                     Z_blue=float(np.mean([frames[l][t]["blue_Z"] for l in labs])), Z_red=float(np.mean([frames[l][t]["red_Z"] for l in labs])))
        rr = [frames[l][t]["rel_to_ref"]["d_bary"] for l in labs if "rel_to_ref" in frames[l][t]]
        row[t]["rel_to_ref_dbary"] = float(np.mean(rr)) if rr else (0.0 if REF[star] in labs else None)
    for key in ("tell_all", "tell_O2", "tell_O2B"):
        row[key] = float(np.mean([frames[l][key]["wmean"] for l in labs])); row[key + "_err"] = float(np.mean([frames[l][key]["err"] for l in labs])/np.sqrt(len(labs)))
    tab.append(row)
    print(f"{row['date']} night {n} {star:8s} {'WEAK-LAMP' if row['weak_lamp'] else '         '} frames {len(labs)} drift {row['drift_median_px']:.3f} px | Z(5600) {row['t5600p00']['Z']:+.3f} (blue {row['t5600p00']['Z_blue']:+.3f} red {row['t5600p00']['Z_red']:+.3f}) Z(5300,-0.5) {row['t5300m05']['Z']:+.3f}"
          f" | rel. to ref frame {row['t5600p00']['rel_to_ref_dbary']:+.3f} | telluric vs HD72673 n3: all bands {row['tell_all']:+.3f}+-{row['tell_all_err']:.3f}, O2 B+A {row['tell_O2']:+.3f}+-{row['tell_O2_err']:.3f}, O2 B {row['tell_O2B']:+.3f}")
out = dict(literature=LIT, frames=frames, nights=tab, results={})
# ---------------- (1) repeatability within a night
for (star, n), labs in nights.items():
    if len(labs) > 2:
        z = np.array([frames[l]["t5600p00"]["rv_bary"] for l in labs]); t = np.array([M[l]["info"]["mjd_mid"] for l in labs])
        out["results"]["within_night_1_tauCet"] = dict(frames=labs, rv_bary=z.tolist(), mean=float(z.mean()), sd=float(z.std(ddof=1)), span_minutes=float((t.max() - t.min())*1440),
                                                       note="frames b and d (no ThAr+Ne light in the calibration fibre) use the drift of the frame taken 2 min earlier")
        print("tau Cet within night 1: RVs", np.round(z, 3), "sd %.4f km/s over %.0f min" % (z.std(ddof=1), (t.max() - t.min())*1440))
for t in ("t5600p00", "t5300m05"):
    R = {}
    # ---------------- (2) same-night tie between the standards (weak-lamp nights; common drift per night)
    pairs = []
    for n in sorted(set(r["mjd_night"] for r in tab)):
        a = [r for r in tab if r["mjd_night"] == n and r["star"] == "tauCet"]; b = [r for r in tab if r["mjd_night"] == n and r["star"] == "hd72673"]
        if a and b: pairs.append(dict(mjd_night=n, dZ_tau_minus_hd=a[0][t]["Z"] - b[0][t]["Z"], weak_lamp=a[0]["weak_lamp"]))
    dz = np.array([p["dZ_tau_minus_hd"] for p in pairs])
    R["same_night_pairs"] = pairs; R["dZ_tie"] = float(dz.mean()); R["dZ_tie_halfrange"] = float(0.5*(dz.max() - dz.min())); R["dZ_tie_err_adopted"] = float(max(0.5*(dz.max() - dz.min()), 0.02))
    # uncertainty of the tie: the two frames of a weak-lamp night share one drift; their individual strong-line drift estimates differ by
    # d +- e pixels (2.6 km/s per pixel), which bounds the error made by assuming a common drift
    te = []
    for g in sorted(set(F.WEAK_GROUP.values())):
        z = np.load(os.path.join(F.OUT, f"drift_{g}.npz")); c = z["const_px"]; ec = z["e_const_px"]
        te.append(dict(group=g, members=[str(x) for x in z["members"]], drift_diff_px=float(c[0] - c[1]), drift_diff_err_px=float(np.hypot(ec[0], ec[1])), tie_err_kms=float(2.6*np.hypot(ec[0], ec[1]))))
    R["tie_drift_check"] = te; R["dZ_tie_err_from_drift"] = float(1/np.sqrt(sum(1/x["tie_err_kms"]**2 for x in te)))
    R["dZ_nidever_minus_soubiran_pre"] = (LIT["soubiran2018"]["tauCet"] - LIT["nidever2002"]["tauCet"]) - (LIT["soubiran2018"]["hd72673"] - LIT["nidever2002"]["hd72673"])
    R["dZ_nidever_minus_soubiran"] = (LIT["soubiran2018"]["tauCet"] - LIT["nidever2002"]["tauCet"]) - (LIT["soubiran2018"]["hd72673"] - LIT["nidever2002"]["hd72673"])
    # ---------------- (3) night-to-night scatter on normal-lamp nights
    norm = [r for r in tab if not r["weak_lamp"]]
    for corr in ("none", "tell_all", "tell_O2", "tell_O2B"):
        Zc = {r["mjd_night"]: (r[t]["Z"] - (r[corr] if corr != "none" else 0.0), r["star"]) for r in norm}
        res = {}
        # (a) each star about its own mean (no assumption on the tie)
        dev = []
        for star in ("tauCet", "hd72673"):
            z = np.array([v[0] for v in Zc.values() if v[1] == star]); dev += list(z - z.mean())
            res[star] = dict(Z=[float(x) for x in z], nights=[k for k, v in Zc.items() if v[1] == star], mean=float(z.mean()), sd=float(z.std(ddof=1)), range=float(z.max() - z.min()))
        dev = np.array(dev); res["pooled_rms_about_star_means"] = float(np.sqrt(np.sum(dev**2)/(len(dev) - 2))); res["n_nights"] = int(len(dev)); res["max_abs_dev"] = float(np.max(np.abs(dev)))
        # (b) common scale with the same-night tie: Z' = Z(tau) - dZ_tie
        zc = np.array([v[0] - (R["dZ_tie"] if v[1] == "tauCet" else 0.0) for v in Zc.values()]); ks = list(Zc.keys())
        res["tied"] = dict(nights=ks, Zp=[float(x) for x in zc], mean=float(zc.mean()), sd=float(zc.std(ddof=1)), max_abs_dev=float(np.max(np.abs(zc - zc.mean()))))
        # (c) deviations relative to the night-3 standard frames (the reference night): epsilon_N
        z3 = [v[0] for k, v in Zc.items() if k == 60398][0]
        eps = {k: float(v[0] - (R["dZ_tie"] if v[1] == "tauCet" else 0.0) - z3) for k, v in Zc.items() if k != 60398}
        res["eps_rel_night3"] = eps; res["eps_rms"] = float(np.sqrt(np.mean(np.array(list(eps.values()))**2)))
        res["night1_minus_night3"] = eps[60289]; res["night1_minus_night3_err_tie"] = R["dZ_tie_err_from_drift"]
        # no tie needed: each target night relative to the other nights of the same standard
        zt = {k: v[0] for k, v in Zc.items() if v[1] == "tauCet"}; zh = {k: v[0] for k, v in Zc.items() if v[1] == "hd72673"}
        res["night1_minus_other_tauCet_nights"] = float(zt[60289] - np.mean([v for k, v in zt.items() if k != 60289]))
        res["night3_minus_other_hd72673_nights"] = float(zh[60398] - np.mean([v for k, v in zh.items() if k != 60398]))
        # alternative ties for night 1 - night 3 (uncorrected Z): literature (Soubiran: dZ = 0; Nidever), equal mean of the other nights
        if corr == "none":
            res["night1_minus_night3_alternatives"] = dict(same_night_pairs=eps[60289], soubiran_literature=float(zt[60289] - zh[60398]),
                                                           nidever_literature=float(zt[60289] - zh[60398] + R["dZ_nidever_minus_soubiran_pre"]),
                                                           equal_mean_other_nights=float(res["night1_minus_other_tauCet_nights"] - res["night3_minus_other_hd72673_nights"]))
        R["scatter_" + corr] = res
        print(f"[{t}] correction {corr:9s}: tau Cet sd {res['tauCet']['sd']:.3f} (n {len(res['tauCet']['Z'])}), HD 72673 sd {res['hd72673']['sd']:.3f} (n {len(res['hd72673']['Z'])}); pooled rms about star means {res['pooled_rms_about_star_means']:.3f} (max {res['max_abs_dev']:.3f}); tied scale sd {res['tied']['sd']:.3f}; rms rel. night 3 {res['eps_rms']:.3f}; night 1 - night 3 = {eps[60289]:+.3f}")
    # correlation between telluric offset and stellar zero point (tied scale)
    zp = np.array([r[t]["Z"] - (R["dZ_tie"] if r["star"] == "tauCet" else 0.0) for r in norm])
    for key in ("tell_all", "tell_O2", "tell_O2B"):
        x = np.array([r[key] for r in norm]); c = np.corrcoef(x, zp)[0, 1]; sl = np.polyfit(x, zp, 1)[0]
        R["corr_Z_vs_" + key] = dict(r=float(c), slope=float(sl), n=int(len(x)))
    a = R["scatter_none"]; print(f"[{t}] night 1 - night 3 (no telluric corr.): pairs tie {a['night1_minus_night3']:+.3f} +- {R['dZ_tie_err_from_drift']:.3f}; alternatives {({k: round(v, 3) for k, v in a['night1_minus_night3_alternatives'].items()})}; night 1 vs other tau Cet nights {a['night1_minus_other_tauCet_nights']:+.3f}; night 3 vs other HD 72673 nights {a['night3_minus_other_hd72673_nights']:+.3f}")
    print(f"[{t}] tie dZ(tau - HD) from same-night pairs: {R['dZ_tie']:+.3f} (pairs {np.round(dz, 3)}); Nidever-Soubiran difference of the literature tie: {R['dZ_nidever_minus_soubiran']:+.3f}; correlation Z' vs telluric: all {R['corr_Z_vs_tell_all']['r']:.2f} (slope {R['corr_Z_vs_tell_all']['slope']:.2f}), O2 {R['corr_Z_vs_tell_O2']['r']:.2f} (slope {R['corr_Z_vs_tell_O2']['slope']:.2f}), O2 B {R['corr_Z_vs_tell_O2B']['r']:.2f} (slope {R['corr_Z_vs_tell_O2B']['slope']:.2f})")
    out["results"][t] = R
json.dump(out, open(F.OUT + "/standards.json", "w"), indent=1)
# ---------------- figure
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
R = out["results"]["t5600p00"]
for r in tab:
    z = r["t5600p00"]["Z"] - (R["dZ_tie"] if r["star"] == "tauCet" else 0.0)
    ax[0].plot(r["mjd_night"], z, ("o" if r["star"] == "tauCet" else "s"), color=("0.6" if r["weak_lamp"] else ("C0" if r["star"] == "tauCet" else "C1")), ms=7)
    if not r["weak_lamp"]: ax[1].errorbar(r["mjd_night"], r["tell_O2"], r["tell_O2_err"], fmt=("o" if r["star"] == "tauCet" else "s"), color=("C0" if r["star"] == "tauCet" else "C1"))
for n in (60289, 60336, 60398):
    for a in ax: a.axvline(n, color="k", ls=":", lw=0.8)
ax[0].set_ylabel("Z = RV - catalogue [km/s]\n(tau Cet shifted by the same-night tie)"); ax[1].set_ylabel("telluric O2 (B, A) zero point\nrel. to HD 72673 night 3 [km/s]"); ax[1].set_xlabel("MJD of night (dotted: target nights 1, 2, 3)")
ax[0].set_title("velocity standards with the target's procedure: circles tau Cet, squares HD 72673, grey = weak-lamp nights (strong-line drift)")
fig.tight_layout(); fig.savefig(F.OUT + "/standards.png", dpi=100)

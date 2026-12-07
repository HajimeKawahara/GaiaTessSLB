"""Programme stars observed on all three nights (Gaia DR3 5693000492552356480 = 'wd569', 661148268907314432 = 'wd661'; both are
astrometric + spectroscopic binaries, so their velocities change):
 (a) night-to-night velocities with exactly the target's procedure (reference night 3, identical pixel segments);
 (b) telluric zero points of nights 1 and 2 relative to night 3 for each faint star (target, wd569, wd661): is the offset that
     was applied to the target common to the stars of a night?
 (c) night-sky [O I] 5577 / 6300 emission in the object fibre of the long exposures (zero point at 5577 A);
 (d) Gaia DR3 AstroSpectroSB1 orbits: predicted velocity differences between the nights (Monte Carlo over the Gaia covariance)
     versus the measured ones.   Output: out/binaries.json.   Run with python -I."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from astropy.table import Table
import vcal, vextra, frames as F
rng = np.random.default_rng(202)
S = F.SPEC
out = {}
def load(lab): return json.load(open(os.path.join(F.OUT, f"measure_{lab}.json")))
STARS = {"target": ["target_e1", "target_e2", "target_e3"], "wd569": ["wd569_n1", "wd569_n2", "wd569_n3"], "wd661": ["wd661_n1", "wd661_n2", "wd661_n3"]}
# ---------------- (a) velocities, (b) telluric offsets relative to the star's own night-3 frame
def tell_rel(ta, tb):
    v, e, names = [], [], []
    for b in ta:
        if "v_t" not in ta[b] or b not in tb or "v_t" not in tb[b]: continue
        d = ta[b]["v_t"] - tb[b]["v_t"]; ee = np.hypot(ta[b]["e_v_t"], tb[b]["e_v_t"])
        if ee < 0.5 and abs(d) < 1.5 and tb[b]["R"] > 30000: v.append(d); e.append(ee); names.append(b)
    v, e = np.array(v), np.array(e); wm = np.sum(v/e**2)/np.sum(1/e**2); chi2 = np.sum(((v - wm)/e)**2); dof = len(v) - 1
    o2 = [i for i, n in enumerate(names) if n in ("O2 B", "O2 A (o33)")]
    return dict(wmean=float(wm), err=float(np.sqrt(1/np.sum(1/e**2))*np.sqrt(max(chi2/dof, 1.0))), chi2=float(chi2), dof=int(dof), sd=float(v.std(ddof=1)),
                values=dict(zip(names, [float(x) for x in v])), errors=dict(zip(names, [float(x) for x in e])),
                O2_wmean=float(np.sum(v[o2]/e[o2]**2)/np.sum(1/e[o2]**2)), O2_err=float(np.sqrt(1/np.sum(1/e[o2]**2))))
for star, labs in STARS.items():
    M = [load(l) for l in labs]; res = dict(frames=labs, epochs=[])
    for tname in M[0]["templates"]:
        if not all(tname in m["templates"] for m in M): continue
        rows = [m["templates"][tname]["rows"] for m in M]
        common = set(vcal.select(rows[0])) & set(vcal.select(rows[1])) & set(vcal.select(rows[2]))
        r3 = [v for k, v in vcal.select(rows[2]).items() if k in common]; a3 = vcal.absolute(r3)
        ep = []
        for i in range(3):
            info = M[i]["info"]
            if i < 2:
                rel = vcal.relative([v for k, v in vcal.select(rows[i]).items() if k in common], r3, rng)
                vt = a3["mean"] + rel["wmean"]; e_rel = max(rel["e_wmean"], rel["boot"])
            else: rel = None; vt = a3["mean"]; e_rel = 0.0
            ep.append(dict(frame=labs[i], bjd=info["bjd"], rv_bary=float(vcal.to_bary(vt, info["bc"])), rv_topo=float(vt), e_rel=float(e_rel), n_seg=(rel["n"] if rel else a3["n"]),
                           blue_minus_red=(rel["blue_mean"] - rel["red_mean"] if rel else None), slope_per_1000A=(rel["slope_per_1000A"] if rel else None),
                           abs_clipped_mean_bary=M[i]["templates"][tname]["rv_bary"]))
        res[tname] = dict(epochs=ep, rv3_sem=a3["sem"], rv3_sd=a3["sd"], n_common=len(common))
        print(f"{star:7s} {tname}: RV_bary = " + "  ".join(f"{e['rv_bary']:.3f}+-{e['e_rel']:.3f}" for e in ep) + f"   (reference night sem {a3['sem']:.3f}; {len(common)} common segments); blue-red of differences: " + ", ".join(f"{e['blue_minus_red']:+.3f}" for e in ep[:2]))
    res["telluric_rel_night3"] = {f"night{i+1}": tell_rel(M[i]["telluric"], M[2]["telluric"]) for i in range(2)}
    for k, v in res["telluric_rel_night3"].items():
        print(f"   telluric zero point {k} - night3: all bands {v['wmean']:+.3f}+-{v['err']:.3f} (chi2 {v['chi2']:.1f}/{v['dof']}, sd {v['sd']:.3f}); O2 B+A {v['O2_wmean']:+.3f}+-{v['O2_err']:.3f}; per band " + " ".join(f"{b.split(' (')[0].replace(' ', '')}{'/' + b.split('(')[1][:-1] if '(' in b else ''}:{x:+.2f}" for b, x in v["values"].items()))
    out[star] = res
# combined night offsets from the three faint stars
comb = {}
for k in ("night1", "night2"):
    for key, ekey in (("wmean", "err"), ("O2_wmean", "O2_err")):
        v = np.array([out[s]["telluric_rel_night3"][k][key] for s in STARS]); e = np.array([out[s]["telluric_rel_night3"][k][ekey] for s in STARS])
        wm = np.sum(v/e**2)/np.sum(1/e**2); chi2 = np.sum(((v - wm)/e)**2)
        comb[f"{k}_{key}"] = dict(stars=list(STARS), values=v.tolist(), errors=e.tolist(), wmean=float(wm), err=float(np.sqrt(1/np.sum(1/e**2))*np.sqrt(max(chi2/2, 1.0))), chi2_2dof=float(chi2))
        print(f"faint stars {k} {key}: {np.round(v, 3)} +- {np.round(e, 3)} -> weighted mean {wm:+.3f} +- {comb[f'{k}_{key}']['err']:.3f} (chi2 {chi2:.2f}/2)")
out["telluric_night_offsets_faint_stars"] = comb
# ---------------- (c) sky emission lines
lgT, fT = vcal.template(); sky = {}
for star, labs in STARS.items():
    for lab in labs:
        m = load(lab); v0 = m["templates"]["t5600p00"]["absolute"]["mean"]
        for lam0 in (5577.338, 6300.304):
            for r in vextra.skyline(lab, lam0, lgT, fT, v0):
                sky[f"{lab}|{lam0:.0f}|o{r['order']}"] = r
                if r["snr"] > 6 and 100 < r["pixel"] < 3996: print(f"   sky [O I] {lam0:.0f} {lab:10s} order {r['order']} pixel {r['pixel']:.0f}: v = {r['v']:+.3f} +- {r['e_v']:.3f} km/s  S/N {r['snr']:.1f} sigma {r['sigma_kms']:.2f}  template depth at line {r['template_depth_at_line']:.2f}")
out["skylines"] = sky
# per-night summary of [O I] 5577 in order 22 (the order in which the line is well inside the blaze), unblended cases only
ss = {}
for n in (1, 2, 3):
    rows = [(k, v) for k, v in sky.items() if "|5577|o22" in k and k.split("|")[0][-1] == str(n) and v["snr"] > 6 and v["template_depth_at_line"] < 0.25 and v["sigma_kms"] < 5.9]
    if rows:
        v = np.array([r[1]["v"] for r in rows]); e = np.array([r[1]["e_v"] for r in rows]); wm = np.sum(v/e**2)/np.sum(1/e**2)
        ss[f"night{n}"] = dict(frames=[r[0] for r in rows], v=v.tolist(), e=e.tolist(), wmean=float(wm), err=float(np.sqrt(1/np.sum(1/e**2))), chi2=float(np.sum(((v - wm)/e)**2)))
out["skyline_5577_o22_unblended"] = ss
for k, v in ss.items(): print(f"[O I] 5577 (order 22, unblended) {k}: {np.round(v['v'], 3)} +- {np.round(v['e'], 3)} -> {v['wmean']:+.3f} +- {v['err']:.3f} (chi2 {v['chi2']:.1f})")
if "night3" in ss:
    for k in ("night1", "night2"):
        if k in ss: out[f"skyline_5577_{k}_minus_night3"] = dict(diff=ss[k]["wmean"] - ss["night3"]["wmean"], err=float(np.hypot(ss[k]["err"], ss["night3"]["err"]))); print(f"   {k} - night3: {ss[k]['wmean'] - ss['night3']['wmean']:+.3f} +- {np.hypot(ss[k]['err'], ss['night3']['err']):.3f} km/s")
# ---------------- (d) Gaia orbits
T = Table.read(os.path.join(F.DATA, "cat", "gaia_nss_two_body_orbit.ecsv"), format="ascii.ecsv")
names = ["ra", "dec", "parallax", "pmra", "pmdec", "a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes", "c_thiele_innes", "h_thiele_innes", "center_of_mass_velocity", "eccentricity", "period", "t_periastron"]
AUD = 1731.45683            # km/s per AU/day
def kepler_E(Mm, e):
    E = Mm + e*np.sin(Mm)
    for _ in range(50): E = E - (E - e*np.sin(E) - Mm)/(1 - e*np.cos(E))
    return E
def rv_gaia(S, t_bjd):
    C, H, gam, e, P, T0 = S[:, 9].copy(), S[:, 10].copy(), S[:, 11], S[:, 12].copy(), S[:, 13], S[:, 14].copy()
    neg = e < 0; e[neg] *= -1; T0[neg] += 0.5*P[neg]; C[neg] *= -1; H[neg] *= -1
    e = np.clip(e, 0, 0.95)
    outv = []
    for t in t_bjd:
        Mm = 2*np.pi*((t - 2457389.0) - T0)/P; E = kepler_E(Mm, e)
        outv.append(gam + AUD*(2*np.pi/P)*(-C*np.sin(E) + H*np.sqrt(1 - e**2)*np.cos(E))/(1 - e*np.cos(E)))
    return np.array(outv).T
gid = {"target": 5213080743808714112, "wd569": 5693000492552356480, "wd661": 661148268907314432}
for star in ("target", "wd569", "wd661"):
    row = T[np.array([int(x) == gid[star] for x in T["source_id"]])][0]
    assert int(row["bit_index"]) == 65535 and str(row["nss_solution_type"]) == "AstroSpectroSB1"
    mu = np.array([float(row[n]) for n in names]); sig = np.array([float(row[n + "_error"]) for n in names])
    cv = np.ma.filled(np.ma.array(row["corr_vec"], dtype=float), np.nan).ravel(); cv = cv[np.isfinite(cv)]; n = len(names); assert len(cv) == n*(n - 1)//2, len(cv)
    R = np.eye(n); k = 0
    for j in range(1, n):
        for i in range(j): R[i, j] = R[j, i] = cv[k]; k += 1
    COV = R*np.outer(sig, sig); w, V = np.linalg.eigh(COV); COV = (V*np.clip(w, 0, None)) @ V.T
    Sd = rng.multivariate_normal(mu, COV, size=20000, method="eigh")
    tname = "t5600p00"; ep = out[star][tname]["epochs"] if star != "target" else None
    if star == "target":
        rvf = json.load(open(S + "/data/rv_final.json")); t = np.array([e["bjd_tdb_mid"] for e in rvf["epochs"]]); y = np.array([e["rv_bary"] for e in rvf["epochs"]]); erel = np.array([e["err_rel_to_epoch3"] for e in rvf["epochs"]])
    else:
        t = np.array([e["bjd"] for e in ep]); y = np.array([e["rv_bary"] for e in ep]); erel = np.array([e["e_rel"] for e in ep])
    pr = rv_gaia(Sd, t); nom = rv_gaia(mu[None, :], t)[0]
    d_pred = np.stack([pr[:, 0] - pr[:, 2], pr[:, 1] - pr[:, 2]], axis=1); d_obs = np.array([y[0] - y[2], y[1] - y[2]])
    med = np.median(d_pred, axis=0); Cp = np.cov(d_pred.T); Co = np.diag(erel[:2]**2 + 2*0.05**2)
    r = d_obs - d_pred.mean(axis=0); chi2 = float(r @ np.linalg.inv(Cp + Co) @ r)
    K1 = 10879.0*np.hypot(mu[9], mu[10])/mu[13]/np.sqrt(1 - mu[12]**2)
    ncyc = (t.mean() - 2457389.0)/mu[13]
    out[star]["gaia"] = dict(P=mu[13], eP=sig[13], e=mu[12], K1_nominal=float(K1), cycles_since_2016=float(ncyc), phase_error_cycles=float(ncyc*sig[13]/mu[13]),
                             pred_abs_nominal=nom.tolist(), pred_abs_sd=pr.std(axis=0).tolist(), obs=y.tolist(),
                             d_obs=d_obs.tolist(), d_pred_mean=d_pred.mean(axis=0).tolist(), d_pred_median=med.tolist(), d_pred_sd=np.sqrt(np.diag(Cp)).tolist(), d_pred_corr=float(Cp[0, 1]/np.sqrt(Cp[0, 0]*Cp[1, 1])),
                             resid=r.tolist(), chi2_2dof=chi2, gamma_gaia=mu[11], gamma_err=sig[11])
    print(f"Gaia orbit {star:7s}: P {mu[13]:.2f}+-{sig[13]:.2f} d, e {mu[12]:.3f}, K1 {K1:.1f} km/s, {ncyc:.1f} cycles since 2016.0 (phase error {ncyc*sig[13]/mu[13]:.3f} cycles) | observed differences (n1-n3, n2-n3) {np.round(d_obs, 2)}; predicted {np.round(d_pred.mean(axis=0), 2)} +- {np.round(np.sqrt(np.diag(Cp)), 2)}; residual {np.round(r, 2)}; chi2 {chi2:.2f}/2")
json.dump(out, open(F.OUT + "/binaries.json", "w"), indent=1)

"""Final radial velocities.
(1) relative velocities epoch 1 - 3 and 2 - 3 from identical 512-pixel order segments (re-calibrated wavelengths);
    scatter between segments -> error (weighted mean with errors rescaled by sqrt(chi2/dof), cross-checked by bootstrap);
(2) absolute velocity of epoch 3 from the clipped mean over segments; zero point checked with telluric and sky lines;
(3) small telluric-referenced correction of epochs 1, 2 relative to epoch 3 (s15_telluric_zero.py);
(4) barycentric correction recomputed with astropy;
(5) template sensitivity from alternative PHOENIX templates.
Output: data/rv_final.json, plots/rv_segments.png.   Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
ep = json.load(open(HERE + "/data/epochs.json"))
tz = json.load(open(HERE + "/data/telluric_zero.json"))
tc = json.load(open(HERE + "/data/telluric_check.json"))
rng = np.random.default_rng(7)
def clipped(v, e=None, nsig=3.5):
    v = np.asarray(v, float); k = np.isfinite(v)
    for _ in range(10):
        med = np.median(v[k]); mad = 1.4826*np.median(np.abs(v[k] - med)); k2 = np.isfinite(v) & (np.abs(v - med) < nsig*max(mad, 1e-3))
        if np.all(k2 == k): break
        k = k2
    return k
def analyse(tag, verbose=True):
    df = pd.read_csv(HERE + f"/data/rv_segments{tag}.csv")
    df = df[(df.order >= 9) & (df.snr > 8)]                       # orders 9..30: 4114-6958 A
    pv = df.pivot_table(index=["order", "seg"], columns="epoch", values="rv_topo"); pe = df.pivot_table(index=["order", "seg"], columns="epoch", values="e_formal")
    lam = df.pivot_table(index=["order", "seg"], columns="epoch", values="lam")[3]
    ok = pv.notna().all(axis=1); pv, pe, lam = pv[ok], pe[ok], lam[ok]
    res = dict(n_segments_all=int(len(pv)))
    # reference-solution quality: segments where epoch 3 deviates are excluded from the absolute value
    k3 = clipped(pv[3].values); res["n_abs"] = int(k3.sum())
    v3 = pv[3].values[k3]; res["rv3_topo"] = float(v3.mean()); res["rv3_sd"] = float(v3.std(ddof=1)); res["rv3_sem"] = float(v3.std(ddof=1)/np.sqrt(k3.sum()))
    res["rv3_median"] = float(np.median(v3)); res["rv3_boot"] = float(np.std([v3[rng.integers(0, len(v3), len(v3))].mean() for _ in range(4000)]))
    res["rv3_slope_per_1000A"] = float(np.polyfit(lam.values[k3] - 5500, v3, 1)[0]*1000)
    for e in (1, 2):
        d = (pv[e] - pv[3]).values; ed = np.hypot(pe[e], pe[3]).values
        k = clipped(d) & k3
        w = 1/ed[k]**2; wm = np.sum(w*d[k])/np.sum(w); chi2 = np.sum(w*(d[k] - wm)**2); dof = k.sum() - 1
        ewm = np.sqrt(1/np.sum(w))*np.sqrt(max(chi2/dof, 1.0))
        um = d[k].mean(); usem = d[k].std(ddof=1)/np.sqrt(k.sum())
        bs = []
        for _ in range(4000):
            j = rng.integers(0, k.sum(), k.sum()); bs.append(np.sum(w[j]*d[k][j])/np.sum(w[j]))
        sl = np.polyfit(lam.values[k] - 5500, d[k], 1, w=np.sqrt(w))
        # blue half vs red half
        blue = lam.values[k] < 5400
        res[f"d{e}"] = dict(n=int(k.sum()), wmean=float(wm), e_wmean=float(ewm), redchi=float(chi2/dof), umean=float(um), usem=float(usem), sd=float(d[k].std(ddof=1)),
                            median=float(np.median(d[k])), boot=float(np.std(bs)), slope_per_1000A=float(sl[0]*1000),
                            blue_mean=float(np.sum(w[blue]*d[k][blue])/np.sum(w[blue])), red_mean=float(np.sum(w[~blue]*d[k][~blue])/np.sum(w[~blue])))
    if verbose:
        print(f"[{tag or 'nominal'}] segments {res['n_segments_all']}, used for abs {res['n_abs']}: RV3(topo) = {res['rv3_topo']:.3f} sd {res['rv3_sd']:.3f} sem {res['rv3_sem']:.3f} (boot {res['rv3_boot']:.3f}), median {res['rv3_median']:.3f}, slope {res['rv3_slope_per_1000A']:+.3f} km/s/1000A")
        for e in (1, 2):
            r = res[f"d{e}"]; print(f"      RV{e}-RV3 (topo): wmean {r['wmean']:.3f} +- {r['e_wmean']:.3f} (redchi {r['redchi']:.2f}, n {r['n']}); unweighted {r['umean']:.3f} +- {r['usem']:.3f}; median {r['median']:.3f}; boot {r['boot']:.3f}; slope {r['slope_per_1000A']:+.3f}/1000A; blue {r['blue_mean']:.3f} red {r['red_mean']:.3f}")
    return res, pv, pe, lam
R0, pv, pe, lam = analyse("")
alts = {t: analyse(t)[0] for t in ("_t5500p05", "_t5600p05", "_t5800p00")}
# ---- telluric-referenced relative zero points (all bands with a converged fit)
tel = {}
for key, ekey, e in (("d1", "e1", 1), ("d2", "e2", 2)):
    rows = [(k.split("|")[0], v[key], v[ekey]) for k, v in tz.items() if k.endswith("|diff") and v[ekey] < 0.5 and abs(v[key]) < 1.5 and tz[k.split("|")[0] + "|e3"]["R"] > 30000]
    v = np.array([r[1] for r in rows]); er = np.array([r[2] for r in rows])
    wm = np.sum(v/er**2)/np.sum(1/er**2); chi2 = np.sum(((v - wm)/er)**2); dof = len(v) - 1
    we = np.sqrt(1/np.sum(1/er**2))*np.sqrt(max(chi2/dof, 1.0))
    tel[e] = dict(bands=[r[0] for r in rows], values=v.tolist(), errors=er.tolist(), wmean=float(wm), err=float(we), chi2=float(chi2), dof=int(dof), unweighted_mean=float(v.mean()), sd=float(v.std(ddof=1)))
    print(f"telluric zero point epoch {e} - epoch 3: {wm:+.3f} +- {we:.3f} km/s from {len(v)} bands (chi2/dof {chi2:.1f}/{dof}); values {np.round(v, 3)}")
# absolute zero point of the reference (epoch 3) solution: telluric bands + sky lines, observatory frame
abs_t = [tz[k]["v_t"] for k in tz if k.endswith("|e3") and tz[k]["R"] > 30000]
sky3 = [tc["e3|recal|[OI]5577 (order 22)"]["v"], tc["e3|recal|[OI]6300 (order 27)"]["v"]]
allz = np.array(abs_t + sky3)
zp3 = dict(telluric_bands=abs_t, sky_lines=sky3, median=float(np.median(allz)), mean=float(allz.mean()), sd=float(allz.std(ddof=1)), sem=float(allz.std(ddof=1)/np.sqrt(len(allz))),
           mean_excl_O2B=float(np.mean([a for a in allz if abs(a - 0.727) > 1e-3])))
print(f"epoch-3 zero point from {len(allz)} telluric/sky features: median {zp3['median']:+.3f}, mean {zp3['mean']:+.3f}, sd {zp3['sd']:.3f}, sem {zp3['sem']:.3f} km/s")
# ---- final numbers
def to_bary(v_topo, bc): return ((1 + v_topo/C_KMS)*(1 + bc/C_KMS) - 1)*C_KMS
tmpl_sd3 = float(np.std([alts[t]["rv3_topo"] - R0["rv3_topo"] for t in alts]))
tmpl_max3 = float(np.max(np.abs([alts[t]["rv3_topo"] - R0["rv3_topo"] for t in alts])))
out = dict(method="chi2 template matching (PHOENIX 5600/4.5/0.0, R=48000, vmac 3, vsini 4 km/s) in 512-px segments of orders 9-30 (4114-6958 A), "
           "wavelengths re-calibrated with the 2024-03-30 dispersion relation plus simultaneous-lamp drift; telluric-referenced relative zero points",
           nominal=R0, alt_templates=alts, telluric_rel=tel, zero_point_epoch3=zp3, epochs=[])
SYS_ABS = 0.20        # km/s: adopted absolute zero-point systematic (reference dispersion relation ~0.1, template line positions ~0.15)
for i in range(3):
    e = i + 1; bc = ep[i]["barycorr_astropy_kms"]
    if e == 3:
        vt = R0["rv3_topo"]; stat = R0["rv3_sem"]; rel_err = 0.0; tcorr = 0.0; tcorr_err = 0.0; vt_nocorr = vt
    else:
        d = R0[f"d{e}"]; tcorr = -tel[e]["wmean"]; tcorr_err = tel[e]["err"]
        vt_nocorr = R0["rv3_topo"] + d["wmean"]; vt = vt_nocorr + tcorr
        rel_err = float(np.hypot(max(d["e_wmean"], d["boot"]), tcorr_err)); stat = float(np.hypot(rel_err, R0["rv3_sem"]))
    tmpl_shift = {t: float((alts[t]["rv3_topo"] + (alts[t][f"d{e}"]["wmean"] if e < 3 else 0)) - (R0["rv3_topo"] + (R0[f"d{e}"]["wmean"] if e < 3 else 0))) for t in alts}
    tmpl_rel = {t: float(alts[t][f"d{e}"]["wmean"] - R0[f"d{e}"]["wmean"]) for t in alts} if e < 3 else {}
    row = dict(epoch=e, file=ep[i]["file"], date_obs=ep[i]["date_obs"], bjd_tdb_mid=ep[i]["bjd_tdb_mid"], btjd_mid=ep[i]["btjd_mid"], phase_tess=ep[i]["phase_tess"],
               rv_topo=float(vt), barycorr_astropy=bc, rv_bary=float(to_bary(vt, bc)), rv_bary_no_telluric_corr=float(to_bary(vt_nocorr, bc)),
               telluric_corr=float(tcorr), telluric_corr_err=float(tcorr_err),
               err_rel_to_epoch3=float(rel_err), err_stat=float(stat), err_total_abs=float(np.hypot(stat, SYS_ABS)),
               template_shift_abs=tmpl_shift, template_shift_rel=tmpl_rel)
    out["epochs"].append(row)
    print(f"epoch {e} {ep[i]['date_obs'][:10]} BJD_TDB {ep[i]['bjd_tdb_mid']:.5f} phase {ep[i]['phase_tess']:.4f}: RV_topo {vt:.3f}  bc {bc:.3f}  RV_bary = {row['rv_bary']:.3f}  (no tell. corr {row['rv_bary_no_telluric_corr']:.3f}); err rel-to-ep3 {rel_err:.3f}, stat {stat:.3f}, total abs {row['err_total_abs']:.3f}; template shifts abs {np.round(list(tmpl_shift.values()), 3)} rel {np.round(list(tmpl_rel.values()), 3)}")
out["sys_abs_adopted"] = SYS_ABS; out["template_abs_shift_sd"] = tmpl_sd3; out["template_abs_shift_max"] = tmpl_max3
# earlier quick-look values for comparison
ql = dict(priorart_linefit=[65.341, 28.602, 49.253], extend_linefit=None, task_statement=[65.6, 28.5, 49.2])
try:
    q2 = json.load(open("/PROJECT_ROOT/discovery/harden/extend_followup_coverage/data/feros_rv_own.json")); ql["extend_linefit"] = [x["rv_lines"] for x in q2["epochs"]]
except Exception as ex: print("no second quick look", ex)
out["quicklook"] = ql
out["this_minus_quicklook_task"] = [out["epochs"][i]["rv_bary"] - ql["task_statement"][i] for i in range(3)]
print("quick-look:", ql, " this - quick-look:", np.round(out["this_minus_quicklook_task"], 2))
json.dump(out, open(HERE + "/data/rv_final.json", "w"), indent=1)
# ---- plot
fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
ax[0].errorbar(lam, pv[3] - R0["rv3_topo"], pe[3], fmt="o", ms=3, lw=0.5, color="C2"); ax[0].set_ylim(-3, 3); ax[0].axhline(0, color="k", lw=0.5); ax[0].set_ylabel("RV3(seg) - mean [km/s]")
for a, e, col in ((ax[1], 1, "C0"), (ax[2], 2, "C1")):
    d = pv[e] - pv[3]; a.errorbar(lam, d - R0[f"d{e}"]["wmean"], np.hypot(pe[e], pe[3]), fmt="o", ms=3, lw=0.5, color=col); a.set_ylim(-1.5, 1.5); a.axhline(0, color="k", lw=0.5)
    a.set_ylabel(f"(RV{e}-RV3)(seg) - mean [km/s]")
ax[2].set_xlabel("wavelength [A]"); fig.tight_layout(); fig.savefig(HERE + "/plots/rv_segments.png", dpi=100)

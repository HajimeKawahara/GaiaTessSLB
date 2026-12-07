"""Part 4 - why do the six single-epoch occultation depths agree better than their errors (chi2 = 0.56 for 5 dof)?
Statistic as in s11_significance.py: MAP shape at the MAP time + polynomial baseline in the +-1 d window (segment limits and
masks of the paper), amplitude A_e, white-noise error eA_e from the residual rms.
Baseline-order variants:   V0 'bic'     order 0-4 by BIC with the template in the fit (paper)
                           Va 'masked'  order 0-4 by BIC of a polynomial-only fit to the out-of-event cadences
                           Vb 'order2'  fixed order 2;   Vc 'order3'  fixed order 3
Error variants:            E0 eA x beta (paper; beta = quadrature mean of the per-sector and pooled red-noise factors)
                           E1 eA (white noise from the in-window residual rms only)
                           E2 scatter (std) of the same statistic at the event-free trial centres of that sector and product
                           E3 eA x (robust sigma of A/eA over the null trials of that sector only, floored at 1)
For every variant: chi2 of the depths about their weighted mean, the analytic probability of a smaller chi2, and an empirical
probability: one null trial per epoch drawn at random (2 x 10^5 draws, seed 2026) treated exactly like the real epochs (a
constant true depth drops out of the statistic).  The same for the 11 pulses.
Output: t4_concordance.json
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_common import *
import pandas as pd

rng = np.random.default_rng(2026)
NDRAW = 200000
ORDERS = (0, 1, 2, 3, 4)
VAR = ("bic", "masked", "order2", "order3")
allc = F.all_event_centres()
pm = J.primary_map()
ep = J.epoch_table()


def variants_at(kind, t, f, tc, exp_d, lo, hi):
    fits = {o: stat(kind, t, f, tc, exp_d, lo, hi, fixed=o) for o in ORDERS}
    if any(v is None for v in fits.values()):
        return None
    ob = min(fits, key=lambda o: fits[o]["bic"]); om = masked_order(t, f, tc, lo, hi)
    return {"bic": fits[ob], "masked": fits[om], "order2": fits[2], "order3": fits[3]}


store = {}
for kind, epn, sec, _ in F.event_list():
    if (kind, epn) == ("occ", 27.5):
        continue
    prod = pm[(kind, epn)]
    s = D.series(sec, prod); g = s["good"]; t, f = s["t"][g], s["f"][g]
    tc = t_pred(kind, epn)
    lo, hi = F.segment_limits(t, tc, 1.0)
    beta = J.beta_of(kind, epn, prod)
    r = ep[(ep.kind == kind) & (ep.epoch == epn) & (ep["product"] == prod)].iloc[0]
    ev = variants_at(kind, t, f, tc, s["exp_d"], lo, hi)
    nul = {v: [] for v in VAR}
    for c in np.arange(t.min() - lo, t.max() - hi + 1e-9, 0.25):
        if np.min(np.abs(allc - c)) < 0.5 or not F.coverage_ok(t, c, lo, hi, CHORD):
            continue
        rn = variants_at(kind, t, f, c, s["exp_d"], lo, hi)
        if rn is None:
            continue
        for v in VAR:
            nul[v].append((rn[v]["A"], rn[v]["eA"], rn[v]["rms"], rn[v]["order"]))
    store[(kind, epn)] = dict(sector=sec, product=prod, beta=beta, beta_sector_s05=float(r.beta_sector), beta_pooled_s05=float(r.beta_pooled), ev=ev, nul={v: np.array(x) for v, x in nul.items()})
    print(f"{kind:5s} n={epn:5.1f} S{sec:<3d} {prod:8s}: " + "  ".join(f"{v}: o{ev[v]['order']} {1e6*ev[v]['A']:6.0f}+-{1e6*ev[v]['eA']*beta:3.0f}" for v in VAR) + f"   ({len(nul['bic'])} null trials)", flush=True)

out = {}


def errs(k, v, E):
    st = store[k]; r = st["ev"][v]; n = st["nul"][v]
    if E == "E0":
        return r["eA"] * st["beta"], n[:, 1] * st["beta"]
    if E == "E1":
        return r["eA"], n[:, 1]
    if E == "E2":
        sd = float(np.std(n[:, 0]))
        return sd, np.full(len(n), sd)
    if E == "E3":
        b = max(1.0, F.robust_sigma(n[:, 0] / n[:, 1]))
        return r["eA"] * b, n[:, 1] * b


def concordance(keys, v, E):
    A = np.array([store[k]["ev"][v]["A"] for k in keys]); s = np.array([errs(k, v, E)[0] for k in keys])
    m, em, x2 = wmean(A, s)
    dof = len(keys) - 1
    # empirical distribution of the same chi2: one null trial per epoch
    num = np.zeros(NDRAW); den = np.zeros(NDRAW); An = []; Sn = []
    for k in keys:
        n = store[k]["nul"][v]; se = errs(k, v, E)[1]
        j = rng.integers(0, len(n), NDRAW)
        An.append(n[j, 0]); Sn.append(se[j])
    An = np.array(An); Sn = np.array(Sn)
    w = 1 / Sn ** 2
    mn = (w * An).sum(axis=0) / w.sum(axis=0)
    c2 = (w * (An - mn) ** 2).sum(axis=0)
    return dict(variant=v, errors=E, n=len(keys), mean_ppm=1e6 * m, err_ppm=1e6 * em, chi2=x2, dof=dof, p_analytic=float(stats.chi2.cdf(x2, dof)),
                p_empirical=float((c2 <= x2).mean()), null_chi2_mean=float(c2.mean()), null_chi2_median=float(np.median(c2)),
                null_mean_scatter_ppm=float(1e6 * mn.std()), sd_of_depths_ppm=float(1e6 * np.std(A, ddof=1)), mean_err_ppm=float(1e6 * np.mean(s)),
                depths_ppm=(1e6 * A).tolist(), errs_ppm=(1e6 * s).tolist(), orders=[int(store[k]["ev"][v]["order"]) for k in keys])


pd.set_option("display.width", 250)
for kind in ("occ", "pulse"):
    keys = [k for k in store if k[0] == kind]
    rows = [concordance(keys, v, E) for v in VAR for E in ("E0", "E1", "E2", "E3")]
    df = pd.DataFrame(rows)
    print(f"\n{kind}: concordance of the {len(keys)} single-epoch amplitudes")
    print(df[["variant", "errors", "mean_ppm", "err_ppm", "sd_of_depths_ppm", "mean_err_ppm", "chi2", "dof", "p_analytic", "p_empirical", "null_chi2_mean", "null_mean_scatter_ppm"]].to_string(index=False, float_format=lambda x: f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"))
    for r in rows:
        if r["errors"] == "E0":
            print(f"   {r['variant']:7s}: orders {r['orders']}  depths " + " ".join(f"{a:.0f}+-{b:.0f}" for a, b in zip(r["depths_ppm"], r["errs_ppm"])))
    out[kind] = rows

# ---- (c) null-scan scatter against the in-window noise, per occultation epoch (paper statistic V0)
print("\n(c) per occultation epoch (BIC statistic): in-window residual rms against the rms of the null windows; white error; adopted error; null scatter of the depth")
crow = []
for k in [k for k in store if k[0] == "occ"]:
    st = store[k]; r = st["ev"]["bic"]; n = st["nul"]["bic"]
    z = n[:, 0] / n[:, 1]
    row = dict(epoch=k[1], sector=st["sector"], rms_event_ppm=1e6 * r["rms"], rms_null_median_ppm=1e6 * float(np.median(n[:, 2])), rms_ratio=float(r["rms"] / np.median(n[:, 2])),
               white_err_event_ppm=1e6 * r["eA"], white_err_null_median_ppm=1e6 * float(np.median(n[:, 1])), beta_adopted=st["beta"], beta_sector_s05=st["beta_sector_s05"], beta_pooled_s05=st["beta_pooled_s05"],
               beta_sector_here_std=float(np.std(z)), beta_sector_here_robust=float(F.robust_sigma(z)),
               adopted_err_ppm=1e6 * r["eA"] * st["beta"], null_std_ppm=1e6 * float(np.std(n[:, 0])), null_robust_ppm=1e6 * F.robust_sigma(n[:, 0]),
               adopted_over_null_std=float(r["eA"] * st["beta"] / np.std(n[:, 0])), n_null=int(len(n)), n_indep_windows=float(len(n) * 0.25 / 2.0),
               null_std_masked_ppm=1e6 * float(np.std(st["nul"]["masked"][:, 0])), null_std_order2_ppm=1e6 * float(np.std(st["nul"]["order2"][:, 0])), null_std_order3_ppm=1e6 * float(np.std(st["nul"]["order3"][:, 0])),
               null_mean_bic_ppm=1e6 * float(np.mean(n[:, 0])), null_mean_masked_ppm=1e6 * float(np.mean(st["nul"]["masked"][:, 0])),
               frac_null_same_order_bic_vs_masked=float(np.mean(n[:, 3] == st["nul"]["masked"][:, 3])))
    crow.append(row)
cd = pd.DataFrame(crow)
print(cd[["sector", "rms_event_ppm", "rms_null_median_ppm", "rms_ratio", "white_err_event_ppm", "white_err_null_median_ppm", "beta_adopted", "beta_sector_here_std", "adopted_err_ppm", "null_std_ppm", "null_robust_ppm",
          "adopted_over_null_std", "null_std_masked_ppm", "null_std_order2_ppm", "null_std_order3_ppm", "n_indep_windows", "frac_null_same_order_bic_vs_masked"]].to_string(index=False, float_format=lambda x: f"{x:.2f}" if abs(x) < 10 else f"{x:.0f}"))
out["per_epoch_noise"] = crow
out["per_epoch_noise_summary"] = dict(mean_rms_ratio=float(cd.rms_ratio.mean()), mean_adopted_over_null_std=float(cd.adopted_over_null_std.mean()),
                                      quadrature_mean_adopted_err_ppm=float(np.sqrt(np.mean(cd.adopted_err_ppm ** 2))), quadrature_mean_null_std_ppm=float(np.sqrt(np.mean(cd.null_std_ppm ** 2))),
                                      quadrature_mean_white_err_ppm=float(np.sqrt(np.mean(cd.white_err_event_ppm ** 2))))
print("   summary:", {k: round(v, 3) for k, v in out["per_epoch_noise_summary"].items()})

# ---- invariance of the BIC choice to a signal of the template shape (exact identity; numerical check on sector 93)
k = ("occ", 29.5); st = store[k]
s = D.series(st["sector"], st["product"]); g = s["good"]; t, f = s["t"][g], s["f"][g]
lo, hi = F.segment_limits(t, t_pred(*k), 1.0)
chk = []
for c in np.arange(t.min() - lo, t.max() - hi + 1e-9, 0.25):
    if np.min(np.abs(allc - c)) < 0.5 or not F.coverage_ok(t, c, lo, hi, CHORD):
        continue
    r0 = stat("occ", t, f, c, s["exp_d"], lo, hi)
    f2 = f.copy(); mm = np.abs(t - c) < 0.3; f2[mm] -= 527e-6 * shape("occ", t[mm], c, s["exp_d"])
    r1 = stat("occ", t, f2, c, s["exp_d"], lo, hi)
    chk.append((r0["order"] == r1["order"], 1e6 * (r1["A"] - r0["A"]) - 527.0))
chk = np.array(chk, float)
out["bic_invariance_check_S93"] = dict(n=int(len(chk)), frac_same_order=float(chk[:, 0].mean()), max_abs_recovered_minus_injected_minus_null_ppm=float(np.abs(chk[:, 1]).max()))
print(f"\ninvariance check (S93, {len(chk)} positions, 527 ppm template-shaped dip injected): same BIC order in {100*chk[:,0].mean():.0f} % of the trials; "
      f"largest |recovered - injected - null value| = {np.abs(chk[:,1]).max():.2e} ppm")

# ---- combined depth for the baseline-order variants: joint MAP refits (two starts) and windows
main = J.build(exclude=MAIN_EXCLUDE)
r1m, r2m = two_start_map(main)
jr = []
import copy
for label, kw, per_epoch in (("bic (paper)", dict(), None), ("order by BIC with the event masked", dict(), "masked"), ("fixed order 2", dict(order=2), None), ("fixed order 3", dict(order=3), None),
                             ("window +-0.75 d, BIC", dict(window=0.75), None), ("window +-0.5 d, BIC", dict(window=0.5), None),
                             ("window +-0.75 d, fixed order 2", dict(window=0.75, order=2), None), ("window +-0.5 d, fixed order 2", dict(window=0.5, order=2), None)):
    data = J.build(exclude=MAIN_EXCLUDE, **kw)
    if per_epoch == "masked":
        for e in data:
            set_order(e, masked_order(e.t, e.y, e.tc_nom, e.lo, e.hi))
    r1, r2 = two_start_map(data)
    oc = [e for e in data if e.kind == "occ"]
    A, s_ = fixed_shape_depths(oc); m, em, x2 = wmean(A, s_)
    jr.append(dict(variant=label, D_map_start_s09=r1[1]["D_ppm"], D_map_start_mcmc=r2[1]["D_ppm"], shift_map_start_s09=r1[1]["D_ppm"] - r1m[1]["D_ppm"], shift_map_start_mcmc=r2[1]["D_ppm"] - r2m[1]["D_ppm"],
                   D_fixed_shape=1e6 * m, err_fixed_shape=1e6 * em, chi2=x2, p_chi2_le=float(stats.chi2.cdf(x2, 5)), orders=[int(e.order) for e in oc], depths=(1e6 * A).tolist(), errs=(1e6 * s_).tolist()))
jd = pd.DataFrame(jr)
print("\njoint depth for the baseline variants (17 epochs; MAP refits from two starts and fixed-shape mean of the six occultation depths):")
print(jd[["variant", "D_map_start_s09", "D_map_start_mcmc", "shift_map_start_s09", "shift_map_start_mcmc", "D_fixed_shape", "err_fixed_shape", "chi2", "p_chi2_le", "orders"]].to_string(index=False, float_format=lambda x: f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"))
out["joint_variants"] = jr
d_ = jd.D_fixed_shape.values
out["joint_variants_summary"] = dict(fixed_shape_range=[float(d_.min()), float(d_.max())], fixed_shape_rms_about_paper=float(np.sqrt(np.mean((d_[1:] - d_[0]) ** 2))),
                                     map_shift_rms_s09=float(np.sqrt(np.mean(jd.shift_map_start_s09.values[1:] ** 2))), map_shift_rms_mcmc=float(np.sqrt(np.mean(jd.shift_map_start_mcmc.values[1:] ** 2))),
                                     map_shift_range=[float(min(jd.shift_map_start_s09.min(), jd.shift_map_start_mcmc.min())), float(max(jd.shift_map_start_s09.max(), jd.shift_map_start_mcmc.max()))])
print("   summary:", out["joint_variants_summary"])
# all 17 epochs together
o0 = [r for r in out["occ"] if r["variant"] == "bic" and r["errors"] == "E0"][0]; p0 = [r for r in out["pulse"] if r["variant"] == "bic" and r["errors"] == "E0"][0]
out["all_17"] = dict(chi2=o0["chi2"] + p0["chi2"], dof=15, p_le=float(stats.chi2.cdf(o0["chi2"] + p0["chi2"], 15)))
print(f"\nall 17 epochs (paper statistic): chi2 = {out['all_17']['chi2']:.2f} for 15 dof, P(<=) = {out['all_17']['p_le']:.3f}")
jdump(out, "t4_concordance.json")

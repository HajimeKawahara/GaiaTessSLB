"""Part 3 - leave-one-out and inclusion tests of the joint occultation depth.
MAP refits of the joint model (configuration b: a/R1 prior; all epochs share one shape) and, as a cross-check that does not
depend on the optimiser, the inverse-variance mean of the single-epoch depths for the fixed MAP shape.
Output: t3_loo.json
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_common import *
import pandas as pd

main = J.build(exclude=MAIN_EXCLUDE)
r1m, r2m = two_start_map(main)
occ = [e for e in main if e.kind == "occ"]
A6, s6 = fixed_shape_depths(occ)
D6, E6, X6 = wmean(A6, s6)
print(f"main sample (11 pulses + 6 occultations): MAP depth {r1m[1]['D_ppm']:.1f} ppm (s09 start; file 516.9) / {r2m[1]['D_ppm']:.1f} ppm (MCMC-MAP start; file 526.9);"
      f" fixed-shape mean {1e6*D6:.1f} +- {1e6*E6:.1f} ppm, chi2 {X6:.2f}/5")
ALL_BUT_87 = [(k, n) for k, n, _, _ in F.event_list() if (k, n) != ("occ", 27.5)]
e87 = J.build(exclude=ALL_BUT_87)[0]                                   # standard rule: +-1 d, BIC, own 5x5, sigma = rms x beta
t1 = json.load(open(os.path.join(HERE, "t1_s87.json")))
g87 = {(r["aperture"], r["window_d"], r["order"]): r for r in t1["B_grid"]}
emp_std = g87[("ap5", 1.0, "bic")]["emp_err_ppm"]


def with_err(e, err_ppm):
    import copy
    e2 = copy.copy(e)
    tmv = -shape("occ", e.t, t_pred("occ", e.epoch), e.exp_d); tp = tmv - e.Q @ (e.Q.T @ tmv)
    e2.sig = 1e-6 * err_ppm * float(np.sqrt(tp @ tp))
    return e2


# sector 11 without the QLP mask (SPOC quality word only; symmetric window)
s11_unmasked = [e for e in J.build(exclude=[(k, n) for k, n, _, _ in F.event_list() if (k, n) != ("occ", 1.5)], qlp_mask_exempt=(("occ", 27.5), ("occ", 1.5)))][0]
variants = {"main (6 epochs)": main}
for e in occ:
    variants[f"without S{e.sector} (n = {e.epoch})"] = [x for x in main if x is not e]
variants["with S87, standard rule (+-1 d, BIC order 2, error rms x beta = 182 ppm)"] = main + [e87]
variants[f"with S87, standard rule, empirical error ({emp_std:.0f} ppm)"] = main + [with_err(e87, emp_std)]
variants["with S87 (standard rule), without S11"] = [x for x in main if not (x.kind == "occ" and x.sector == 11)] + [e87]
variants["S11 with the SPOC quality word only (QLP-flagged stretch kept, symmetric +-1 d window)"] = [x for x in main if not (x.kind == "occ" and x.sector == 11)] + [s11_unmasked]
rows = []
for name, data in variants.items():
    r1, r2 = two_start_map(data)
    oc = [e for e in data if e.kind == "occ"]
    A, s = fixed_shape_depths(oc)
    m, em, x2 = wmean(A, s)
    rows.append(dict(variant=name, n_occ=len(oc), D_map_start_s09=r1[1]["D_ppm"], D_map_start_mcmc=r2[1]["D_ppm"], shift_map_start_s09=r1[1]["D_ppm"] - r1m[1]["D_ppm"],
                     shift_map_start_mcmc=r2[1]["D_ppm"] - r2m[1]["D_ppm"], D_fixed_shape=1e6 * m, err_fixed_shape=1e6 * em, shift_fixed_shape=1e6 * (m - D6),
                     chi2_const=x2, dof=len(oc) - 1, p_chi2_le=float(stats.chi2.cdf(x2, len(oc) - 1)),
                     occ_offset_min_s09=r1[1]["occ_offset_min"], occ_offset_min_mcmc=r2[1]["occ_offset_min"]))
df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}"))
loo = df[df.variant.str.startswith("without S")]
n = len(loo)
jk = {k: float(np.sqrt((n - 1) / n * np.sum((loo[k].values - loo[k].values.mean()) ** 2))) for k in ("D_map_start_s09", "D_map_start_mcmc", "D_fixed_shape")}
summ = dict(loo_shift_range_map_start_s09=[float(loo.shift_map_start_s09.min()), float(loo.shift_map_start_s09.max())],
            loo_shift_range_map_start_mcmc=[float(loo.shift_map_start_mcmc.min()), float(loo.shift_map_start_mcmc.max())],
            loo_shift_range_fixed_shape=[float(loo.shift_fixed_shape.min()), float(loo.shift_fixed_shape.max())],
            loo_D_range_fixed_shape=[float(loo.D_fixed_shape.min()), float(loo.D_fixed_shape.max())],
            loo_D_range_map_start_s09=[float(loo.D_map_start_s09.min()), float(loo.D_map_start_s09.max())],
            loo_D_range_map_start_mcmc=[float(loo.D_map_start_mcmc.min()), float(loo.D_map_start_mcmc.max())],
            jackknife_sigma=jk, all_variants_shift_range_fixed_shape=[float(df.shift_fixed_shape.min()), float(df.shift_fixed_shape.max())],
            all_variants_shift_range_map=[float(min(df.shift_map_start_s09.min(), df.shift_map_start_mcmc.min())), float(max(df.shift_map_start_s09.max(), df.shift_map_start_mcmc.max()))],
            s11_unmasked=dict(depth_ppm=float(1e6 * fixed_shape_depths([s11_unmasked])[0][0]), err_ppm=float(1e6 * fixed_shape_depths([s11_unmasked])[1][0]), order=int(s11_unmasked.order),
                              window=[float(s11_unmasked.lo), float(s11_unmasked.hi)]))
print("\nleave-one-out shifts of the joint depth (ppm): MAP (s09 start) %.1f..%.1f; MAP (MCMC-MAP start) %.1f..%.1f; fixed shape %.1f..%.1f; jackknife sigma %.1f / %.1f / %.1f"
      % (*summ["loo_shift_range_map_start_s09"], *summ["loo_shift_range_map_start_mcmc"], *summ["loo_shift_range_fixed_shape"], jk["D_map_start_s09"], jk["D_map_start_mcmc"], jk["D_fixed_shape"]))
print("S11 unmasked epoch:", summ["s11_unmasked"])
jdump(dict(main=dict(D_map_start_s09=r1m[1]["D_ppm"], D_map_start_mcmc=r2m[1]["D_ppm"], D_fixed_shape=1e6 * D6, err_fixed_shape=1e6 * E6, chi2=X6,
                     per_epoch=[dict(epoch=e.epoch, sector=e.sector, depth_ppm=1e6 * a, err_ppm=1e6 * s_, order=e.order) for e, a, s_ in zip(occ, A6, s6)]),
           variants=rows, summary=summ), "t3_loo.json")

"""Systematic terms: the joint fit is repeated (maximum a posteriori, same priors as configuration b_aRprior, and the
geometry-free configuration a_free) for alternative photometric products, baseline treatments and epoch selections.
The spread of each parameter over a group of variants is reported as the systematic term of that group.

Groups
  products : own 5x5 for all epochs (no 2-min data), own 3x3, own 7x7, TESS-SPOC SAP, TESS-SPOC PDCSAP, 2-min PDCSAP
             (QLP is listed separately: its flux normalisation is not independently known)
  baselines: window 0.6 d and 1.5 d (BIC order), fixed order 2 in 0.75 d, fixed order 3 in 1 d, BIC order + 1, wotan biweight
             (1-d window, events masked)
  epochs   : without the S27 pulse, without the S88 pulse, without both; with the S87 occultation; leave-one-out for all 17
  noise    : white-noise weights (beta = 1)
Output: systematics.json, systematics_variants.csv
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
from slb_common import scale
AR0, AR0_SIG = scale()["aR"]                # 101.2 +- 1.9, final stellar values (was 99.56 +- 3.9 provisional)
MAIN_EXCLUDE = [("occ", 27.5)]
FFI_PULSE = [7.0, 8.0, 9.0, 10.0, 11.0, 20.0, 28.0, 30.0, 31.0]
FFI_OCC = [9.5, 10.5, 20.5, 27.5, 28.5, 29.5]
ALL_EP = [("pulse", n) for n in [0.0, 2.0] + FFI_PULSE] + [("occ", n) for n in [1.5] + FFI_OCC]


def pmap(prod_ffi=None, prod_2min=None):
    m = {}
    if prod_ffi:
        for k, n in ALL_EP:
            if (k, n) not in (("pulse", 0.0), ("pulse", 2.0), ("occ", 1.5)):
                m[(k, n)] = prod_ffi
    if prod_2min:
        for kn in (("pulse", 0.0), ("pulse", 2.0), ("occ", 1.5)):
            m[kn] = prod_2min
    return m


def variants():
    V = {"main": dict(group="main")}
    V["prod_own5_all"] = dict(group="products", product_map=pmap(None, "own_ap5"))
    V["prod_own3"] = dict(group="products", product_map=pmap("own_ap3", None))
    V["prod_own7"] = dict(group="products", product_map=pmap("own_ap7", None))
    V["prod_spoc_sap"] = dict(group="products", product_map=pmap("spoc_sap", "spoc_sap"))
    V["prod_spoc_pdc"] = dict(group="products", product_map=pmap("spoc_pdc", "spoc_pdc"))
    V["prod_2min_pdc"] = dict(group="products", product_map=pmap(None, "s2_pdc"))
    V["prod_qlp"] = dict(group="qlp", product_map=pmap("qlp", "qlp"))
    V["base_win0.6"] = dict(group="baselines", window=0.6)
    V["base_win1.5"] = dict(group="baselines", window=1.5)
    V["base_order2_win0.75"] = dict(group="baselines", window=0.75, order=2)
    V["base_order3_win1.0"] = dict(group="baselines", window=1.0, order=3)
    V["base_bic_plus1"] = dict(group="baselines", order_plus=1)
    V["base_biweight"] = dict(group="baselines", detrend="biweight")
    V["ep_no_S27"] = dict(group="epochs", exclude=MAIN_EXCLUDE + [("pulse", 7.0)])
    V["ep_no_S88"] = dict(group="epochs", exclude=MAIN_EXCLUDE + [("pulse", 28.0)])
    V["ep_no_S27_S88"] = dict(group="epochs", exclude=MAIN_EXCLUDE + [("pulse", 7.0), ("pulse", 28.0)])
    V["ep_with_S87_win1.0"] = dict(group="s87", exclude=[])
    V["ep_with_S87_win0.5"] = dict(group="s87", exclude=[], window=0.5)
    V["base_win0.5"] = dict(group="s87ref", window=0.5)            # reference for the previous line
    V["noise_white"] = dict(group="noise", beta_scale=False)
    for k, n in ALL_EP:
        if (k, n) != ("occ", 27.5):
            V[f"loo_{k}_{n}"] = dict(group="leave_one_out", exclude=MAIN_EXCLUDE + [(k, n)])
    return V


def fit_variant(item):
    name, spec = item
    import slb_joint as J
    import slb_fit as F
    from scipy.optimize import minimize
    kw = dict(product_map=spec.get("product_map"), window=spec.get("window", 1.0), order=spec.get("order", "bic"),
              detrend=spec.get("detrend", "poly"), exclude=spec.get("exclude", MAIN_EXCLUDE), beta_scale=spec.get("beta_scale", True))
    data = J.build(**kw)
    if spec.get("order_plus"):
        # raise every BIC order by one: rebuild the projection matrices
        for e in data:
            e.order += spec["order_plus"]
            X = F.poly_design(e.t - e.tc_nom, e.order)
            e.Q, _ = np.linalg.qr(X)
            e.yp = e.y - e.Q @ (e.Q.T @ e.y); e.yp2 = float(e.yp @ e.yp); e.Qe = e.Q[e.ie]; e.ype = e.yp[e.ie]
    out = dict(name=name, group=spec["group"], n_epochs=len(data), products=",".join(sorted(set(e.product for e in data))))
    for cname, geom, aRp in (("b", "aR", (AR0, AR0_SIG)), ("a", "chord", None)):
        th0 = J.start_point(geom)
        sc = np.array([0.003, 2e-4, 40, 0.05, 0.05, 0.08 if geom == "chord" else 3.0, 0.08, 50, 1e-4, 0.03])
        best = th0.copy(); fbest = np.inf
        for it in range(4):
            r = minimize(lambda u: -J.lnprob(best + u * sc, data, geom, aRp, None), np.zeros(10), method="Powell",
                         options=dict(xtol=1e-3, ftol=1e-8, maxfev=6000))
            if np.isfinite(r.fun) and r.fun < fbest - 1e-6:
                best = best + r.x * sc; fbest = r.fun
            else:
                break
        d = J.derived(best, geom)
        for k, v in d.items():
            out[f"{cname}_{k}"] = float(v)
        out[f"{cname}_chi2"] = float(J.chi2(best, data, geom))
        out[f"{cname}_neglnp"] = float(fbest)
        if cname == "a":
            # profile of the geometry-free fit over b (other parameters re-optimised with Nelder-Mead from the MAP)
            prof = {}
            for bb in (0.0, 0.3, 0.6, 0.8, 0.9):
                th = best.copy(); th[6] = bb
                idx = [0, 1, 2, 3, 4, 5, 7, 8, 9]
                def g(u):
                    t = th.copy(); t[idx] = th[idx] + u * sc[idx]
                    return -J.lnprob(t, data, geom, aRp, None)
                r = minimize(g, np.zeros(9), method="Powell", options=dict(xtol=1e-3, ftol=1e-8, maxfev=4000))
                prof[bb] = float(r.fun)
            mn = min(min(prof.values()), fbest)
            for bb, v in prof.items():
                out[f"a_dlnp_b{bb}"] = float(2 * (v - mn))
    return out


if __name__ == "__main__":
    V = variants()
    t0 = time.time()
    with get_context("spawn").Pool(7) as pool:
        rows = pool.map(fit_variant, list(V.items()), chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "systematics_variants.csv"), index=False, float_format="%.8g")
    print(f"{len(df)} variants in {time.time()-t0:.0f} s")
    keys = ["T0", "T_ref", "P", "K_ppm", "peak_ppm", "Tch_h", "b", "aR", "D_ppm", "occ_offset_min", "occ_offset_geo_min", "ecosw", "esinw",
            "dur_ratio", "Tch_occ_h", "u1", "u2", "T14_ring_h", "ingress_ring_min", "dens_1pq_solar", "inc_deg", "b_occ", "T14_occ_h"]
    main = df[df.name == "main"].iloc[0]
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    show = ["name", "n_epochs", "b_T0", "b_P", "b_K_ppm", "b_peak_ppm", "b_Tch_h", "b_b", "b_D_ppm", "b_occ_offset_min", "b_esinw", "b_dur_ratio", "a_b", "a_aR", "a_K_ppm",
            "a_dlnp_b0.0", "a_dlnp_b0.6", "a_dlnp_b0.8", "a_dlnp_b0.9"]
    print(df[show].to_string(index=False, float_format=lambda v: f"{v:.5f}" if abs(v) < 100 else f"{v:.4f}"))
    out = dict(main={k: float(main[k]) for k in df.columns if isinstance(main[k], (float, np.floating))}, groups={})
    for cfg in ("b", "a"):
        for grp in ("products", "baselines", "epochs", "s87", "s87ref", "qlp", "noise", "leave_one_out"):
            g = df[df.group == grp]
            res = {}
            for k in keys:
                col = f"{cfg}_{k}"
                dv = g[col].values - main[col]
                res[k] = dict(rms=float(np.sqrt(np.mean(dv ** 2))), max_abs=float(np.max(np.abs(dv))), mean=float(np.mean(dv)),
                              worst=str(g.name.values[int(np.argmax(np.abs(dv)))]))
                if grp == "leave_one_out":
                    n = len(dv)
                    res[k]["jackknife_sigma"] = float(np.sqrt((n - 1) / n * np.sum((g[col].values - g[col].values.mean()) ** 2)))
            out["groups"][f"{cfg}:{grp}"] = res
    # total systematic (configuration b): quadrature sum of the rms deviations of the products, baselines and epochs groups
    tot = {}
    for k in keys:
        parts = [out["groups"][f"b:{g}"][k]["rms"] for g in ("products", "baselines", "epochs")]
        tot[k] = dict(products=parts[0], baselines=parts[1], epochs=parts[2], total=float(np.sqrt(np.sum(np.square(parts)))))
    out["systematic_b"] = tot
    tot = {}
    for k in keys:
        parts = [out["groups"][f"a:{g}"][k]["rms"] for g in ("products", "baselines", "epochs")]
        tot[k] = dict(products=parts[0], baselines=parts[1], epochs=parts[2], total=float(np.sqrt(np.sum(np.square(parts)))))
    out["systematic_a"] = tot
    json.dump(out, open(os.path.join(HERE, "systematics.json"), "w"), indent=1)
    print("\nsystematic terms (configuration b; rms deviation from the main fit per group, and quadrature total):")
    for k in keys:
        t = out["systematic_b"][k]
        jk = out["groups"]["b:leave_one_out"][k]["jackknife_sigma"]
        print(f"  {k:20s} main {main['b_'+k]:.6f}  products {t['products']:.6f}  baselines {t['baselines']:.6f}  epochs {t['epochs']:.6f}  total {t['total']:.6f}"
              f"   | S87 incl. {out['groups']['b:s87'][k]['max_abs']:.6f}  QLP {out['groups']['b:qlp'][k]['max_abs']:.6f}  white {out['groups']['b:noise'][k]['max_abs']:.6f}  jackknife sigma {jk:.6f}")

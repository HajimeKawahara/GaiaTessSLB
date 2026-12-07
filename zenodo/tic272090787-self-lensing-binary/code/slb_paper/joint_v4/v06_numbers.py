"""Print the numbers of the adopted configuration (C_broad) that the Letter quotes.  Run: python -I v06_numbers.py"""
import os, json
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(H, "v02_results.json")))
S = json.load(open(os.path.join(H, "v03_supplement.json"))) if os.path.exists(os.path.join(H, "v03_supplement.json")) else {}


def f(d, n=4):
    return "%.*f -%.*f +%.*f" % (n, d["value"], n, d["minus"], n, d["plus"])


i1 = R["item1"]["C"]; i2 = R["item2"]["C"]
print("velocity errors C:", R["meta"]["velocity_models"]["C"])
print("K1", f(i1["K1"], 3), "| gamma", f(i1["gamma"], 3), "| esw", f(i1["esw"], 4), "| e95", i1["e_95"], "| fM", f(i1["fm"], 5), "| a1sini", f(i1["a1sini"], 5))
print("corr K1,esw", i1["corr_K1_esw"], "dK1/desw", i1["dK1_desw"])
print("dt", f(i2["dt"], 4), "sd", i2["dt_sd"], "hours", i2["dt_hours"], i2["dt_sd_hours"])
for name in ("C_formal", "C_broad"):
    c = R["configs"][name]; print("=====", name)
    i3 = c["item3"]; print("M_dyn", f(i3["M_dyn"]), "sd parts M1", i3["M_dyn_sd_from_M1_only"], "fM", i3["M_dyn_sd_from_fM_only"], "dM/dM1", i3["dMdyn_dM1_analytic"], "fixed M1:", i3["M_dyn_for_fixed_M1"])
    print("a/R1 kepler", f(c["aR_kepler"]["a_over_R1"], 2), "a", f(c["aR_kepler"]["a_au"]))
    L = c["item4"]["lens_esw_feros"]; print("M_lens", f(L["ML"]), "ratio", f(L["ratio"]), "95", L["ratio_95"], "b", f(L["b"], 3), "K", f(L["K_ppm"], 0), "aR", f(L["aR"], 2), "ESS", L["ess"])
    print("  ratio budget", json.dumps(L["ratio_budget"])[:600])
    print("  ML budget total", json.dumps(L["ML_budget_total"])[:300])
    Lp = c["item4"]["lens_esw_photometric"]; print("M_lens phot", f(Lp["ML"]), "ratio", f(Lp["ratio"]), "b", f(Lp["b"], 3))
    F = c["item4"]["free"]; print("s", f(F["s"]), "R_WD amp", f(F["R_WD_from_amplitude"], 5), "P<=0", F["P_rw2_le_0"], "sigma", F["finite_disc_sigma"], "R_MR", F["R_MR"]["value"], "K meas", f(F["K_measured_ppm"], 0), "pred", f(F["K_predicted_ppm"], 0))
    N = c["item5"]; print("no star: M1", f(N["M1"]), "M2", f(N["M2"]), "a", f(N["a"]))
    for tag in ("C0_no_gaia", "C1_with_gaia"):
        C = c["item6"][tag]
        print(tag, "M2", f(C["M2"]), "M1", f(C["M1"]), "R1", f(C["R1"]), "K1", f(C["K1"], 3), "esw", f(C["esw"]), "e95", C["e_95"], "a", f(C["a"]), "aR", f(C["aR"], 2), "b", f(C["b"], 3),
              "i", f(C["i_deg"], 3), C["i_mirror_deg"], "RE", f(C["RE"], 5), "K", f(C["K_ppm"], 0), "rwd", f(C["rwd"], 5), "teff", f(C["teff"], 0), "age", f(C["age"], 2), "gam", f(C["gamF"], 3), "logg1", f(C["logg1"], 3),
              "peak", f(C["peak_ppm"], 0), "Tch", f(C["Tch"], 3), "1-sini", C["one_minus_sini"], "P(i>90)", C.get("P_i_gt_90"), "ESS", C["ess"])
    I = c["item7"]
    for k in ("test_main", "test_other_sign", "test_no_gamma", "test_with_dw", "test_gaia_cov_x1p5"):
        t = I[k]; print("  ", k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in t.items() if kk in ("chi2", "dof", "p_value", "n", "quantities")})
    for q in I["per_quantity"]:
        print("   %-42s Gaia %.5f +- %.5f | this %.5f +- %.5f | %+.2f" % (q["quantity"], q["gaia"], q["gaia_err"], q["this_work"], q["this_work_err"], q["delta_over_sigma"]))
    print("  a0/a1sini", I["a0_over_a1sini"], "ecc vec", I["eccentricity_vector_2d"])
if "item8" in R:
    for name, s in R["item8"].items():
        a = s["R1_mist"]; e = s["R1_exponent"]; r = s["rho_0p5"]
        print("== item8", name, "R1=0.934: ML", f(a["lens_chain_c"]["ML"]), "ratio", f(a["lens_chain_c"]["ratio"]), "shift", a["ML_shift_fraction"], "| a_free ML", f(a["lens_chain_a_free"]["ML"]), "ratio", f(a["lens_chain_a_free"]["ratio"]))
        print("   exponent total FD", e["finite_difference_total"], "regr", e["regression_total"], "fixed K", e["regression_fixed_K"])
        print("   rho=0.5: ratio", f(r["lens"]["ratio"]), "s", f(r["free"]["s"]), "C0 M2", f(r["C0"]["M2"]), "disc", r["free"]["finite_disc_sigma"])
for k, v in S.get("free_a_free_chain", {}).items():
    print("free a_free", k, "s", f(v["s"]), "R_WD", f(v["R_WD_from_amplitude"], 5), "sigma", v["finite_disc_sigma"], "ESS", v["ess_s"])
for k, v in S.get("gaia_vs_feros_tess_only", {}).items():
    print("gaia vs feros+tess only", k, v["chi2"], v["dof"], v["p_value"])

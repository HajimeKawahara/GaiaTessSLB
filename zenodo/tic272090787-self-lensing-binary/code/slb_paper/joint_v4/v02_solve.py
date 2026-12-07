"""Gaia-free solution of TIC 272090787 and its comparison with the Gaia DR3 NSS orbit (answers to the review of the Letter).

Configurations: velocity-error model A / B (see v00_lib.py) x M1 prior formal N(0.9966, 0.0389) / broad N(0.9966, 0.060).
Routes (all without the Gaia orbit unless stated; the Gaia parallax enters only through R1 and the white-dwarf temperature):
  item 1  F1   FEROS + TESS ephemeris: flat priors in gamma, K1, e sin w; T_conj, P, e cos w from the photometry-only TESS chain
  item 2  PH   circular orbit, conjunction time free: exact solution of (gamma, K1, T_conj), errors by Monte Carlo
  item 3  DYN0 F1 + M1 prior + sin i = 1 (|cos i| < R1/a)
  item 4  LENS0 TESS chain + R1 + M1 (Kepler III) + M-R relation + e sin w (from F1, or photometric); FREE0 amplitude free
  item 5  NOSTAR0 TESS chain + FEROS + R1 + M-R relation, no M1 prior
  item 6  C0 = COMB without Gaia (TESS chain + FEROS + M1 + R1 + M-R, lens mass = M2);  C1 = C0 + Gaia NSS likelihood
  item 7  chi-square of the Gaia NSS elements against C0, covariance of the difference
  item 8  sensitivities (R1 of the MIST model, total exponent of R1, correlation of M1 and R1)
Light-curve chain: c_aR_gaiak (a/R1 and e sin w priors divided out exactly; its e sin w prior, sd 0.0107, is wider than any
target used here, so the importance weights are bounded); d_aR_rvk and b_aRprior as cross-checks.
Run: python -I v02_solve.py   -> v02_results.json, v02_samples_<config>.npz, stdout (v02_solve.log.txt)
"""
import os, sys, json, time
import numpy as np
from scipy import stats as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v00_lib import *

T00 = time.time()
CH = "c_aR_gaiak"
RES = dict(meta=dict(
    velocity_models={k: [float(x) for x in v] for k, v in S_RV.items()}, velocities=[float(x) for x in V_RV], bjd=[float(x) for x in T_RV],
    jitter=JIT, calibration_systematic_B=CAL_SYS, calibration_systematic_C=CAL_SYS_C, err_stat_kms=[float(x) for x in ERR_STAT], telluric_correction="not applied (rv_without_telluric_correction)", M1_formal=[M1_0, M1_S], M1_broad=[M1_0, M1_S_BROAD], R1=[R1_0, R1_S],
    gaia_y0=dict(zip(YLAB, [float(x) for x in y0])), gaia_sd=dict(zip(YLAB, [float(x) for x in sy])), gaia_flags=graw["extra"],
    chain=CH, chain_priors_divided_out=CHPR[CH], seeds="numpy default_rng(20261116 + k), k fixed per run",
    light_travel="T_conj = T_pulse + (a2 - a1)/c (50 s); velocities evaluated at emission times t - (a1/c) sin(theta)",
    zero_points_gamma=dict(feros_absolute=ZP_ABS, feros_minus_gaia_rvs=ZP_INSTR)))
K1G, EK1G = k1_gaia(); A0AU, EA0AU = a0_gaia_au()


def P3(x, w, f=1.0):
    s = stat(np.asarray(x) * f, w); return s


def fmt(s, d=4):
    return "%.*f -%.*f +%.*f" % (d, s["value"], d, s["minus"], d, s["plus"])


# ====================================================================================================== items 1 and 2
def exact_solution(cfg, Tc, P, ecw, v):
    """3 velocities, 3 unknowns (gamma, K1, h = e sin w): root of det[1, c(h), v] = 0 by the secant method (vectorised)"""
    t = t_rv(cfg)

    def f(h):
        c = rv_basis(t, Tc, P, ecw, h)
        return (c[:, 1] - c[:, 0]) * (v[:, 2] - v[:, 0]) - (c[:, 2] - c[:, 0]) * (v[:, 1] - v[:, 0]), c
    h0 = np.zeros(len(Tc)); h1 = np.full(len(Tc), 0.005)
    f0, _ = f(h0); f1, c = f(h1)
    for _ in range(25):
        dh = np.where(np.abs(f1 - f0) > 1e-300, -f1 * (h1 - h0) / np.where(f1 == f0, 1.0, f1 - f0), 0.0)
        h0, f0 = h1, f1
        h1 = h1 + dh; f1, c = f(h1)
        if np.max(np.abs(dh)) < 1e-12:
            break
    K = (v[:, 1] - v[:, 0]) / (c[:, 1] - c[:, 0]); g = v[:, 0] - K * c[:, 0]
    return g, K, h1


def item1(vel):
    cfg = Cfg("F1_" + vel, vel=vel)
    D = run_dyn(cfg, seed=101, n=600000, use_gaia=False, flat="K1", esw_prop=(0.001, 0.030), seed0=SEED2)
    w = D["w"]
    o = dict(method="importance sampling, flat priors in gamma, K1, e sin w; T_conj, P, e cos w from the TESS chain a_free (photometry only) with systematics kernels; 3 data, 3 parameters",
             s_rv=[float(x) for x in cfg.s_rv], K1=P3(D["K1"], w), gamma=P3(D["gamF"], w), esw=P3(D["esw"], w), ecw=P3(D["ecw"], w),
             e_95=float(wq(D["e"], w, (0.95,))[0]), e_68=float(wq(D["e"], w, (0.68,))[0]), e_997=float(wq(D["e"], w, (0.997,))[0]),
             fm=P3(D["fm"], w), a1sini=P3(D["a1sini"], w), ess=ess(w), gamma_zero_point_sys=ZP_ABS)
    o["K1_mean_sd"] = msd(D["K1"], w); o["esw_mean_sd"] = msd(D["esw"], w); o["gamma_mean_sd"] = msd(D["gamF"], w)
    o["fm_mean_sd"] = msd(D["fm"], w); o["a1sini_mean_sd"] = msd(D["a1sini"], w)
    wn = w / w.sum(); X = np.c_[D["K1"], D["esw"], D["gamF"]]; Xc = X - wn @ X; cv = (Xc * wn[:, None]).T @ Xc
    o["corr_K1_esw"] = float(cv[0, 1] / np.sqrt(cv[0, 0] * cv[1, 1])); o["corr_K1_gamma"] = float(cv[0, 2] / np.sqrt(cv[0, 0] * cv[2, 2]))
    o["dK1_desw"] = float(cv[0, 1] / cv[1, 1]); o["K1_sd_at_fixed_esw"] = float(np.sqrt(cv[0, 0] - cv[0, 1] ** 2 / cv[1, 1]))
    # exact solution at the nominal ephemeris and its sampling distribution (parametric bootstrap of the three velocities)
    one = np.ones(1)
    g0, K0, h0 = exact_solution(cfg, tc_bary(np.array([TREF_NOM - BTJD0]), cfg), P_NOM * one, lc["adopted"]["occultation"]["ecosw"]["value"] * one, V_RV[None, :])
    rng = np.random.default_rng(SEED2 + 151)
    nb = 200000
    d = prep("a_free", rng, cfg, n=nb)
    v = V_RV[None, :] + cfg.s_rv[None, :] * rng.normal(size=(nb, 3))
    gb, Kb, hb = exact_solution(cfg, d["Tc"], d["P"], d["ecw"], v)
    eb = np.hypot(d["ecw"], hb); u = np.ones(nb)
    o["exact"] = dict(gamma=float(g0[0]), K1=float(K0[0]), esw=float(h0[0]),
                      fm=float(mass_function(K0[0], P_NOM, abs(h0[0]))), a1sini=float(K0[0] * P_NOM * np.sqrt(1 - h0[0] ** 2) / KAPPA),
                      bootstrap=dict(K1=P3(Kb, u), gamma=P3(gb, u), esw=P3(hb, u), e_95=float(np.percentile(eb, 95)),
                                     note="exact solution of perturbed velocities and TESS draws; sampling distribution, cross-check of the posterior"))
    print("[item1 %s] K1 %s  gamma %s  esw %s  e95 %.4f  f(M) %s  a1sini %s  ESS %.0f" % (vel, fmt(o["K1"], 3), fmt(o["gamma"], 3), fmt(o["esw"]), o["e_95"], fmt(o["fm"], 5), fmt(o["a1sini"], 5), o["ess"]))
    print("          exact: K1 %.3f gamma %.3f esw %.4f | bootstrap K1 %s esw %s e95 %.4f | corr(K1,esw) %.2f dK1/desw %.2f" %
          (K0[0], g0[0], h0[0], fmt(o["exact"]["bootstrap"]["K1"], 3), fmt(o["exact"]["bootstrap"]["esw"]), o["exact"]["bootstrap"]["e_95"], o["corr_K1_esw"], o["dK1_desw"]))
    return o, D


def item2(vel):
    """circular orbit, free conjunction time: RV = gamma - K1 sin(2 pi (tau - T_conj)/P); linear in (gamma, A, B)"""
    cfg = Cfg("PH_" + vel, vel=vel)
    rng = np.random.default_rng(SEED2 + 152)
    n = 400000
    d = prep("a_free", rng, cfg, n=n)
    t = t_rv(cfg)

    def solve(Tc, P, v):
        ph = 2 * np.pi * (t[None, :] - Tc[:, None]) / P[:, None]
        M = np.stack([np.ones_like(ph), np.cos(ph), np.sin(ph)], axis=2)
        x = np.linalg.solve(M, v[:, :, None])[:, :, 0]
        g, A, B = x[:, 0], x[:, 1], x[:, 2]            # A = K sin(delta), B = -K cos(delta)
        return g, np.hypot(A, B), np.arctan2(A, -B) * P / (2 * np.pi)
    g0, K0, dt0 = solve(tc_bary(np.array([TREF_NOM - BTJD0]), cfg), np.array([P_NOM]), V_RV[None, :])
    v = V_RV[None, :] + cfg.s_rv[None, :] * rng.normal(size=(n, 3))
    g, K, dt = solve(d["Tc"], d["P"], v)
    g2, K2, dt2 = solve(np.full(n, tc_bary(TREF_NOM - BTJD0, cfg)), np.full(n, P_NOM), v)          # velocity errors only
    g3, K3, dt3 = solve(d["Tc"], d["P"], np.repeat(V_RV[None, :], n, 0))                           # ephemeris only
    u = np.ones(n)
    o = dict(definition="time at which the companion is in front according to the velocities (circular orbit, P from TESS) minus the conjunction time of the TESS mid-pulse ephemeris; negative = before mid-pulse",
             dt_d=float(dt0[0]), dt=P3(dt, u), dt_sd=float(np.std(dt)), dt_sd_velocities_only=float(np.std(dt2)), dt_sd_ephemeris_only=float(np.std(dt3)),
             dt_hours=float(dt0[0] * 24), dt_sd_hours=float(np.std(dt) * 24), dt_phase=float(dt0[0] / P_NOM), dt_phase_sd=float(np.std(dt) / P_NOM),
             K1_circ=float(K0[0]), K1_circ_sd=float(np.std(K)), gamma_circ=float(g0[0]), gamma_circ_sd=float(np.std(g)),
             opposite_orientation_sigma=float((P_NOM / 2 - abs(dt0[0])) / np.std(dt)),
             note="3 data, 3 parameters: exact solution; error = scatter of the solution over perturbed velocities and TESS ephemeris draws")
    print("[item2 %s] dt = %+.4f +- %.4f d (%.2f +- %.2f h; velocities only %.4f, ephemeris only %.4f)  K1(circ, free phase) %.3f +- %.3f  opposite orientation %.0f sigma" %
          (vel, o["dt_d"], o["dt_sd"], o["dt_hours"], o["dt_sd_hours"], o["dt_sd_velocities_only"], o["dt_sd_ephemeris_only"], o["K1_circ"], o["K1_circ_sd"], o["opposite_orientation_sigma"]))
    return o


# ============================================================================================================= item 7
def gaia_test(C, w, sign=-1.0, with_gamma=True, with_dw=False, scale=1.0, drop=()):
    """chi2 of the Gaia NSS elements against a Gaia-free posterior, covariance of the difference = Gaia + posterior (+ zero points)"""
    names = ["plx", "a0_mas", "cosi"] + (["dw"] if with_dw else []) + ["a1sini"] + (["gam"] if with_gamma else []) + ["P", "ecw", "esw", "lam0"]
    names = [n for n in names if n not in drop]
    idx = [YLAB.index(n) for n in names]
    N = len(w); a0au = C["a1"] * (1 - C["dph"]); z = np.zeros(N)
    pred = dict(plx=z, a0_mas=a0au * y0[0], cosi=sign * C["abscosi"], dw=z, a1sini=C["a1sini"], gam=C["gamF"], P=C["P"], ecw=C["ecw"], esw=C["esw"], lam0=C["lam0"])
    Y = np.column_stack([pred[n] for n in names]); wn = w / w.sum()
    mu = wn @ Y; Yc = Y - mu; Cp = (Yc * wn[:, None]).T @ Yc
    Ct = COVY[np.ix_(idx, idx)] * scale ** 2 + Cp
    if "gam" in names:
        k = names.index("gam"); Ct[k, k] += ZP_ABS ** 2 + ZP_INSTR ** 2
    r0 = y0[idx] - mu; r0[0] = 0.0
    dv = np.zeros(len(names)); dv[0] = 1.0; dv[1] = float(wn @ a0au)
    W = np.linalg.inv(Ct)
    chi2 = float(r0 @ W @ r0 - (dv @ W @ r0) ** 2 / (dv @ W @ dv))
    dof = len(names) - 1
    pulls = {n: float(r0[i] / np.sqrt(Ct[i, i])) for i, n in enumerate(names) if n != "plx"}
    return dict(quantities=[n for n in names if n != "plx"], n_quantities=len(names) - 1, nuisance="parallax (free, profiled analytically)", dof=dof, chi2=chi2,
                p_value=float(st.chi2.sf(chi2, dof)), plx_hat=float(y0[0] + (dv @ W @ r0) / (dv @ W @ dv)), pulls_marginal=pulls,
                sd_gaia={n: float(np.sqrt(COVY[i, i]) * scale) for n, i in zip(names, idx) if n != "plx"},
                sd_posterior={n: float(np.sqrt(Cp[i, i])) for i, n in enumerate(names) if n != "plx"})


def item7(C0, D, f1, tag):
    w = C0["w"]
    o = dict(solution="C0 (combined, no Gaia): TESS light-curve chain + 3 FEROS velocities + M1 prior + R1 prior + white-dwarf M-R relation",
             gaia_goodness_of_fit=graw["extra"]["goodness_of_fit"])
    o["test_main"] = gaia_test(C0, w)                                # 8 quantities, parallax free
    o["test_other_sign"] = gaia_test(C0, w, sign=+1.0)
    o["test_no_gamma"] = gaia_test(C0, w, with_gamma=False)
    o["test_with_dw"] = gaia_test(C0, w, with_dw=True)
    o["test_no_gamma_with_dw"] = gaia_test(C0, w, with_gamma=False, with_dw=True)
    o["test_gaia_cov_x1p5"] = gaia_test(C0, w, scale=1.5)
    o["test_no_cosi"] = gaia_test(C0, w, drop=("cosi",))
    # posterior check as in the draft: Gaia chi2 (Gaia covariance only; a0, cos i, dw, a1 sin i, P, e cos w, e sin w, lam0; parallax free) at each Gaia-free sample
    cm = gaia_like(C0["a1"], -C0["abscosi"], C0["a1sini"], C0["P"], C0["ecw"], C0["esw"], C0["lam0"], C0["dph"])[1]
    cp = gaia_like(C0["a1"], +C0["abscosi"], C0["a1sini"], C0["P"], C0["ecw"], C0["esw"], C0["lam0"], C0["dph"])[1]
    o["chi2_at_samples_gaia_cov_only"] = dict(median_i_gt_90=float(wq(cm, w, (0.5,))[0]), median_i_lt_90=float(wq(cp, w, (0.5,))[0]), mean_i_gt_90=float(np.average(cm, weights=w)), dof=8,
                                             p_value_of_median=float(st.chi2.sf(wq(cm, w, (0.5,))[0], 8)),
                                             note="same statistic as the draft's 8.6, now on the Gaia-free posterior; ignores the uncertainty of the posterior, so not a proper test")
    # per-quantity table
    T = []
    def add(name, g, eg, v, ev, extra=0.0, note=""):
        T.append(dict(quantity=name, gaia=float(g), gaia_err=float(eg), this_work=float(v), this_work_err=float(ev), extra_err=float(extra),
                      delta_over_sigma=float((g - v) / np.sqrt(eg ** 2 + ev ** 2 + extra ** 2)), note=note))
    wd = D["w"]
    add("P [d]", y0[7], sy[7], *msd(C0["P"], w), note="TESS")
    add("K1 [km/s]", K1G, EK1G, *f1["K1_mean_sd"], note="FEROS + TESS ephemeris (item 1); Gaia K1 by the delta method from a1 sin i, P, e")
    add("gamma [km/s]", y0[6], sy[6], *f1["gamma_mean_sd"], extra=float(np.hypot(ZP_ABS, ZP_INSTR)), note="zero points: 0.2 km/s FEROS absolute (template scale), 0.3 km/s FEROS minus Gaia RVS scale")
    add("e cos w", y0[8], sy[8], *msd(D["ecw"], wd), note="TESS occultation timing")
    add("e sin w", y0[9], sy[9], *f1["esw_mean_sd"], note="FEROS + TESS ephemeris (item 1)")
    a1c = C0["a1"] * (1 - C0["dph"])
    add("a0 [au] vs a1 sin i (1 - dphot)/sin i", A0AU, EA0AU, *msd(a1c, w), note="photocentre correction dphot = 1.3 D (1+q)/q = %.5f" % np.average(C0["dph"], weights=w))
    m, s = msd(C0["abscosi"], w)
    add("cos i (branch i > 90 deg)", y0[2], sy[2], -m, s, note="|cos i| = b/(a/R1) from C0; the other branch: %.2f sigma" % ((y0[2] - m) / np.hypot(sy[2], s)))
    add("lambda0 = phase at J2016.0 [rad]", y0[10], sy[10], *msd(C0["lam0"], w), note="TESS ephemeris extrapolated to J2016.0")
    o["per_quantity"] = T
    dv = np.array([y0[8] - msd(D["ecw"], wd)[0], y0[9] - f1["esw_mean_sd"][0]])
    Ce = COVY[np.ix_([8, 9], [8, 9])] + np.diag([msd(D["ecw"], wd)[1] ** 2, f1["esw_mean_sd"][1] ** 2])
    c2e = float(dv @ np.linalg.solve(Ce, dv)); o["eccentricity_vector_2d"] = dict(chi2=c2e, dof=2, p_value=float(st.chi2.sf(c2e, 2)))
    af, ea = f1["a1sini_mean_sd"]
    rat = A0AU / af; er = float(np.hypot(EA0AU / A0AU, ea / af) * rat)
    o["a0_over_a1sini"] = dict(value=float(rat), err=er, expected=float(1 - np.average(C0["dph"], weights=w)),
                               companion_G_flux_fraction_95_upper=float(max(0.0, 1 - (rat - 1.645 * er))))
    t = o["test_main"]
    print("[item7 %s] chi2 = %.2f for %d quantities (%s), dof %d, p = %.3f | other sign %.2f | no gamma %.2f/%d p %.3f | with dw %.2f/%d p %.3f | Gaia cov x1.5: %.2f p %.3f | at-samples median %.2f" %
          (tag, t["chi2"], t["n_quantities"], ",".join(t["quantities"]), t["dof"], t["p_value"], o["test_other_sign"]["chi2"], o["test_no_gamma"]["chi2"], o["test_no_gamma"]["dof"],
           o["test_no_gamma"]["p_value"], o["test_with_dw"]["chi2"], o["test_with_dw"]["dof"], o["test_with_dw"]["p_value"], o["test_gaia_cov_x1p5"]["chi2"], o["test_gaia_cov_x1p5"]["p_value"],
           o["chi2_at_samples_gaia_cov_only"]["median_i_gt_90"]))
    for r in T:
        print("     %-40s Gaia %.5f +- %.5f | this work %.5f +- %.5f | %+.2f sigma" % (r["quantity"], r["gaia"], r["gaia_err"], r["this_work"], r["this_work_err"], r["delta_over_sigma"]))
    print("     e-vector 2-D chi2 %.2f p %.3f | a0/a1sini = %.4f +- %.4f (expected %.4f), G-flux limit %.4f" % (c2e, o["eccentricity_vector_2d"]["p_value"], rat, er, o["a0_over_a1sini"]["expected"], o["a0_over_a1sini"]["companion_G_flux_fraction_95_upper"]))
    return o


# ======================================================================================================= lens helpers
def lens_block(cfg, D, esw_t, chain_name, seed, tag, photometric=False):
    L = run_lens(cfg, chain_name, seed=seed, esw_target=None if photometric else esw_t, seed0=SEED2)
    rng = np.random.default_rng(SEED2 + 199)
    j = rng.choice(len(D["w"]), len(L["w"]), p=D["w"] / D["w"].sum())
    m2d = m2_from_fm_m1(D["fm"][j], L["M1"], 1.0)
    ratio = L["ML"] / m2d; w = L["w"]; ok = w > 0
    o = dict(chain=chain_name, esw=("photometric (flat prior, light curve only)" if photometric else "N(%.4f, %.4f) from item 1" % esw_t),
             ML=P3(L["ML"], w), ML_95=[float(v) for v in wq(L["ML"], w, (0.025, 0.975))], ratio=P3(ratio, w), ratio_95=[float(v) for v in wq(ratio, w, (0.025, 0.975))],
             ratio_ln_mean_sd=msd(np.log(ratio[ok]), w[ok]), M1=P3(L["M1"], w), R1=P3(L["R1"], w), K_ppm=P3(L["K"], w, 1e6), aR=P3(L["aR"], w), b=P3(L["b"], w), esw_post=P3(L["esw"], w),
             rwd=P3(L["rwd"], w), a=P3(L["a"], w), RE=P3(L["RE"], w), ess=ess(w), mc_se_ML=block_se(L["ML"], w), max_weight_fraction=float(w.max() / w.sum()), frac_outside_grid=L["frac_outside"])
    o["ratio_budget"] = log_budget(ratio[ok], [L["K"][ok], L["R1"][ok], L["M1"][ok], D["fm"][j][ok]], ["pulse amplitude K", "R1", "M1", "f(M)"], w[ok])
    o["ML_budget_fixed_K"] = log_budget(L["ML"][ok], [L["K"][ok], L["R1"][ok], L["M1"][ok]], ["K", "R1", "M1"], w[ok])
    o["ML_budget_total"] = log_budget(L["ML"][ok], [L["R1"][ok], L["M1"][ok]], ["R1 (K and b free to respond)", "M1"], w[ok])
    o["K_budget"] = log_budget(L["K"][ok], [L["R1"][ok], L["M1"][ok]], ["R1", "M1"], w[ok])
    print("[%s %s] M_lens %s  ratio %s (ln sd %.4f)  b %s  K %s  a/R1 %s  ESS %.0f maxw %.1e | budget K %.3f(%.4f) R1 %.3f(%.4f) M1 %.3f(%.4f) fM %.3f(%.4f) tot %.4f | dlnML/dlnR1 total %.3f, fixed K %.3f" %
          (tag, cfg.name, fmt(o["ML"]), fmt(o["ratio"]), o["ratio_ln_mean_sd"][1], fmt(o["b"], 3), fmt(o["K_ppm"], 0), fmt(o["aR"], 2), o["ess"], o["max_weight_fraction"],
           *[x for pair in zip(o["ratio_budget"]["exponent"], o["ratio_budget"]["contribution_sd"]) for x in pair], o["ratio_budget"]["total_sd_ln"],
           o["ML_budget_total"]["exponent"][0], o["ML_budget_fixed_K"]["exponent"][1]))
    return o, L


def free_block(cfg, chain_name, seed, tag):
    F = run_free(cfg, chain_name, seed=seed, use_gaia=False, seed0=SEED2)
    pos = F["rw2"] > 0
    p0 = float(np.average(F["rw2"] <= 0, weights=F["w_r"]))
    Kp = (F["twoRE2"] - F["rmr"] ** 2) / F["R1"] ** 2
    o = dict(chain=chain_name, s=P3(F["s"], F["w_s"]), s_95=[float(v) for v in wq(F["s"], F["w_s"], (0.025, 0.975))], s_mean_sd=msd(F["s"], F["w_s"]),
             rw2=P3(F["rw2"], F["w_r"]), rw2_mean_sd=msd(F["rw2"], F["w_r"]), R_WD_from_amplitude=P3(np.sqrt(F["rw2"][pos]), F["w_r"][pos]),
             R_WD_95_upper=float(wq(np.sqrt(np.clip(F["rw2"], 0, None)), F["w_r"], (0.95,))[0]), R_MR=P3(F["rmr"], F["w0"]),
             P_rw2_le_0=p0, finite_disc_sigma=sig1(p0), M2=P3(F["M2"], F["w0"]), M1=P3(F["M1"], F["w0"]),
             K_measured_ppm=P3(F["K"], F["w0"], 1e6), K_predicted_ppm=P3(Kp, F["w0"], 1e6), b=P3(F["b"], F["w0"]), aR=P3(F["aR"], F["w0"]),
             ess_s=ess(F["w_s"]), ess_r=ess(F["w_r"]), mc_se_s=block_se(F["s"], F["w_s"]))
    ok = F["w_s"] > 0
    o["s_budget"] = log_budget(F["s"][ok], [F["K"][ok], F["R1"][ok], F["M1"][ok], F["K1"][ok], F["rmr"][ok]], ["K (pulse amplitude incl. b and systematics)", "R1", "M1", "K1", "R_WD (M-R)"], F["w_s"][ok])
    print("[%s %s] s %s  R_WD(amp) %s (M-R %.5f)  P(R^2<=0) %.4f = %.2f sigma  K meas %s pred %s  ESS %.0f | s budget %s tot %.4f" %
          (tag, cfg.name, fmt(o["s"]), fmt(o["R_WD_from_amplitude"], 5), o["R_MR"]["value"], p0, o["finite_disc_sigma"], fmt(o["K_measured_ppm"], 0), fmt(o["K_predicted_ppm"], 0), o["ess_s"],
           [(n.split()[0], round(b_, 3), round(c_, 4)) for n, b_, c_ in zip(o["s_budget"]["names"], o["s_budget"]["exponent"], o["s_budget"]["contribution_sd"])], o["s_budget"]["total_sd_ln"]))
    return o, F


CKEYS = ["M1", "M2", "R1", "K1", "fm", "a1sini", "esw", "a", "aR", "b", "RE", "RE_R1", "Tch", "rwd", "teff", "age", "gamF", "P"]


def comb_block(cfg, chain_name, seed, use_gaia, use_m1, tag):
    C = run_comb(cfg, chain_name, seed=seed, use_gaia=use_gaia, use_m1=use_m1, seed0=SEED2)
    w = C["w"]
    o = {k: P3(C[k], w) for k in CKEYS}
    incf = 90 + np.abs(C["inc"] - 90)
    o.update(K_ppm=P3(C["K"], w, 1e6), peak_ppm=P3(C["peak"], w, 1e6), ecw_1e4=P3(C["ecw"], w, 1e4), e_95=float(wq(C["e"], w, (0.95,))[0]), i_deg=P3(incf, w),
             i_mirror_deg=float(180 - stat(incf, w)["value"]), abscosi=P3(C["abscosi"], w), a_Rsun=P3(C["a"] * AU_RSUN, w), one_minus_sini=float(np.average(1 - np.sqrt(1 - C["abscosi"] ** 2), weights=w)),
             T_conj_ref_bjd=dict(value=float(2459443.0 + stat(C["Tref"] + BTJD0 - 2459443.0, w)["value"]), minus=stat(C["Tref"], w)["minus"], plus=stat(C["Tref"], w)["plus"]),
             logg1=P3(np.log10(GM_SUN * C["M1"] / (C["R1"] * RSUN) ** 2 * 100), w), F_wd_over_F1_ppm=P3(C["D"] / (1 - C["D"]) * 1e6, w),
             ess=ess(w), max_weight_fraction=float(w.max() / w.sum()), mc_se={k: block_se(C[k], w) for k in ["M2", "M1", "b", "K"]}, frac_outside_grid=C["frac_outside"],
             chain=chain_name, uses_gaia=use_gaia, uses_M1_prior=use_m1)
    if use_gaia:
        o["P_i_gt_90"] = float(np.average(C["cosi"] < 0, weights=w)); o["chi2G_median"] = float(wq(C["chi2G"], w, (0.5,))[0]); o["plx"] = P3(C["plx"], w)
    print("[%s %s] M2 %s  M1 %s  R1 %s  K1 %s  a %s  a/R1 %s  b %s  i %s  R_E %s  K %s  esw %s  ESS %.0f maxw %.1e" %
          (tag, cfg.name, fmt(o["M2"]), fmt(o["M1"]), fmt(o["R1"]), fmt(o["K1"], 3), fmt(o["a"]), fmt(o["aR"], 2), fmt(o["b"], 3), fmt(o["i_deg"], 3), fmt(o["RE"], 5), fmt(o["K_ppm"], 0), fmt(o["esw"]), o["ess"], o["max_weight_fraction"]))
    return o, C


# =========================================================================================================== main loop
RES["item1"] = {}; RES["item2"] = {}; DYN = {}
for vel in ("A", "C", "B"):
    RES["item1"][vel], DYN[vel] = item1(vel)
    RES["item2"][vel] = item2(vel)
print("Gaia: K1 %.3f +- %.3f  a0 %.5f +- %.5f au   (%.0f s)" % (K1G, EK1G, A0AU, EA0AU, time.time() - T00))
RES["meta"]["gaia_K1"] = [K1G, EK1G]; RES["meta"]["gaia_a0_au"] = [A0AU, EA0AU]

RES["configs"] = {}
SAVE = {}
for vel in ("C",):
    f1 = RES["item1"][vel]; esw_t = tuple(f1["esw_mean_sd"])
    for m1tag, m1sd in (("formal", M1_S), ("broad", M1_S_BROAD)):
        cfg = Cfg("%s_%s" % (vel, m1tag), vel=vel, m1=(M1_0, m1sd)); R = dict(config=cfg.describe())
        # ---- item 3
        D = run_dyn(cfg, seed=101, n=600000, use_gaia=False, flat="K1", esw_prop=(0.001, 0.030), seed0=SEED2); w = D["w"]
        m2s = stat(D["M2"], w); wn = w / w.sum(); mm1 = wn @ D["M1"]; mm2 = wn @ D["M2"]
        slope = float((wn * (D["M1"] - mm1) * (D["M2"] - mm2)).sum() / (wn * (D["M1"] - mm1) ** 2).sum())
        fmed = f1["fm"]["value"]
        R["item3"] = dict(M_dyn=m2s, M_dyn_mean_sd=msd(D["M2"], w), M_dyn_95=[float(v) for v in wq(D["M2"], w, (0.025, 0.975))],
                          dMdyn_dM1_analytic=float(2 * m2s["value"] / (3 * cfg.m1[0] + m2s["value"])), dMdyn_dM1_regression=slope,
                          dlnMdyn_dlnK1=float(3 / (3 - 2 * m2s["value"] / (cfg.m1[0] + m2s["value"]))),
                          M_dyn_sd_from_M1_only=float(np.std(m2_from_fm_m1(fmed, np.random.default_rng(SEED2 + 160).normal(cfg.m1[0], cfg.m1[1], 200000), 1.0))),
                          M_dyn_sd_from_fM_only=float(msd(m2_from_fm_m1(D["fm"], cfg.m1[0], 1.0), w)[1]),
                          M_dyn_for_fixed_M1={"%.3f" % m: float(m2_from_fm_m1(fmed, m, 1.0)) for m in (0.987, 0.9966, 1.013, 1.039, 1.045)},
                          a_au=stat(D["a"], w), inputs="FEROS + TESS ephemeris (item 1) + M1 prior; sin i = 1 (|cos i| uniform in 0-0.0099)", ess=ess(w))
        rngk = np.random.default_rng(SEED2 + 161)
        R1k = rngk.normal(cfg.r1[0], cfg.r1[1], len(w))
        R["aR_kepler"] = dict(a_over_R1=stat(D["a"] * AU_RSUN / R1k, w), a_au=stat(D["a"], w), a_Rsun=stat(D["a"] * AU_RSUN, w),
                              inputs="Kepler III with M1 prior and M2 from f(M) (FEROS + TESS), R1 prior; no lens-mass assumption, no light-curve shape")
        print("[item3 %s] M_dyn %s  dM/dM1 %.4f (regr %.4f)  sd parts: M1 %.4f f(M) %.4f | a/R1 (Kepler) %s  a %s" %
              (cfg.name, fmt(m2s), R["item3"]["dMdyn_dM1_analytic"], slope, R["item3"]["M_dyn_sd_from_M1_only"], R["item3"]["M_dyn_sd_from_fM_only"], fmt(R["aR_kepler"]["a_over_R1"], 2), fmt(R["aR_kepler"]["a_au"])))
        # ---- item 4
        R["item4"] = {}
        R["item4"]["lens_esw_feros"], L = lens_block(cfg, D, esw_t, CH, 102, "lens c")
        R["item4"]["lens_esw_photometric"], Lp = lens_block(cfg, D, esw_t, "b_aRprior", 103, "lens phot", photometric=True)
        R["item4"]["lens_esw_feros_chain_d"], _ = lens_block(cfg, D, esw_t, "d_aR_rvk", 104, "lens d (check)")
        R["item4"]["free"], F = free_block(cfg, CH, 105, "free c")
        # ---- item 5 (independent of the M1 prior; computed for each configuration with the same seed)
        R["item5"], NS = comb_block(cfg, CH, 106, False, False, "nostar0")
        R["item5"]["inputs"] = "TESS light-curve chain (pulse amplitude, chord), mass function from FEROS + TESS, R1, white-dwarf M-R relation; no M1 prior, no Gaia orbit"
        # ---- item 6
        R["item6"] = {}
        R["item6"]["C0_no_gaia"], C0 = comb_block(cfg, CH, 107, False, True, "C0")
        R["item6"]["C1_with_gaia"], C1 = comb_block(cfg, CH, 108, True, True, "C1")
        R["item6"]["C0_no_gaia"]["data_and_priors"] = "TESS light-curve chain c_aR_gaiak with its a/R1 and e sin w priors divided out (flat priors in K, b->cos i, e cos w, e sin w, P, T_ref, depth; Claret limb darkening) + light-curve systematics kernels; 3 FEROS velocities (free zero point, flat K1); M1 prior; R1 prior; lens mass = M2; R_WD from the thick-H Montreal M-R relation at the Teff from the occultation depth and the Gaia parallax. No Gaia orbital element."
        R["item6"]["C1_with_gaia"]["data_and_priors"] = "C0 plus the Gaia DR3 NSS AstroSpectroSB1 likelihood (a0, cos i, omega_astro - omega_spec, a1 sin i, P, e cos w, e sin w, lambda0; full covariance; parallax profiled; Omega and gamma dropped; both signs of cos i)."
        if vel == "A" and m1tag == "formal":
            R["item6"]["C0_chain_d_check"], _ = comb_block(cfg, "d_aR_rvk", 109, False, True, "C0 chain d")
        # ---- item 7
        R["item7"] = item7(C0, D, f1, cfg.name)
        RES["configs"][cfg.name] = R
        SAVE[cfg.name] = dict(D=D, L=L, Lp=Lp, F=F, C0=C0, C1=C1, NS=NS)
        print("   (%.0f s)" % (time.time() - T00))

# ============================================================================================================= item 8
RES["item8"] = {}
for name in ("C_formal", "C_broad"):
    vel, m1tag = name.split("_"); m1sd = M1_S if m1tag == "formal" else M1_S_BROAD
    base = Cfg(name, vel=vel, m1=(M1_0, m1sd)); D = SAVE[name]["D"]; esw_t = tuple(RES["item1"][vel]["esw_mean_sd"])
    S = {}
    ref = RES["configs"][name]["item4"]["lens_esw_feros"]
    # (a) radius of the MIST model that supplies M1
    cR = Cfg(name + "_R1mist", vel=vel, m1=(M1_0, m1sd), r1=(0.934, 0.021))
    a1, _ = lens_block(cR, D, esw_t, CH, 102, "8a lens c R1=0.934")
    a2, _ = lens_block(cR, D, esw_t, "a_free", 110, "8a lens a_free R1=0.934")
    a3, _ = lens_block(cR, D, esw_t, "b_aRprior", 103, "8a lens phot R1=0.934", photometric=True)
    a4, _ = free_block(cR, CH, 105, "8a free R1=0.934")
    a5, _ = lens_block(base, D, esw_t, "a_free", 110, "8a lens a_free nominal R1 (check)")
    cRn = Cfg(name + "_R1mist_narrow", vel=vel, m1=(M1_0, m1sd), r1=(0.934, R1_S))
    a6, _ = lens_block(cRn, D, esw_t, CH, 102, "8a lens c R1=0.934 +- 0.014")
    S["R1_mist"] = dict(R1=[0.934, 0.021], lens_chain_c=a1, lens_chain_a_free=a2, lens_photometric_esw=a3, free=a4, nominal_R1_chain_a_free_check=a5, lens_chain_c_R1_0p934_pm_0p014=a6,
                        ML_shift_fraction=float(a1["ML"]["value"] / ref["ML"]["value"] - 1), ratio_nominal=ref["ratio"], ML_nominal=ref["ML"],
                        note="chains with the a/R1 prior N(101.24, 1.93) cover the shifted target a/R1 = 97.9 only in their wing (see ESS); the a_free chain (no a/R1 prior) is the cross-check")
    # (b) total logarithmic dependence on R1: finite differences with common random numbers
    fd = {}
    for f in (0.98, 1.02):
        cF = Cfg(name + "_R1x%.2f" % f, vel=vel, m1=(M1_0, m1sd), r1=(R1_0 * f, R1_S))
        fd[f], _ = lens_block(cF, D, esw_t, CH, 102, "8b lens c R1 x %.2f" % f)
    S["R1_exponent"] = dict(
        finite_difference_total=float(np.log(fd[1.02]["ML"]["value"] / fd[0.98]["ML"]["value"]) / np.log(1.02 / 0.98)),
        finite_difference_K=float(np.log(fd[1.02]["K_ppm"]["value"] / fd[0.98]["K_ppm"]["value"]) / np.log(1.02 / 0.98)),
        finite_difference_b=[fd[0.98]["b"]["value"], fd[1.02]["b"]["value"]],
        finite_difference_ratio=float(np.log(fd[1.02]["ratio"]["value"] / fd[0.98]["ratio"]["value"]) / np.log(1.02 / 0.98)),
        regression_total=ref["ML_budget_total"]["exponent"][0], regression_fixed_K=ref["ML_budget_fixed_K"]["exponent"][1], regression_K_exponent=ref["ML_budget_fixed_K"]["exponent"][0],
        regression_K_on_R1=ref["K_budget"]["exponent"][0], ratio_budget_R1_fixed_K=ref["ratio_budget"]["exponent"][1],
        ML_at_R1x0p98=fd[0.98]["ML"], ML_at_R1x1p02=fd[1.02]["ML"],
        note="total = shift of the centre of the R1 prior by +-2 per cent at fixed width, same random numbers; K and b respond through the chord duration and limb darkening")
    # (c) positive correlation of M1 and R1
    cC = Cfg(name + "_rho0p5", vel=vel, m1=(M1_0, m1sd), rho=0.5)
    c1, _ = lens_block(cC, D, esw_t, CH, 102, "8c lens c rho=0.5")
    c2, _ = free_block(cC, CH, 105, "8c free rho=0.5")
    c3, _ = comb_block(cC, CH, 107, False, True, "8c C0 rho=0.5")
    S["rho_0p5"] = dict(lens=c1, free=c2, C0=c3, ratio_nominal=ref["ratio"], ML_nominal=ref["ML"], s_nominal=RES["configs"][name]["item4"]["free"]["s"],
                        note="in the dynamical route M1 is drawn from its marginal, so M_dyn is unchanged; the correlation enters the lensing, FREE and combined routes through p(M1 | R1)")
    RES["item8"][name] = S
    print("[item8 %s] R1=0.934: M_lens %s ratio %s (a_free: %s, %s) shift %+.3f | exponent total FD %.3f regr %.3f, fixed K %.3f | rho=0.5: M_lens %s ratio %s s %s   (%.0f s)" %
          (name, fmt(a1["ML"]), fmt(a1["ratio"]), fmt(a2["ML"]), fmt(a2["ratio"]), S["R1_mist"]["ML_shift_fraction"], S["R1_exponent"]["finite_difference_total"], S["R1_exponent"]["regression_total"],
           S["R1_exponent"]["regression_fixed_K"], fmt(c1["ML"]), fmt(c1["ratio"]), fmt(c2["s"]), time.time() - T00))

json.dump(RES, open(os.path.join(V2DIR, "v02_results.json"), "w"), indent=1)
for name in ("C_formal", "C_broad"):
    S = SAVE[name]; arr = {}
    for tag, keys in (("D", ["w", "M1", "M2", "K1", "fm", "esw", "ecw", "a1sini", "a", "gamF", "P", "e"]), ("L", ["w", "ML", "M1", "R1", "K", "aR", "b", "esw", "rwd", "a"]),
                      ("F", ["w_s", "w_r", "w0", "s", "rw2", "rmr", "M1", "M2", "R1", "K"]),
                      ("C0", ["w", "M1", "M2", "R1", "K1", "fm", "K", "aR", "b", "esw", "ecw", "abscosi", "a", "RE", "rwd", "teff", "a1sini", "gamF", "lam0", "dph"]),
                      ("C1", ["w", "M1", "M2", "R1", "K1", "fm", "K", "aR", "b", "esw", "ecw", "cosi", "a", "RE", "rwd", "teff", "a1sini", "plx"])):
        for k in keys:
            arr["%s_%s" % (tag, k)] = S[tag][k].astype(np.float64 if k in ("w", "w_s", "w_r", "w0", "P") else np.float32)
    np.savez_compressed(os.path.join(V2DIR, "v02_samples_%s.npz" % name), **arr)
print("saved  (%.0f s)" % (time.time() - T00))

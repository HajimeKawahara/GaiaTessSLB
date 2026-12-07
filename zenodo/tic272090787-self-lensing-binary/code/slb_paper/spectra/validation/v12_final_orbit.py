"""Effect of the calibration systematic on the target's orbit: exact three-point solution (orbit3.py) with the period, the
conjunction time and e cos(omega) fixed by TESS, Monte-Carlo errors (fixed seeds), for several treatments of the velocities:
  A  velocities of the paper (own telluric zero-point correction of -0.073 / -0.050 km/s)
  B  night-level telluric correction from the three faint stars observed on each night (v10_binaries.py)
  C  no telluric correction
each with a per-epoch calibration systematic sigma_cal added in quadrature to epochs 1 and 2 (relative to the reference
epoch 3) or to all three epochs.   Output: out/final_orbit.json.     Run with python -I."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
import orbit3, frames as F
S = F.SPEC
rv = json.load(open(S + "/data/rv_final.json")); of = json.load(open(S + "/data/orbit_fit.json")); bn = json.load(open(F.OUT + "/binaries.json")); st = json.load(open(F.OUT + "/standards.json"))
t = np.array([e["bjd_tdb_mid"] for e in rv["epochs"]])
T0, ET0, P, EP = 2457000.0 + 1488.7630, 0.0057, 79.60280, 0.00037           # TESS pulse ephemeris (../common.py)
K_TESS, EK_TESS = 0.0005, 0.0003                                            # e cos(omega) from the occultation timing
JIT = 0.05; S_REF = rv["nominal"]["rv3_sem"]
M1, EM1 = 0.997, 0.039                                                      # MIST primary mass used in the joint solution
y_A = np.array([e["rv_bary"] for e in rv["epochs"]]); y_C = np.array([e["rv_bary_no_telluric_corr"] for e in rv["epochs"]])
seg = np.array([max(rv["nominal"]["d1"]["e_wmean"], rv["nominal"]["d1"]["boot"]), max(rv["nominal"]["d2"]["e_wmean"], rv["nominal"]["d2"]["boot"]), 0.0])
tc_err_A = np.array([rv["epochs"][0]["telluric_corr_err"], rv["epochs"][1]["telluric_corr_err"], 0.0])
tn = bn["telluric_night_offsets_faint_stars"]
corr_B = np.array([tn["night1_wmean"]["wmean"], tn["night2_wmean"]["wmean"], 0.0]); tc_err_B = np.array([tn["night1_wmean"]["err"], tn["night2_wmean"]["err"], 0.0])
y_B = y_C - corr_B
def cov(seg_e, tc_e, scal, all_three=False):
    d = seg_e**2 + tc_e**2 + JIT**2 + (scal**2 if all_three else np.array([scal**2, scal**2, 0.0]))
    return np.diag(d) + S_REF**2*np.ones((3, 3))
def fm_of(K, h, k=K_TESS, P_=P): return 1.036149e-7*K**3*P_*(1 - (h*h + k*k))**1.5
def m2_of(fm, m1):
    return brentq(lambda m2: m2**3/(m1 + m2)**2 - fm, 0.05, 5.0)
def run(name, y, C, seed=11, n=100000):
    ex = orbit3.solve3(t, y, T0, P, K_TESS)
    Sm, kk, frac_ok = orbit3.mc_vec(t, y, C, T0, ET0, P, EP, K_TESS, EK_TESS, n=n, seed=seed); sm = orbit3.summary(Sm)
    K, h = Sm[:, 1], Sm[:, 2]; rng = np.random.default_rng(seed + 1)
    e = np.hypot(kk, h)
    fm = 1.036149e-7*K**3*P*(1 - e**2)**1.5; a1 = K*P*86400*np.sqrt(1 - e**2)/(2*np.pi*1.495978707e8)
    m1 = M1 + EM1*rng.standard_normal(len(K)); idx = rng.choice(len(K), 10000, replace=False)
    m2 = np.array([m2_of(fm[i], m1[i]) for i in idx]); m2_fixed = np.array([m2_of(fm[i], M1) for i in idx])
    q = lambda v: [float(x) for x in np.percentile(v, [15.865, 50, 84.135])]
    res = dict(name=name, rv=y.tolist(), sigma_rel=np.sqrt(np.diag(C) - S_REF**2).tolist(), exact=dict(gamma=float(ex[0]), K1=float(ex[1]), esinw=float(ex[2])),
               K1=sm["K1_mean"], K1_err=sm["K1_sd"], K1_q=sm["K1"], esinw=sm["esinw_mean"], esinw_err=sm["esinw_sd"], esinw_q=sm["esinw"], gamma=float(np.mean(Sm[:, 0])), gamma_err_stat=sm["gamma_sd"],
               corr_K_esinw=sm["corr_K_h"], e_upper_95=float(np.percentile(e, 95)), e_upper_99=float(np.percentile(e, 99)),
               fm=float(fm.mean()), fm_err=float(fm.std(ddof=1)), a1sini_au=float(a1.mean()), a1sini_err=float(a1.std(ddof=1)),
               M2=float(np.mean(m2)), M2_err=float(np.std(m2, ddof=1)), M2_q=q(m2), M2_err_from_K_only=float(np.std(m2_fixed, ddof=1)), K_over_sigma=float(sm["K1_mean"]/sm["K1_sd"]), n_mc=int(len(Sm)))
    print(f"{name:58s} RV {np.round(y, 3)} sig_rel {np.round(res['sigma_rel'], 3)} | K1 = {res['K1']:.3f} +- {res['K1_err']:.3f}  e sin w = {res['esinw']:+.4f} +- {res['esinw_err']:.4f}  e < {res['e_upper_95']:.4f} (95%)  f(M) = {res['fm']:.5f} +- {res['fm_err']:.5f}  a1 sin i = {res['a1sini_au']:.5f} +- {res['a1sini_err']:.5f}  M2 = {res['M2']:.4f} +- {res['M2_err']:.4f} (K only: {res['M2_err_from_K_only']:.4f})  K/sigma = {res['K_over_sigma']:.0f}", flush=True)
    return res
out = dict(inputs=dict(t_bjd=t.tolist(), T0=T0, eT0=ET0, P=P, eP=EP, ecosw=K_TESS, e_ecosw=EK_TESS, jitter=JIT, rv3_sem=S_REF, seg_err=seg.tolist(), M1=[M1, EM1],
                       telluric_corr_paper=[-rv["epochs"][0]["telluric_corr"]*-1, -rv["epochs"][1]["telluric_corr"]*-1], telluric_corr_night_level=(-corr_B[:2]).tolist()), variants={})
# check of the vectorised solver against the scalar root finder on 300 draws
_r = np.random.default_rng(5); _Y = _r.multivariate_normal(y_A, np.array(of["inputs"]["cov_rel"]), 300)
_a, _ok = orbit3.solve3_vec(t, _Y, np.full(300, T0), np.full(300, P), np.full(300, K_TESS)); _b = np.array([orbit3.solve3(t, yy, T0, P, K_TESS) for yy in _Y])
out["solver_check_max_abs_diff"] = dict(gamma=float(np.max(np.abs(_a[:, 0] - _b[:, 0]))), K1=float(np.max(np.abs(_a[:, 1] - _b[:, 1]))), esinw=float(np.max(np.abs(_a[:, 2] - _b[:, 2]))), all_converged=bool(_ok.all()))
print("vectorised vs scalar exact solver, max |diff|:", out["solver_check_max_abs_diff"])
V = out["variants"]
V["A0_paper_baseline"] = run("A0 paper velocities, paper errors (baseline)", y_A, np.array(of["inputs"]["cov_rel"]))
for sc in (0.03, 0.04, 0.05):
    V[f"A_scal{sc:.2f}_all3"] = run(f"A  paper velocities + sigma_cal {sc:.2f} on all three epochs", y_A, cov(seg, tc_err_A, sc, True))
V["B_scal0.05_all3"] = run("B  night-level telluric corr. + sigma_cal 0.05 on all three", y_B, cov(seg, tc_err_B, 0.05, True))
for sc in (0.04, 0.05, 0.08, 0.10):
    V[f"A_scal{sc:.2f}_ep12"] = run(f"A  paper velocities + sigma_cal {sc:.2f} on epochs 1, 2", y_A, cov(seg, tc_err_A, sc))
V["B_scal0.05_ep12"] = run("B  night-level telluric corr. + sigma_cal 0.05 on 1, 2", y_B, cov(seg, tc_err_B, 0.05))
V["C_scal0.00"] = run("C  no telluric correction, no sigma_cal", y_C, cov(seg, 0*seg, 0.0))
V["C_scal0.04_ep12"] = run("C  no telluric correction + sigma_cal 0.04 on 1, 2", y_C, cov(seg, 0*seg, 0.04))
V["C_scal0.05_ep12"] = run("C  no telluric correction + sigma_cal 0.05 on 1, 2", y_C, cov(seg, 0*seg, 0.05))
V["C_scal0.05_all3"] = run("C  no telluric correction + sigma_cal 0.05 on all three", y_C, cov(seg, 0*seg, 0.05, True))
# envelope over treatments
ks = [V[k]["exact"]["K1"] for k in ("A_scal0.05_all3", "B_scal0.05_all3", "C_scal0.05_all3")]; hs = [V[k]["exact"]["esinw"] for k in ("A_scal0.05_all3", "B_scal0.05_all3", "C_scal0.05_all3")]
out["treatment_spread"] = dict(K1=[float(min(ks)), float(max(ks))], esinw=[float(min(hs)), float(max(hs))], K1_C_minus_A=float(ks[2] - ks[0]), esinw_C_minus_A=float(hs[2] - hs[0]), K1_B_minus_A=float(ks[1] - ks[0]), esinw_B_minus_A=float(hs[1] - hs[0]))
print("spread between treatments A, B, C (exact solutions): K1 %.3f..%.3f, e sin w %+.4f..%+.4f" % (min(ks), max(ks), min(hs), max(hs)))
# sensitivities
eps = 0.1; base = orbit3.solve3(t, y_A, T0, P, K_TESS); sens = {}
for i in range(3):
    yy = y_A.copy(); yy[i] += eps; r = orbit3.solve3(t, yy, T0, P, K_TESS); sens[f"epoch{i+1}"] = dict(dK1_dRV=float((r[1] - base[1])/eps), desinw_dRV=float((r[2] - base[2])/eps), dgamma_dRV=float((r[0] - base[0])/eps))
out["sensitivity_per_kms"] = sens; print("sensitivities d(K1, e sin w, gamma)/dRV_i:", {k: {a: round(b, 4) for a, b in v.items()} for k, v in sens.items()})
# ---------------- orientation and conjunction time with the adopted errors (A, sigma_cal 0.05 on epochs 1, 2)
C_ad = cov(seg, tc_err_A, 0.05, True); Ci = np.linalg.inv(C_ad)
ADOPT = "A_scal0.05_all3"
# opposite orientation (companion behind the star at the pulses): conjunction shifted by half a period; best fit with K1 >= 0 and |e sin w| <= 0.1
best = None
for h in np.linspace(-0.1, 0.1, 201):
    s = orbit3.shape(t, T0 + 0.5*P, K_TESS, h, P); A = np.stack([np.ones(3), s], axis=1)
    th = np.linalg.solve(A.T @ Ci @ A, A.T @ Ci @ y_A)
    if th[1] < 0:                                   # K1 >= 0 required: best is K1 = 0
        g = np.sum(Ci @ y_A)/np.sum(Ci); r = y_A - g; c2 = float(r @ Ci @ r); th = np.array([g, 0.0])
    else:
        r = y_A - A @ th; c2 = float(r @ Ci @ r)
    if best is None or c2 < best[0]: best = (c2, float(h), float(th[0]), float(th[1]))
ex_flip = None
sflip = orbit3.shape(t, T0 + 0.5*P, K_TESS, 0.0, P); Kflip = (y_A[0] - y_A[1])/(sflip[0] - sflip[1])
out["orientation"] = dict(K1_signed_over_sigma=V[ADOPT]["K_over_sigma"], opposite_best_chi2_K_nonneg=best[0], opposite_best=dict(esinw=best[1], gamma=best[2], K1=best[3]),
                          opposite_equivalent_sigma=float(np.sqrt(best[0])), K1_required_if_companion_behind=float(Kflip),
                          statement="with the companion behind the star at the pulses the three velocities would require K1 = %.1f km/s (negative); with K1 >= 0 the best fit has chi2 = %.0f" % (Kflip, best[0]))
print("orientation: K1/sigma = %.0f; opposite orientation needs K1 = %.2f km/s; best chi2 with K1 >= 0: %.0f (%.0f sigma)" % (V[ADOPT]["K_over_sigma"], Kflip, best[0], np.sqrt(best[0])))
def solve_dt(yv, h, k=K_TESS, P_=P, T0_=T0):
    def lin(dt):
        s = orbit3.shape(t, T0_ + dt, k, h, P_); K = (yv[0] - yv[1])/(s[0] - s[1]); g = yv[0] - K*s[0]
        return g, K, yv[2] - g - K*s[2]
    f = lambda dt: lin(dt)[2]
    try: dt = brentq(f, -3.0, 3.0, xtol=1e-8)
    except ValueError: return None
    g, K, _ = lin(dt); return dt, K, g
def mc_dt(yv, C, h_mean, h_sd, seed, n=100000):
    rng = np.random.default_rng(seed); Y = rng.multivariate_normal(yv, C, n); H = h_mean + h_sd*rng.standard_normal(n); KK = K_TESS + EK_TESS*rng.standard_normal(n)
    TT = T0 + ET0*rng.standard_normal(n); PP = P + EP*rng.standard_normal(n)
    R, ok = orbit3.solve_dt_vec(t, Y, TT, PP, KK, H)
    return R[ok]
ga = json.load(open(S + "/spec_results.json"))["orbit"]["gaia_alone"]
conj = {}
for name, hm, hs_, sd in (("esinw_fixed_0", 0.0, 0.0, 21), ("esinw_gaia_alone_prior", ga["prior_mean_K_gamma_ecosw_esinw"][3], ga["prior_sd"][3], 22), ("esinw_0_pm_0.01", 0.0, 0.01, 23)):
    for tag, Cx in (("paper_errors", np.array(of["inputs"]["cov_rel"])), ("with_sigma_cal_0.05_all3", C_ad)):
        R = mc_dt(y_A, Cx, hm, hs_, sd)
        conj[f"{name}|{tag}"] = dict(dt_d=float(R[:, 0].mean()), dt_err_d=float(R[:, 0].std(ddof=1)), dt_hours=float(R[:, 0].mean()*24), dt_err_hours=float(R[:, 0].std(ddof=1)*24), K1=float(R[:, 1].mean()), K1_err=float(R[:, 1].std(ddof=1)),
                                     dt_in_phase=float(R[:, 0].mean()/P), dt_err_phase=float(R[:, 0].std(ddof=1)/P), includes_tess_ephemeris_error=True)
        print(f"conjunction (companion in front) from the velocities minus TESS mid-pulse [{name}, {tag}]: dt = {R[:, 0].mean():+.3f} +- {R[:, 0].std(ddof=1):.3f} d ({R[:, 0].mean()*24:+.1f} +- {R[:, 0].std(ddof=1)*24:.1f} h); K1 = {R[:, 1].mean():.3f} +- {R[:, 1].std(ddof=1):.3f}", flush=True)
out["conjunction_time_vs_tess"] = conj
out["adopted"] = dict(variant=ADOPT, **{k: V[ADOPT][k] for k in ("K1", "K1_err", "esinw", "esinw_err", "e_upper_95", "fm", "fm_err", "a1sini_au", "a1sini_err", "M2", "M2_err", "M2_err_from_K_only", "gamma", "gamma_err_stat")},
                      treatment_half_spread=dict(K1=0.5*(max(ks) - min(ks)), esinw=0.5*(max(hs) - min(hs))),
                      sigma_cal_kms=0.05, applied_to="each of the three epochs, independent, in quadrature with segment scatter, telluric zero-point error and 0.05 km/s jitter")
out["standards_summary_used"] = {k: st["results"]["t5600p00"]["scatter_none"][k] for k in ("pooled_rms_about_star_means", "eps_rms", "night1_minus_night3", "max_abs_dev")}
json.dump(out, open(F.OUT + "/final_orbit.json", "w"), indent=1)

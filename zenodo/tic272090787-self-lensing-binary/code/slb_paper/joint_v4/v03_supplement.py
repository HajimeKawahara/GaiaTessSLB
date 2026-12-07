"""Supplementary runs to v02_solve.py.
 (1) route FREE (lens-mass scale s, R_WD from the amplitude) for R1 = 0.934 +- 0.021 with the photometry-only chain a_free:
     the chains that carry the a/R1 prior N(101.24, 1.93) reach the shifted a/R1 (97.9) only in their wing (ESS 80-270 in v02),
     so those v02 numbers are not usable; a_free has no a/R1 prior.  The nominal R1 is run as well to check a_free against chain c.
 (2) effect of the light-travel treatment on the FEROS + TESS solution (j02 convention against the full treatment).
 (3) Gaia chi-square against the FEROS + TESS solution alone for the dynamical subset (no light-curve geometry, no M1, no R1).
Run: python -I v03_supplement.py   -> v03_supplement.json, stdout
"""
import os, sys, json
import numpy as np
from scipy import stats as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v00_lib import *

OUT = {}


def fmt(s, d=4):
    return "%.*f -%.*f +%.*f" % (d, s["value"], d, s["minus"], d, s["plus"])


def free_summary(F):
    pos = F["rw2"] > 0; p0 = float(np.average(F["rw2"] <= 0, weights=F["w_r"]))
    Kp = (F["twoRE2"] - F["rmr"] ** 2) / F["R1"] ** 2
    return dict(s=stat(F["s"], F["w_s"]), s_95=[float(v) for v in wq(F["s"], F["w_s"], (0.025, 0.975))], rw2=stat(F["rw2"], F["w_r"]),
                R_WD_from_amplitude=stat(np.sqrt(F["rw2"][pos]), F["w_r"][pos]), R_WD_95_upper=float(wq(np.sqrt(np.clip(F["rw2"], 0, None)), F["w_r"], (0.95,))[0]),
                R_MR=stat(F["rmr"], F["w0"]), P_rw2_le_0=p0, finite_disc_sigma=sig1(p0), K_measured_ppm=stat(F["K"] * 1e6, F["w0"]), K_predicted_ppm=stat(Kp * 1e6, F["w0"]),
                M2=stat(F["M2"], F["w0"]), b=stat(F["b"], F["w0"]), aR=stat(F["aR"], F["w0"]), ess_s=ess(F["w_s"]), ess_r=ess(F["w_r"]), max_weight_fraction=float(F["w_s"].max() / F["w_s"].sum()))


OUT["free_a_free_chain"] = {}
for name, vel, m1sd in (("C_formal", "C", M1_S), ("C_broad", "C", M1_S_BROAD)):
    for tag, r1 in (("R1_nominal", (R1_0, R1_S)), ("R1_mist_0p934", (0.934, 0.021))):
        cfg = Cfg(name + "_" + tag, vel=vel, m1=(M1_0, m1sd), r1=r1)
        o = free_summary(run_free(cfg, "a_free", seed=120, use_gaia=False, seed0=SEED2))
        OUT["free_a_free_chain"][cfg.name] = o
        print("[free a_free %s] s %s  R_WD(amp) %s  (M-R %.5f)  P(R^2<=0) %.4f = %.2f sigma  K meas %s pred %s  b %s  a/R1 %s  ESS %.0f/%.0f maxw %.1e" %
              (cfg.name, fmt(o["s"]), fmt(o["R_WD_from_amplitude"], 5), o["R_MR"]["value"], o["P_rw2_le_0"], o["finite_disc_sigma"], fmt(o["K_measured_ppm"], 0), fmt(o["K_predicted_ppm"], 0),
               fmt(o["b"], 3), fmt(o["aR"], 2), o["ess_s"], o["ess_r"], o["max_weight_fraction"]))

# ---- (2) light-travel treatment
OUT["light_travel"] = {}
for ltt in ("j02", "full"):
    cfg = Cfg("A_" + ltt, vel="A", ltt=ltt)
    D = run_dyn(cfg, seed=101, n=600000, use_gaia=False, flat="K1", esw_prop=(0.001, 0.030), seed0=SEED2)
    OUT["light_travel"][ltt] = dict(K1=stat(D["K1"], D["w"]), esw=stat(D["esw"], D["w"]), gamma=stat(D["gamF"], D["w"]), M_dyn=stat(D["M2"], D["w"]))
    print("[light travel %s] K1 %s  esw %s  gamma %s  M_dyn %s" % (ltt, fmt(OUT["light_travel"][ltt]["K1"], 4), fmt(OUT["light_travel"][ltt]["esw"], 5), fmt(OUT["light_travel"][ltt]["gamma"], 4), fmt(OUT["light_travel"][ltt]["M_dyn"], 5)))
    if ltt == "full":
        D2 = run_dyn(cfg, seed=101, n=600000, use_gaia=False, flat="M2", esw_prop=(0.001, 0.030), seed0=SEED2)
        OUT["light_travel"]["full_flat_in_M2"] = dict(K1=stat(D2["K1"], D2["w"]), M_dyn=stat(D2["M2"], D2["w"]))
        print("[prior flat in M2 instead of K1] K1 %s  M_dyn %s" % (fmt(OUT["light_travel"]["full_flat_in_M2"]["K1"], 4), fmt(OUT["light_travel"]["full_flat_in_M2"]["M_dyn"], 5)))

# ---- (3) Gaia against FEROS + TESS only: a1 sin i, gamma, P, e cos w, e sin w, lambda0 (6 quantities, no nuisance parameter)
OUT["gaia_vs_feros_tess_only"] = {}
for vel in ("C",):
    cfg = Cfg("F1_" + vel, vel=vel)
    D = run_dyn(cfg, seed=101, n=600000, use_gaia=False, flat="K1", esw_prop=(0.001, 0.030), seed0=SEED2)
    w = D["w"] / D["w"].sum()
    for with_gamma in (True, False):
        names = ["a1sini"] + (["gam"] if with_gamma else []) + ["P", "ecw", "esw", "lam0"]
        idx = [YLAB.index(n) for n in names]
        Y = np.column_stack([dict(a1sini=D["a1sini"], gam=D["gamF"], P=D["P"], ecw=D["ecw"], esw=D["esw"], lam0=D["lam0"])[n] for n in names])
        mu = w @ Y; Yc = Y - mu; Cp = (Yc * w[:, None]).T @ Yc
        Ct = COVY[np.ix_(idx, idx)] + Cp
        if with_gamma:
            Ct[1, 1] += ZP_ABS ** 2 + ZP_INSTR ** 2
        r = y0[idx] - mu
        c2 = float(r @ np.linalg.solve(Ct, r))
        o = dict(quantities=names, dof=len(names), chi2=c2, p_value=float(st.chi2.sf(c2, len(names))), pulls={n: float(r[i] / np.sqrt(Ct[i, i])) for i, n in enumerate(names)})
        OUT["gaia_vs_feros_tess_only"]["%s_%s" % (vel, "with_gamma" if with_gamma else "no_gamma")] = o
        print("[Gaia vs FEROS+TESS only, %s] %s: chi2 %.2f / %d, p = %.3f  pulls %s" % (vel, ",".join(names), c2, len(names), o["p_value"], {k: round(v, 2) for k, v in o["pulls"].items()}))

json.dump(OUT, open(os.path.join(V2DIR, "v03_supplement.json"), "w"), indent=1)
print("saved")

"""Write the LaTeX macros that carry the numbers of the adopted solution into the Letter.
Sources: joint_v4/v02_results.json (item1/item2 key 'C', configuration C_broad; model B for the 0.10 km/s alternative),
star_wd/data/wd.json.  Output: v08_macros.tex (pasted between the markers in ms/slb_letter/slb_letter.tex with --apply).
Run: python -I v08_macros.py [--apply]
"""
import os, sys, json
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H)
R = json.load(open(os.path.join(H, "v02_results.json")))
W = json.load(open(os.path.join(ROOT, "star_wd", "data", "wd.json")))
TEX = "/PROJECT_ROOT/ms/slb_letter/slb_letter.tex"
c = R["configs"]["C_broad"]; i1 = R["item1"]["C"]; i2 = R["item2"]["C"]; i1B = R["item1"]["B"]


def r(x, n):
    return "%.*f" % (n, x)


def pm(d, n, scale=1.0):
    """value with symmetric or asymmetric error at n decimals"""
    v, lo, hi = d["value"] * scale, d["minus"] * scale, d["plus"] * scale
    if r(lo, n) == r(hi, n):
        return "%s\\pm%s" % (r(v, n), r(hi, n))
    return "%s^{+%s}_{-%s}" % (r(v, n), r(hi, n), r(lo, n))


def q3(d, n, scale=1.0, key="median"):
    return pm(dict(value=d[key], minus=d["minus"], plus=d["plus"]), n, scale)


def r10(x):
    return "%d" % (round(x / 10.0) * 10)


L = c["item4"]["lens_esw_feros"]; F = c["item4"]["free"]; C0 = c["item6"]["C0_no_gaia"]; C1 = c["item6"]["C1_with_gaia"]; I7 = c["item7"]
PQ = {p["quantity"].split(" ")[0]: p for p in I7["per_quantity"]}
bud = dict(zip(L["ratio_budget"]["names"], L["ratio_budget"]["contribution_sd"]))
rat = I7["a0_over_a1sini"]; qm = C0["M2"]["value"] / C0["M1"]["value"]
from scipy.stats import norm
_mu = 1 - rat["value"]; _sg = rat["err"]            # photocentre shift towards the companion, in units of a1 sin i (negative = unphysical side)
_p0 = norm.cdf(-_mu / _sg); glim_shift = _mu + _sg * norm.ppf(_p0 + 0.95 * (1 - _p0))   # 95 per cent limit for a non-negative shift (truncated normal)
glim_light = glim_shift * qm / (1 + qm); glim_naive = (_mu + 1.645 * _sg) * qm / (1 + qm)
dt = i2["dt"]["value"]; ratio_err = 0.5 * (L["ratio"]["minus"] + L["ratio"]["plus"])
gam = i1["gamma"]["value"]
rm = R["item8"]["C_broad"]["R1_mist"]["lens_chain_c"]["ratio"]
da = W["DA"]; T = da["teff"]; pr = W["progenitor"]
M = [
    ("vKone", pm(i1["K1"], 2), "K1, FEROS + TESS only (km/s)"),
    ("vesw", pm(i1["esw"], 3), "e sin w, FEROS + TESS only"),
    ("velim", r(i1["e_95"], 3), "95% upper limit on e"),
    ("velimB", r(i1B["e_95"], 3), "same with a calibration term of 0.10 km/s"),
    ("vfM", pm(i1["fm"], 4), "mass function (Msun)"),
    ("vaonesini", pm(i1["a1sini"], 4), "a1 sin i (au)"),
    ("vgamma", pm(i1["gamma"], 2), "systemic velocity, template scale (km/s)"),
    ("vgammacat", "%s--%s" % (r(gam - 0.52, 1), r(gam - 0.42, 1)), "systemic velocity on the catalogue scale"),
    ("vdtconj", "%s\\pm%s" % (r(abs(dt), 2), r(i2["dt_sd"], 2)), "conjunction from RVs minus mid-pulse, circular orbit (d)"),
    ("vdtsense", "before" if dt < 0 else "after", ""),
    ("vMdyn", pm(c["item3"]["M_dyn"], 3), "dynamical mass"),
    ("vMdynK", r(c["item3"]["M_dyn_sd_from_fM_only"], 3), "contribution of the velocities to its error"),
    ("vMlens", pm(L["ML"], 3), "lensing mass"),
    ("vratio", pm(L["ratio"], 3), ""),
    ("vratioshort", "%s\\pm%s" % (r(L["ratio"]["value"], 2), r(ratio_err, 2)), ""),
    ("vbudget", "$M_1$ (%s\\%%), the pulse amplitude (%s\\%%), $R_1$ (%s\\%%), and the mass function (%s\\%%)" %
     (r(bud["M1"] * 100, 1), r(bud["pulse amplitude K"] * 100, 1), r(bud["R1"] * 100, 1), r(bud["f(M)"] * 100, 1)), ""),
    ("vMlensphot", pm(c["item4"]["lens_esw_photometric"]["ML"], 3), "lensing mass with photometric e sin w"),
    ("vs", pm(F["s"], 2), "lens-mass scale"),
    ("vRwdamp", pm(F["R_WD_from_amplitude"], 4), ""),
    ("vdiscsig", r(F["finite_disc_sigma"], 1), ""),
    ("vnostarMone", pm(c["item5"]["M1"], 2), ""),
    ("vnostarMtwo", pm(c["item5"]["M2"], 3), ""),
    ("vchi", r(I7["test_main"]["chi2"], 1), "Gaia chi2 against the Gaia-free solution, 8 quantities"),
    ("vchip", r(I7["test_main"]["p_value"], 2), ""),
    ("vmaxpull", r(max(abs(p["delta_over_sigma"]) for p in I7["per_quantity"]), 1), ""),
    ("vKoneGsig", r(abs(PQ["K1"]["delta_over_sigma"]), 1), ""),
    ("varatio", "%s\\pm%s" % (r((rat["value"] - 1) * 100, 1), r(rat["err"] * 100, 1)), "a0/(a1 sin i) - 1, per cent"),
    ("vGlim", r(glim_light * 100, 1), "95 per cent limit on the G-band light of the companion for a non-negative flux, per cent (photocentre shift %.4f, q %.3f; naive one-sided bound %.4f)" % (glim_shift, qm, glim_naive)),
    ("vMcomb", pm(C0["M2"], 3), "joint solution without Gaia"),
    ("vMcombG", pm(C1["M2"], 3), "joint solution with Gaia"),
    ("vKoneG", pm(C1["K1"], 2), "K1 with Gaia"),
    ("vaRkep", pm(c["aR_kepler"]["a_over_R1"], 1), "a/R1, Kepler III only"),
    ("vb", pm(C0["b"], 2), "joint solution"),
    ("vblens", pm(L["b"], 2), "lensing route"),
    ("vK", pm(F["K_measured_ppm"], 0), "K (ppm), a/R1 from the Gaia-free dynamics"),
    ("vinc", pm(C0["i_deg"], 2), ""),
    ("vRE", pm(C0["RE"], 4), ""),
    ("vRwd", pm(C0["rwd"], 4), ""),
    ("vasep", pm(C0["a"], 4), "a (au), joint solution"),
    ("vRmist", "$%s$" % pm(rm, 2), "ratio with the stellar-model radius"),
    ("vdepth", "513^{+66}_{-80}", "occultation depth (ppm): lightcurve_v2/t6_final, conservative"),
    ("vTwd", "%s^{+%s}_{-%s}" % (r10(T["median"]), r10(T["plus"]), r10(T["minus"])), "WD Teff (K), pure H"),
    ("vagewd", q3(da["age"], 2, 1e-9), "cooling age (Gyr)"),
    ("vdNUV", q3(da["depth_NUV"], 1, 100), ""), ("vduvm", q3(da["depth_uvm2"], 1, 100), ""), ("vduvmsym", "%s\\pm%s" % (r(da["depth_uvm2"]["median"] * 100, 1), r(max(da["depth_uvm2"]["minus"], da["depth_uvm2"]["plus"]) * 100, 1)), "symmetric form for the abstract"), ("vdU", q3(da["depth_U"], 2, 100), ""),
    ("vdB", q3(da["depth_B"], 2, 100), ""), ("vdV", q3(da["depth_V"], 2, 100), ""),
    ("vMprog", q3(pr["M_init"], 2), "progenitor mass from the IFMR"),
    ("vagetot", q3(pr["t_total_Gyr"], 1), "total age for that progenitor (Gyr)"),
    ("tKone", "$%s$ & %s" % (pm(i1["K1"], 2), r(abs(PQ["K1"]["delta_over_sigma"]), 1)), "Table D.2"),
    ("tgam", "$%s$ & %s" % (pm(i1["gamma"], 2), r(abs(PQ["gamma"]["delta_over_sigma"]), 1)), ""),
    ("tesw", "$%s$ & %s" % (pm(i1["esw"], 3), r(abs([p for p in I7["per_quantity"] if p["quantity"].startswith("e sin")][0]["delta_over_sigma"]), 1)), ""),
    ("taone", "$%s\\pm%s$ & %s" % (r(PQ["a0"]["this_work"], 4), r(PQ["a0"]["this_work_err"], 4), r(abs(PQ["a0"]["delta_over_sigma"]), 1)), ""),
    ("tcosi", "$\\pm%s$ & %s" % (r(abs(PQ["cos"]["this_work"]), 4), r(abs(PQ["cos"]["delta_over_sigma"]), 1)), ""),
]
lines = ["% ---- BEGIN GENERATED NUMBERS (discovery/slb_paper/joint_v4/v08_macros.py; configuration C_broad: velocities without",
         "% ---- telluric correction, errors = statistical + 0.05 km/s jitter + 0.05 km/s calibration; M1 = 0.997 +- 0.060; no Gaia orbit)"]
for k, v, com in M:
    lines.append("\\newcommand{\\%s}{%s}%s" % (k, v, ("   %% " + com) if com else ""))
lines.append("% ---- END GENERATED NUMBERS")
block = "\n".join(lines) + "\n"
open(os.path.join(H, "v08_macros.tex"), "w").write(block)
print(block)
print("other values to check in the text:")
e8 = R["item8"]["C_broad"]["R1_exponent"]
print(" R1 exponent fixed K %.3f, total FD %.3f, total regression %.3f" % (e8["regression_fixed_K"], e8["finite_difference_total"], e8["regression_total"]))
print(" R1 = 0.934: M_lens shift %.3f" % R["item8"]["C_broad"]["R1_mist"]["ML_shift_fraction"])
print(" rho = 0.5: ratio", R["item8"]["C_broad"]["rho_0p5"]["lens"]["ratio"])
print(" dM_dyn/dM1 %.3f; M_dyn for fixed M1 %s" % (c["item3"]["dMdyn_dM1_analytic"], c["item3"]["M_dyn_for_fixed_M1"]))
print(" per-quantity:", [(p["quantity"][:12], round(p["delta_over_sigma"], 2), round(p["this_work"], 5), round(p["this_work_err"], 5)) for p in I7["per_quantity"]])
print(" P(i>90) with Gaia:", C1.get("P_i_gt_90"), " i mirror", C0["i_mirror_deg"], " 1 - sin i", C0["one_minus_sini"])
print(" a0/a1sini expected", rat.get("expected"), " model B K1", i1B["K1"], "esw", i1B["esw"])
print(" WD: He Teff %.0f (diff %.0f), blackbody %.0f (diff %.0f), G depth %.3e (1/%.0f), G mag AB %.2f" %
      (W["DB_He"]["teff"]["median"], W["DB_He"]["teff"]["median"] - T["median"], da["sensitivity"]["Teff_blackbody_same_radius"], T["median"] - da["sensitivity"]["Teff_blackbody_same_radius"],
       da["depth_G"]["median"], 1 / da["depth_G"]["median"], da["mag_G"]["median"]))
print(" ESS: lens %.0f, C0 %.0f" % (L["ess"], C0["ess"]))
if "--apply" in sys.argv:
    t = open(TEX).read()
    a = t.index("% ---- numbers of the adopted solution") if "% ---- BEGIN GENERATED NUMBERS" not in t else t.index("% ---- BEGIN GENERATED NUMBERS")
    b = t.index("\\begin{document}")
    t = t[:a] + block + "\n" + t[b:]
    open(TEX, "w").write(t)
    print("applied to", TEX)

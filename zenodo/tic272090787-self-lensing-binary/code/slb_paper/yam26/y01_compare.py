"""Comparison of the online tables of Yamaguchi et al. (2026, PASP 138, 024201; corrected files of the Corrigendum,
PASP 138, 079201, doi 10.1088/1538-3873/ae862b) with the values of the paper for Gaia DR3 5213080743808714112
= TIC 272090787 (Sections 4.3 and 4.4 of the paper).

The four CSV files (paspae862bsupp1.csv ... supp4.csv = their Tables 2-5) are not part of this archive; download them
from the "Supplementary data" link of the Corrigendum.  They are read as text only; their folder is the argument.
Output: the three velocities of their Table 2 next to those of the paper, the differences, K1 from their velocities
with the ephemeris of the paper, their atmospheric parameters, and [Ba/Fe], [Y/Fe] from their absolute abundances with
the solar abundances of Asplund et al. (2021) and the [Fe/H] of their Table 4 (the convention of their Figure 5).
Run:  python -I y01_compare.py <folder with the four CSV files>   -> y01_compare.json, y01_compare.log.txt
"""
import sys, os, csv, json
import numpy as np
from scipy.optimize import fsolve

H = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1]
SID = "5213080743808714112"
SLB = os.path.dirname(H)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)


def rows(n):
    with open(os.path.join(DATA, "paspae862bsupp%d.csv" % n), newline="") as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


out = {}
# ---------- table 2 (supp1): radial velocities
t2 = rows(1)
inst = {}
for r in t2:
    inst.setdefault(r["Instrument"], []).append(r["dr3_source_id"])
say("Table 2 (RVs): %d spectra of %d stars" % (len(t2), len({r["dr3_source_id"] for r in t2})))
for k, v in sorted(inst.items()):
    say("   %-8s %4d spectra  %4d stars" % (k, len(v), len(set(v))))
out["table2"] = dict(n_spectra=len(t2), n_stars=len({r["dr3_source_id"] for r in t2}), per_instrument={k: [len(v), len(set(v))] for k, v in inst.items()})
mine = [r for r in t2 if r["dr3_source_id"] == SID]
say("rows of the star:", len(mine), "instruments:", sorted({r["Instrument"] for r in mine}))
jd = np.array([fl(r["JD"]) for r in mine]); v = np.array([fl(r["RV"]) for r in mine]); ev = np.array([fl(r["RV_err"]) for r in mine])
o = np.argsort(jd); jd, v, ev = jd[o], v[o], ev[o]
ev_all = np.array([fl(r["RV_err"]) for r in t2 if r["Instrument"] == "FEROS"])
say("FEROS RV errors in the whole table: median %.2f, 16-84%% %.2f-%.2f km/s (n=%d)" % (np.nanmedian(ev_all), *np.nanpercentile(ev_all, [16, 84]), len(ev_all)))

# values of the paper (joint_v4/v07_fig_rv.json: velocities, phases, exact solution)
F = json.load(open(os.path.join(SLB, "joint_v4", "v07_fig_rv.json")))
R = json.load(open(os.path.join(SLB, "joint_v4", "v02_results.json")))
bjd = np.array(R["meta"]["bjd"]); y = np.array(F["rv"]); ey = np.array(F["err"]); ph = np.array(F["phase"]); kT = F["ecosw"]
d = v - y
say("\nepoch  JD(Y26)          BJD_TDB(paper)   dt[s]   RV(Y26)  err   RV(paper)  Y26-paper")
for i in range(3):
    say("  %d   %.6f  %.6f  %+6.0f  %7.2f %5.2f  %8.3f  %+6.2f" % (i + 1, jd[i], bjd[i], (bjd[i] - jd[i]) * 86400, v[i], ev[i], y[i], d[i]))
w = 1 / ev ** 2
say("differences Y26 - paper: mean %.2f, weighted mean %.2f +- %.2f, sample sd %.2f, rms about mean %.2f km/s" %
    (d.mean(), np.sum(w * d) / w.sum(), w.sum() ** -0.5, d.std(ddof=1), d.std(ddof=0)))
say("chi2 of the differences about zero: %.2f (3 points); about their mean: %.2f (2 dof)" % (np.sum((d / ev) ** 2), np.sum(((d - np.sum(w * d) / w.sum()) / ev) ** 2)))
say("night 2 minus the mean of nights 1 and 3: %+.2f km/s" % (d[1] - 0.5 * (d[0] + d[2])))
say("velocity differences between epochs: Y26 %.2f, %.2f ; paper %.3f, %.3f" % (v[0] - v[1], v[2] - v[1], y[0] - y[1], y[2] - y[1]))
out["rv"] = dict(jd=jd.tolist(), rv=v.tolist(), err=ev.tolist(), bjd_paper=bjd.tolist(), rv_paper=y.tolist(), diff=d.tolist(), diff_mean=float(d.mean()),
                 diff_sd=float(d.std(ddof=1)), night2_minus_others=float(d[1] - 0.5 * (d[0] + d[2])))


def kepler_E(M, e):
    E = M + e * np.sin(M)
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def shape(phase, k, h):
    e = np.hypot(k, h); wv = np.arctan2(h, k)
    nu_c = np.pi / 2 - wv; E_c = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu_c / 2), np.sqrt(1 + e) * np.cos(nu_c / 2)); M_c = E_c - e * np.sin(E_c)
    E = kepler_E(M_c + 2 * np.pi * phase, e); nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return np.cos(nu + wv) + e * np.cos(wv)


def exact(vel):
    s = fsolve(lambda p: p[0] + p[1] * shape(ph, kT, p[2]) - vel, [49.8, 22.1, 0.0], xtol=1e-13)
    return s


g0, K0, h0 = exact(y)
say("\nexact solution with the velocities of the paper: gamma %.3f  K1 %.3f  esinw %+.4f (stored: %.3f %.3f %+.4f)" %
    (g0, K0, h0, F["exact_solution"]["gamma"], F["exact_solution"]["K1"], F["exact_solution"]["esinw"]))
g1, K1, h1 = exact(v)
say("exact solution with the Y26 velocities (3 parameters, 3 points; no error estimate): gamma %.2f  K1 %.2f  esinw %+.3f" % (g1, K1, h1))
# fit with fixed eccentricity (esinw at the value of the paper): linear in gamma, K1; the number quoted in Section 4.3
A = np.vstack([np.ones(3), shape(ph, kT, h0)]).T
cov = np.linalg.inv(A.T @ (A / ev[:, None] ** 2)); p = cov @ (A.T @ (v / ev ** 2)); chi = np.sum(((v - A @ p) / ev) ** 2)
say("fit of gamma, K1 with esinw of the paper:        gamma %.2f +- %.2f  K1 %.2f +- %.2f  chi2 %.3f (1 dof)" % (p[0], cov[0, 0] ** 0.5, p[1], cov[1, 1] ** 0.5, chi))
A0 = np.vstack([np.ones(3), shape(ph, 0.0, 0.0)]).T
cov0 = np.linalg.inv(A0.T @ (A0 / ev[:, None] ** 2)); p0 = cov0 @ (A0.T @ (v / ev ** 2))
say("fit of gamma, K1 for a circular orbit:           gamma %.2f +- %.2f  K1 %.2f +- %.2f" % (p0[0], cov0[0, 0] ** 0.5, p0[1], cov0[1, 1] ** 0.5))
out["orbit_from_y26"] = dict(exact=dict(gamma=float(g1), K1=float(K1), esinw=float(h1)),
                             circ=dict(gamma=float(p[0]), K1=float(p[1]), e_gamma=float(cov[0, 0] ** 0.5), e_K1=float(cov[1, 1] ** 0.5), chi2=float(chi)),
                             paper=dict(gamma=float(g0), K1=float(K0), esinw=float(h0)))

# ---------- table 3 (supp2): Gaia XP parameters; table 4 (supp3): spectroscopic parameters; table 5 (supp4): abundances
t3, t4, t5 = rows(2), rows(3), rows(4)
for nm, t in (("Table 3 (XP)", t3), ("Table 4 (atmospheric)", t4), ("Table 5 (abundances)", t5)):
    ids = [r["dr3_source_id"] for r in t]
    say("\n%s: %d rows, %d distinct IDs, star listed %d time(s)" % (nm, len(t), len(set(ids)), ids.count(SID)))
r3 = [r for r in t3 if r["dr3_source_id"] == SID][0]; r4 = [r for r in t4 if r["dr3_source_id"] == SID][0]; r5 = [r for r in t5 if r["dr3_source_id"] == SID][0]
say("XP:   Teff %.0f +- %.0f  logg %.3f +- %.3f  [M/H] %+.2f +- %.2f" % tuple(fl(r3[k]) for k in ("teff_xgboost", "teff_xgboost_uncertainty", "logg_xgboost", "logg_xgboost_uncertainty", "mh_xgboost", "mh_xgboost_uncertainty")))
say("spec: Teff %.0f +- %.0f  logg %.3f (fixed: %s)  [Fe/H] %+.3f +- %.3f  vt %.2f +- %.2f (fixed: %s)" %
    (fl(r4["teff"]), fl(r4["teff_err"]), fl(r4["logg"]), r4["fixed_logg"], fl(r4["feh"]), fl(r4["feh_err"]), fl(r4["vt"]), fl(r4["vt_err"]), r4["fixed_vt"]))
nfix = sum(r["fixed_logg"] == "True" for r in t4)
say("stars with fixed log g in Table 4: %d of %d" % (nfix, len(t4)))
SUN = dict(FeI=7.46, FeII=7.46, BaII=2.27, YII=2.21, SiI=7.51, CaI=6.30, MgI=7.55)         # Asplund et al. (2021), photosphere
xh = {k: fl(r5[k]) - s for k, s in SUN.items()}; exh = {k: fl(r5["e_" + k]) for k in SUN}; nl = {k: fl(r5["n_" + k]) for k in SUN}
say("abundances A(X), error, lines, [X/H] (Asplund et al. 2021):")
for k in SUN:
    say("   %-5s %.3f +- %.3f  n=%3.0f  [X/H] %+.3f" % (k, fl(r5[k]), exh[k], nl[k], xh[k]))
say("[X/Fe] = A(X) - A_sun(X) - [Fe/H] of Table 4 is the convention of their Figure 5 (their plotted points are reproduced")
say("exactly from the tables in this way); the values with Fe I and Fe II in place of that [Fe/H] are given for comparison:")
for k in ("BaII", "YII", "SiI", "CaI", "MgI"):
    say("   [%s/Fe] = %+.3f +- %.3f (their convention)   %+.3f (with Fe I)   %+.3f (with Fe II)" %
        (k, xh[k] - fl(r4["feh"]), exh[k], xh[k] - xh["FeI"], xh[k] - xh["FeII"]))
out["params"] = dict(xp={k: fl(r3[k]) for k in r3 if k != "dr3_source_id"}, spec={k: (fl(v_) if k not in ("fixed_logg", "fixed_vt") else v_) for k, v_ in r4.items() if k != "dr3_source_id"},
                     xh=xh, e=exh, n=nl, ba_fe=xh["BaII"] - fl(r4["feh"]), y_fe=xh["YII"] - fl(r4["feh"]), e_ba=exh["BaII"], e_y=exh["YII"],
                     ba_fe_FeI=xh["BaII"] - xh["FeI"], y_fe_FeI=xh["YII"] - xh["FeI"])
# which iron do they use?  their summary counts 43 barium dwarfs with [Ba/Fe] > 0.25 or [Y/Fe] > 0.35 (160 stars; the tables have 161 rows)
for fe in ("FeI", "FeII", "feh"):
    n = nb = 0
    for r in t5:
        if fe == "feh":
            q = [x for x in t4 if x["dr3_source_id"] == r["dr3_source_id"]]
            f = fl(q[0]["feh"]) if q else float("nan")
        else:
            f = fl(r[fe]) - 7.46
        ba = fl(r["BaII"]) - 2.27 - f; yy = fl(r["YII"]) - 2.21 - f
        nb += bool(np.isfinite(ba)); n += bool((ba > 0.25) or (yy > 0.35))
    say("barium dwarfs with iron from %-5s: %d (Ba measured in %d of %d stars); the paper counts 43" % (fe, n, nb, len(t5)))
    out["n_ba_dwarfs_" + fe] = int(n)
T4 = {r["dr3_source_id"]: fl(r["feh"]) for r in t4}
feh_all = np.array([T4[r["dr3_source_id"]] for r in t5]); ba_all = np.array([fl(r["BaII"]) - 2.27 for r in t5]) - feh_all; y_all = np.array([fl(r["YII"]) - 2.21 for r in t5]) - feh_all
isba = (ba_all > 0.25) | (y_all > 0.35)
for lo in (0.1, 0.0):
    m = feh_all > lo
    say("stars with [Fe/H] > %.1f: %d, of which barium dwarfs: %d (Section 8.2: no enhancement is the rule at this metallicity)" % (lo, int(m.sum()), int(isba[m].sum())))
m = feh_all <= 0.0
say("stars with [Fe/H] <= 0.0: %d, of which barium dwarfs: %d" % (int(m.sum()), int(isba[m].sum())))
out["metal_rich"] = dict(n_feh_gt_0p1=int((feh_all > 0.1).sum()), n_ba_dwarfs_feh_gt_0p1=int(isba[feh_all > 0.1].sum()))
json.dump(out, open(os.path.join(H, "y01_compare.json"), "w"), indent=1)
open(os.path.join(H, "y01_compare.log.txt"), "w").write("\n".join(LOG) + "\n")

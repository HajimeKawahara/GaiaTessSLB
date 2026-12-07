"""Significance of the pulse and of the occultation on empirical null distributions, and injection-recovery.

Statistic (same for real and null): fixed-shape template (joint MAP model, configuration b_aRprior) at a fixed time, polynomial
baseline with BIC order in the same window geometry as the real epoch; amplitude A_e with error eA_e x beta_e;
combined  A = sum(A_e/s_e^2)/sum(1/s_e^2),  S = A / (sum 1/s_e^2)^-1/2.
Null (other phases): the statistic at every event-free trial centre of the same sector and product (step 0.25 d = 0.003 in
phase).  Single-epoch null: distribution of A over those trials.  Combined null: one null trial per epoch drawn at random,
10^6 times (sectors are independent), which gives the distribution of S when no signal is present.
Injections: the MAP model is added to the flux at the same trial centres (before order selection and clipping) and recovered.
The paper quotes significance_sigma_empirical (24 and 8.9) and, in the same unit, null_max_sigma_empirical.
Outputs: significance.json, diag/significance.png
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from slb_common import *
import slb_data as D, slb_fit as F, slb_model as M, slb_joint as J

JF = json.load(open(os.path.join(HERE, os.environ.get("SLB_JF", "joint_fit.json"))))
th = np.array([JF["b_aRprior"]["map"][k] for k in J.NAMES])
p = J.unpack(th, "aR")
tab = F.table()
rng = np.random.default_rng(2026)


def shape(kind, t, tc, exp_d):
    off = M.subsample_offsets(exp_d)
    if kind == "pulse":
        x = (t[:, None] + off[None, :] - tc) / p["tau_p"]
        return tab.shape(np.sqrt(x * x + p["b"] ** 2).ravel(), p["K"], p["u1"], p["u2"]).reshape(x.shape).mean(axis=1)
    x = (t[:, None] + off[None, :] - tc) / p["tau_o"]
    return M.disc_overlap_fraction(np.sqrt(x * x + p["bo"] ** 2).ravel(), J.RWD).reshape(x.shape).mean(axis=1)


def t_pred(kind, epn):
    return p["T_ref"] + (epn - J.N_REF) * p["P"] if kind == "pulse" else p["T_ref"] + (epn - 0.5 - J.N_REF) * p["P"] + p["dt_oc"]


def stat(kind, t, f, tc, exp_d, lo, hi):
    m = (t > tc + lo - 0.02) & (t < tc + hi + 0.02)
    tm = np.zeros(len(t)); tm[m] = shape(kind, t[m], tc, exp_d)
    return F.best_order_fit(t, f, tc, tm, lo, hi, sign=1.0 if kind == "pulse" else -1.0)


out = {}
centres = F.all_event_centres()
store = {}
for kind, epn, sec, _ in F.event_list():
    prod = J.primary_map()[(kind, epn)]
    s = D.series(sec, prod, qlp_mask=((kind, epn) != ("occ", 27.5)))      # S87: entirely QLP-flagged, analysed unmasked, not in the main sample
    g = s["good"]; t, f = s["t"][g], s["f"][g]
    tc = t_pred(kind, epn)
    lo, hi = F.segment_limits(t, tc, 1.0)
    beta = J.beta_of(kind, epn, prod)
    r = stat(kind, t, f, tc, s["exp_d"], lo, hi)
    amp_inj = p["K"] if kind == "pulse" else p["D"]
    sign = 1.0 if kind == "pulse" else -1.0
    nul, inj = [], []
    for c in np.arange(t.min() - lo, t.max() - hi + 1e-9, 0.25):
        if np.min(np.abs(centres - c)) < 0.5 or not F.coverage_ok(t, c, lo, hi, F.NOM["chord_h"] / 24):
            continue
        rn = stat(kind, t, f, c, s["exp_d"], lo, hi)
        mm = np.abs(t - c) < 0.3
        f2 = f.copy(); f2[mm] += sign * amp_inj * shape(kind, t[mm], c, s["exp_d"])
        ri = stat(kind, t, f2, c, s["exp_d"], lo, hi)
        if rn is not None and ri is not None:
            nul.append((rn["A"], rn["eA"])); inj.append((ri["A"], ri["eA"]))
    nul = np.array(nul); inj = np.array(inj)
    store[(kind, epn)] = dict(A=r["A"], s=r["eA"] * beta, nul=nul, inj=inj, beta=beta, sector=sec, product=prod)
    zn = nul[:, 0] / (nul[:, 1] * beta)
    print(f"{kind:5s} n={epn:5.1f} S{sec:<3d} {prod:8s}: A = {1e6*r['A']:6.0f} +- {1e6*r['eA']*beta:4.0f} ppm (z = {r['A']/(r['eA']*beta):5.2f}); "
          f"null: {len(nul)} trials, rms(z) {np.std(zn):.2f}, robust sigma(A) {1e6*F.robust_sigma(nul[:,0]):.0f} ppm, max A {1e6*nul[:,0].max():.0f} ppm -> "
          f"empirical z = {r['A']/np.std(nul[:,0]):.2f}, trials >= observed: {(nul[:,0] >= r['A']).sum()}/{len(nul)}; "
          f"injection: recovered - injected = {1e6*(np.mean(inj[:,0]) - amp_inj):+.0f} +- {1e6*np.std(inj[:,0])/np.sqrt(len(inj)):.0f} ppm (scatter {1e6*np.std(inj[:,0]):.0f})", flush=True)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
for ax, kind in zip(axs, ("pulse", "occ")):
    for label, keys in (("main", [k for k in store if k[0] == kind and k != ("occ", 27.5)]),
                        ("no_S27_S88" if kind == "pulse" else "with_S87", [k for k in store if k[0] == kind and (k not in (("pulse", 7.0), ("pulse", 28.0)) if kind == "pulse" else True)])):
        A = np.array([store[k]["A"] for k in keys]); s = np.array([store[k]["s"] for k in keys])
        w = 1 / s ** 2
        Ac = np.sum(w * A) / np.sum(w); sc = 1 / np.sqrt(np.sum(w)); S = Ac / sc
        chi2 = float(np.sum(w * (A - Ac) ** 2))
        # combined null: one random null trial per epoch
        N = 1000000
        num = np.zeros(N); den = np.zeros(N); numi = np.zeros(N)
        for k in keys:
            st = store[k]
            j = rng.integers(0, len(st["nul"]), N)
            se = st["nul"][j, 1] * st["beta"]
            num += st["nul"][j, 0] / se ** 2; den += 1 / se ** 2
            numi += st["inj"][j, 0] / (st["inj"][j, 1] * st["beta"]) ** 2
        Sn = num / np.sqrt(den); An = num / den; Ai = numi / den
        amp_inj = p["K"] if kind == "pulse" else p["D"]
        res = dict(n_epochs=len(keys), combined_amp_ppm=float(1e6 * Ac), combined_err_ppm=float(1e6 * sc), S_formal=float(S), chi2_constant_amp=chi2,
                   null_mean_S=float(Sn.mean()), null_std_S=float(Sn.std()), null_max_S=float(Sn.max()), null_min_S=float(Sn.min()), null_draws=N,
                   null_p999=float(np.percentile(Sn, 99.9)), n_null_exceeding=int((Sn >= S).sum()),
                   S_empirical=float((S - Sn.mean()) / Sn.std()), null_amp_std_ppm=float(1e6 * An.std()), null_amp_mean_ppm=float(1e6 * An.mean()),
                   significance_sigma_empirical=float((Ac - An.mean()) / An.std()),
                   null_max_sigma_empirical=float((An.max() - An.mean()) / An.std()),      # largest null value in the unit of significance_sigma_empirical
                   inj_amp_ppm=float(1e6 * amp_inj), inj_recovered_mean_ppm=float(1e6 * Ai.mean()), inj_recovered_std_ppm=float(1e6 * Ai.std()),
                   inj_bias_ppm=float(1e6 * (Ai.mean() - amp_inj)), inj_bias_percent=float(100 * (Ai.mean() / amp_inj - 1)),
                   per_epoch=[dict(epoch=k[1], sector=store[k]["sector"], product=store[k]["product"], A_ppm=float(1e6 * store[k]["A"]), err_ppm=float(1e6 * store[k]["s"]),
                                   z=float(store[k]["A"] / store[k]["s"]), n_null=int(len(store[k]["nul"])), null_std_ppm=float(1e6 * np.std(store[k]["nul"][:, 0])),
                                   null_robust_sigma_ppm=float(1e6 * F.robust_sigma(store[k]["nul"][:, 0])), null_max_ppm=float(1e6 * store[k]["nul"][:, 0].max()),
                                   z_empirical=float((store[k]["A"] - np.mean(store[k]["nul"][:, 0])) / np.std(store[k]["nul"][:, 0])),
                                   n_null_exceeding=int((store[k]["nul"][:, 0] >= store[k]["A"]).sum()),
                                   inj_recovered_minus_injected_ppm=float(1e6 * (np.mean(store[k]["inj"][:, 0]) - amp_inj)),
                                   inj_scatter_ppm=float(1e6 * np.std(store[k]["inj"][:, 0]))) for k in keys])
        res["total_null_trials"] = int(sum(len(store[k]["nul"]) for k in keys))
        out[f"{kind}_{label}"] = res
        print(f"\n{kind} [{label}] {len(keys)} epochs: combined amplitude {1e6*Ac:.0f} +- {1e6*sc:.0f} ppm, S = {S:.1f} (formal, beta-inflated); chi2 about the mean {chi2:.1f}/{len(keys)-1}")
        print(f"   combined null (10^6 draws from {res['total_null_trials']} single-epoch trials): mean {Sn.mean():+.2f}, std {Sn.std():.2f}, 99.9th percentile {np.percentile(Sn,99.9):.2f}, max {Sn.max():.2f}; "
              f"draws >= observed: {(Sn >= S).sum()};  empirical significance {(Ac-An.mean())/An.std():.1f} sigma (amplitude / null scatter {1e6*An.std():.0f} ppm)")
        print(f"   injections of {1e6*amp_inj:.0f} ppm: recovered {1e6*Ai.mean():.0f} +- {1e6*Ai.std():.0f} ppm (bias {res['inj_bias_percent']:+.1f} %)")
        if label == "main":
            ax.hist(Sn, bins=120, color="0.6", density=True); ax.axvline(S, color="C3"); ax.set_xlabel(f"combined S ({kind})"); ax.set_yscale("log")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "diag", "significance.png"), dpi=80)
json.dump(out, open(os.path.join(HERE, "significance.json"), "w"), indent=1)

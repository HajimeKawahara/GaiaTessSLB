"""Joint posterior of all pulse and occultation epochs (main sample: 11 pulses, 6 occultations; primary products).

Configurations
  a_free      no external prior on a/R1 and b: uniform priors on the chord duration, on b in [0, 1) and on e sin w in (-0.5, 0.5)
  b_aRprior   a/R1 = 101.3 +- 1.9 (Gaussian prior) from the final R1 = 0.903 +- 0.014 Rsun, M1 = 1.00 +- 0.04 Msun and the
              spectroscopic mass function 0.08997 +- 0.00075 Msun (M2 = 0.62, a = 0.425 AU; slb_common.system_scale).
              [the chains of 14:42 used the provisional 99.56 +- 3.9 from a = 0.419 +- 0.009 AU, R1 = 0.905 +- 0.03 Rsun]
  b2_aRfixed  a/R1 held fixed at the same central value (Gaussian of width 0.05)
  c_aR_gaiak  as b_aRprior plus e sin w = 0.0094 +- 0.0107 (Gaia DR3 orbit conditional on the photometric e cos w; external)
  d_aR_rvk    as b_aRprior plus e sin w = 0.0022 +- 0.0045 (FEROS velocities, spec_results.json; external) - added 15 Nov evening
All: Gaussian prior on (u1, u2) from Claret (2017) (ld_prior.json); flat priors on T_ref, P, K, D, e cos w.
Sampler: own stretch-move ensemble sampler, 4 independent ensembles x 40 walkers x NSTEP steps, burn-in discarded;
convergence from the split Gelman-Rubin statistic across ensembles and the integrated autocorrelation time.
Outputs: chains_<config>.fits (thinned, burn-in removed), joint_fit.json
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
from slb_common import scale, ESINW_RV, ESINW_RV_SIG
AR0, AR0_SIG = scale()["aR"]                # 101.3 +- 1.9 (final R1, M1, f(M)); was 99.56 +- 3.9 (provisional)
CONFIGS = {
    "a_free": dict(geom="chord", aR_prior=None, k_prior=None),
    "b_aRprior": dict(geom="aR", aR_prior=(AR0, AR0_SIG), k_prior=None),
    "b2_aRfixed": dict(geom="aR", aR_prior=(AR0, 0.05), k_prior=None),
    "c_aR_gaiak": dict(geom="aR", aR_prior=(AR0, AR0_SIG), k_prior=(0.0094, 0.0107)),
    "d_aR_rvk": dict(geom="aR", aR_prior=(AR0, AR0_SIG), k_prior=(ESINW_RV, ESINW_RV_SIG)),
}
MAIN_EXCLUDE = [("occ", 27.5)]
NW, NSTEP, NBURN, THIN = 40, 16000, 4000, 10
NENS = 4


def init_walkers(cfg, rng, nw):
    import slb_joint as J
    th0 = J.start_point(cfg["geom"])
    scale = np.array([0.002, 1e-4, 30, 0.03, 0.03, 0.05, 0.1, 40, 5e-5, 0.02])
    p0 = th0 + scale * rng.normal(size=(nw, 10))
    p0[:, 6] = np.clip(np.abs(p0[:, 6]), 0.05, 0.8)
    if cfg["geom"] == "aR":
        sig = min(cfg["aR_prior"][1], 3.0)
        p0[:, 5] = cfg["aR_prior"][0] + sig * rng.normal(size=nw)
        # start on the ridge that reproduces the measured chord duration (4.85 h) for each a/R1
        p0[:, 6] = np.sqrt(np.clip(1 - (np.pi * p0[:, 5] * (4.85 + 0.03 * rng.normal(size=nw)) / 24 / J.P_INI) ** 2, 0.01, 0.95))
    if cfg.get("k_prior"):
        p0[:, 9] = cfg["k_prior"][0] + cfg["k_prior"][1] * rng.normal(size=nw)
    return p0


def run_one(args):
    name, seed, nstep = args
    import slb_joint as J
    cfg = CONFIGS[name]
    data = J.build(exclude=MAIN_EXCLUDE)
    rng = np.random.default_rng(seed)
    lnp = lambda th: J.lnprob(th, data, cfg["geom"], cfg["aR_prior"], cfg["k_prior"])
    p0 = init_walkers(cfg, rng, NW)
    t0 = time.time()
    ch, lch, acc = J.ensemble(lnp, p0, nstep, rng, thin=THIN)
    return name, seed, ch, lch, acc, time.time() - t0


def summarise(name, chains, lchains, accs):
    import slb_joint as J
    cfg = CONFIGS[name]
    nb = NBURN // THIN
    post = chains[:, nb:]                                   # (nens, nkeep, nw, nd)
    nens, nkeep, nw, nd = post.shape
    ens_mean = post.mean(axis=2)                            # (nens, nkeep, nd)
    rhat = J.gelman_rubin(ens_mean)
    # R-hat on individual walker chains pooled over ensembles as well
    walk = post.transpose(0, 2, 1, 3).reshape(nens * nw, nkeep, nd)
    rhat_w = J.gelman_rubin(walk)
    tau = np.array([np.mean([J.autocorr_time(ens_mean[k, :, i]) for k in range(nens)]) for i in range(nd)]) * THIN
    flat = post.reshape(-1, nd)
    lflat = lchains[:, nb:].reshape(-1)
    neff = nens * nw * (nkeep * THIN) / np.maximum(tau, 1.0)
    # derived quantities on a random subset
    rng = np.random.default_rng(5)
    sub = flat[rng.choice(len(flat), min(20000, len(flat)), replace=False)]
    der = [J.derived(th, cfg["geom"]) for th in sub]
    keys = list(der[0].keys())
    D = {k: np.array([d[k] for d in der], float) for k in keys}
    summ = {}
    for k in keys:
        v = D[k][np.isfinite(D[k])]
        lo, med, hi = np.percentile(v, [15.865, 50, 84.135])
        p025, p975, p95, p05 = np.percentile(v, [2.5, 97.5, 95, 5])
        summ[k] = dict(median=float(med), minus=float(med - lo), plus=float(hi - med), mean=float(v.mean()), std=float(v.std()),
                       p2_5=float(p025), p97_5=float(p975), p5=float(p05), p95=float(p95))
    cov_T0P = np.cov(D["T0"], D["P"]); cov_TrP = np.cov(D["T_ref"], D["P"])
    # epoch of minimum covariance
    n_opt = -cov_T0P[0, 1] / cov_T0P[1, 1]
    ibest = int(np.argmax(lflat))
    out = dict(config=name, description=cfg, n_ensembles=nens, n_walkers=nw, n_steps=NSTEP, burn_in=NBURN, thin=THIN,
               acceptance=[float(a) for a in accs], rhat_ensemble_means=dict(zip(J.NAMES, map(float, rhat))),
               rhat_walkers=dict(zip(J.NAMES, map(float, rhat_w))), autocorr_steps=dict(zip(J.NAMES, map(float, tau))),
               n_eff=dict(zip(J.NAMES, map(float, neff))), n_samples=int(len(flat)), summary=summ,
               cov_T0_P=cov_T0P.tolist(), corr_T0_P=float(cov_T0P[0, 1] / np.sqrt(cov_T0P[0, 0] * cov_T0P[1, 1])),
               cov_Tref_P=cov_TrP.tolist(), corr_Tref_P=float(cov_TrP[0, 1] / np.sqrt(cov_TrP[0, 0] * cov_TrP[1, 1])),
               N_ref=J.N_REF, epoch_of_zero_covariance=float(n_opt), best_sample=dict(zip(J.NAMES, map(float, flat[ibest]))),
               best_lnp=float(lflat[ibest]), param_names=J.NAMES, ltt_min_fixed=J.LTT_D * 1440, rwd_over_r1_fixed=J.RWD, w_fixed=0.58)
    return out, flat, lflat, D


if __name__ == "__main__":
    which = sys.argv[1:] or list(CONFIGS)
    tasks = [(name, 1000 * (i + 1) + 17 * j, NSTEP) for i, name in enumerate(which) for j in range(NENS)]
    t0 = time.time()
    with get_context("spawn").Pool(min(10, len(tasks))) as pool:
        res = pool.map(run_one, tasks)
    print(f"sampling done in {time.time()-t0:.0f} s", flush=True)
    import slb_joint as J
    from astropy.io import fits
    fn = os.path.join(HERE, "joint_fit.json")
    allres = json.load(open(fn)) if os.path.exists(fn) else {}
    for name in which:
        rr = [r for r in res if r[0] == name]
        chains = np.array([r[2] for r in rr]); lch = np.array([r[3] for r in rr]); accs = [r[4] for r in rr]
        out, flat, lflat, D = summarise(name, chains, lch, accs)
        # MAP by optimisation from the best sample
        from scipy.optimize import minimize
        data = J.build(exclude=MAIN_EXCLUDE)
        cfg = CONFIGS[name]
        best = np.array([out["best_sample"][k] for k in J.NAMES])
        sc = np.maximum(flat.std(axis=0), 1e-9)
        for _ in range(3):
            r = minimize(lambda u: -J.lnprob(best + u * sc, data, cfg["geom"], cfg["aR_prior"], cfg["k_prior"]), np.zeros(10), method="Powell",
                         options=dict(xtol=1e-3, ftol=1e-8, maxfev=5000))
            if np.isfinite(r.fun):
                best = best + r.x * sc
        c2, parts = J.chi2(best, data, cfg["geom"], per_epoch=True)
        out["map"] = dict(zip(J.NAMES, map(float, best))); out["map_derived"] = {k: float(v) for k, v in J.derived(best, cfg["geom"]).items()}
        out["map_chi2"] = float(c2); out["n_data"] = int(sum(e.n for e in data)); out["n_baseline_par"] = int(sum(e.order + 1 for e in data))
        out["map_chi2_white"] = float(sum(p * e.beta ** 2 for p, e in zip(parts, data)))
        out["epochs"] = [dict(kind=e.kind, epoch=e.epoch, sector=e.sector, product=e.product, n=e.n, order=e.order, rms_ppm=1e6 * e.sw, beta=e.beta,
                              chi2=float(p)) for e, p in zip(data, parts)]
        allres[name] = out
        cols = [fits.Column(name=n, format="D", array=flat[:, i]) for i, n in enumerate(J.NAMES)] + [fits.Column(name="lnp", format="D", array=lflat)]
        fits.BinTableHDU.from_columns(cols).writeto(os.path.join(HERE, f"chains_{name}.fits"), overwrite=True)
        s = out["summary"]
        print(f"\n=== {name}: acceptance {np.mean(accs):.2f}, max R-hat (ensemble means) {max(out['rhat_ensemble_means'].values()):.3f}, "
              f"max R-hat (walkers) {max(out['rhat_walkers'].values()):.3f}, max tau {max(out['autocorr_steps'].values()):.0f} steps, min N_eff {min(out['n_eff'].values()):.0f}")
        for k in ("T0", "T_ref", "P", "K_ppm", "peak_ppm", "Tch_h", "T14_ring_h", "ingress_ring_min", "b", "aR", "u1", "u2", "D_ppm", "occ_offset_min",
                  "occ_offset_geo_min", "ecosw", "esinw", "dur_ratio", "Tch_occ_h", "b_occ", "dens_1pq_solar", "inc_deg"):
            print(f"   {k:20s} {s[k]['median']:.6f}  -{s[k]['minus']:.6f} +{s[k]['plus']:.6f}   [95%: {s[k]['p2_5']:.5f} .. {s[k]['p97_5']:.5f}]")
        print(f"   corr(T0,P) = {out['corr_T0_P']:.3f}; corr(T_ref,P) = {out['corr_Tref_P']:.3f}; MAP chi2 = {c2:.1f} (white-noise chi2 {out['map_chi2_white']:.1f} for {out['n_data']} points)")
    json.dump(allres, open(fn, "w"), indent=1)

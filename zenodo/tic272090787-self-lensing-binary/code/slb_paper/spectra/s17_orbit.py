"""Orbit constraints from the three FEROS velocities.
Model: Keplerian RV(t) = gamma + K [cos(nu + omega) + e cos(omega)], period fixed to the TESS value, conjunction time with
the companion in front (nu + omega = pi/2) T_c = T_pulse + dt, e cos(omega) = k from TESS (+0.0005 +- 0.0003),
e sin(omega) = h with the Gaia DR3 prior.  Gaia prior: the validated Monte-Carlo draws of
harden/refute_A_orbit/data/mc_draws.fits (drawn in (a0, cos i, Omega, a1 sin i, e cos w, e sin w, lambda0, P), see orbit_mc.py
there), summarised as a joint Gaussian in (K1, gamma, k, h) and conditioned on the TESS value of k.
(gamma, K) are marginalised analytically for each (dt, h) on a grid, so the posteriors are exact for the Gaussian priors.
Fits: A  FEROS only (flat K, gamma), dt = 0;  B  FEROS + Gaia prior on (K, gamma, h), dt = 0  [adopted];
      C  FEROS + Gaia prior, dt free (flat);  D  FEROS only, flat K, gamma, dt free, h Gaia prior;
      O  opposite orientation (companion behind the star at the pulses), same priors as B.
Output: data/orbit_fit.json.   Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from astropy.io import fits
from common import *
rv = json.load(open(HERE + "/data/rv_final.json"))
t = np.array([e["bjd_tdb_mid"] for e in rv["epochs"]]); y = np.array([e["rv_bary"] for e in rv["epochs"]])
JITTER = 0.05                       # km/s, allowance for activity jitter of a spotted star with v sin i ~ 4 km/s
ZP_INSTR = 0.30                     # km/s, allowance for the FEROS(PHOENIX template) - Gaia RVS zero-point difference
# covariance of the three velocities: independent parts + common zero point (stat error of the epoch-3 reference + adopted systematic)
s_rel = np.array([rv["epochs"][0]["err_rel_to_epoch3"], rv["epochs"][1]["err_rel_to_epoch3"], 0.0])
s_ref = rv["nominal"]["rv3_sem"]
COV_REL = np.diag(s_rel**2 + JITTER**2) + s_ref**2*np.ones((3, 3))     # used for K, dt (a common offset is absorbed by gamma)
SYS_ABS = rv["sys_abs_adopted"]
print("RVs:", np.round(y, 3), " rel errors:", np.round(np.sqrt(np.diag(COV_REL)), 3), " common abs systematic:", SYS_ABS)

# ---- Gaia prior from the validated draws
D = fits.getdata("/PROJECT_ROOT/discovery/harden/refute_A_orbit/data/mc_draws.fits")
K_g = np.array(D["K1"], float); g_g = np.array(D["gam"], float); e_g = np.array(D["e"], float); w_g = np.radians(np.array(D["w_spec"], float))
k_g = e_g*np.cos(w_g); h_g = e_g*np.sin(w_g)
Xg = np.stack([K_g, g_g, k_g, h_g], axis=1); mu_g = Xg.mean(axis=0); C_g = np.cov(Xg.T)
sd_g = np.sqrt(np.diag(C_g))
print("Gaia prior (K1, gamma, e cos w, e sin w): mean", np.round(mu_g, 4), "sd", np.round(sd_g, 4))
print("   correlations:\n", np.round(C_g/np.outer(sd_g, sd_g), 3))
K_TESS, EK_TESS = 0.0005, 0.0003
# condition the Gaussian on k = K_TESS +- EK_TESS  (Kalman update with observation matrix [0,0,1,0])
Hm = np.array([[0, 0, 1.0, 0]]); S = Hm @ C_g @ Hm.T + EK_TESS**2; G = C_g @ Hm.T/S
mu_c = mu_g + (G*(K_TESS - mu_g[2])).ravel(); C_c = C_g - G @ Hm @ C_g
sd_c = np.sqrt(np.diag(C_c))
print("after conditioning on TESS e cos w = %.4f +- %.4f: mean" % (K_TESS, EK_TESS), np.round(mu_c, 4), "sd", np.round(sd_c, 4))

def kepler_E(M, e):
    E = M + e*np.sin(M)
    for _ in range(30): E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    return E
def shape(tt, tc, k, h, P=P_TESS):
    """cos(nu+omega) + e cos(omega) for conjunction (companion in front) at tc"""
    e = np.hypot(k, h); w = np.arctan2(h, k)
    nu_c = np.pi/2 - w; E_c = 2*np.arctan2(np.sqrt(1 - e)*np.sin(nu_c/2), np.sqrt(1 + e)*np.cos(nu_c/2)); M_c = E_c - e*np.sin(E_c)
    E = kepler_E(M_c + 2*np.pi*(tt - tc)/P, e)
    nu = 2*np.arctan2(np.sqrt(1 + e)*np.sin(E/2), np.sqrt(1 - e)*np.cos(E/2))
    return np.cos(nu + w) + e*np.cos(w)
ncyc = np.round((t - T0_TESS)/P_TESS).astype(int)       # nearest pulse to each epoch (only the phase matters: P is fixed)
TC0 = T0_TESS                                            # reference pulse; model is strictly periodic
sig_eph = np.hypot(ET0_TESS, np.median((t - T0_TESS)/P_TESS)*EP_TESS)
print("TESS pulse-ephemeris uncertainty at the FEROS epochs (T0 and P errors added in quadrature, conservative): %.4f d" % sig_eph)

def linear_post(dt, h, k, prior_mu=None, prior_cov=None, flip=False, cov=COV_REL):
    """Gaussian posterior of theta = (gamma, K) and log marginal likelihood for fixed (dt, h, k)."""
    s = shape(t, TC0 + dt + (0.5*P_TESS if flip else 0.0), k, h)
    A = np.stack([np.ones(3), s], axis=1); Ci = np.linalg.inv(cov)
    if prior_cov is None:
        F = A.T @ Ci @ A; b = A.T @ Ci @ y
        cov_p = np.linalg.inv(F); th = cov_p @ b; r = y - A @ th
        logm = -0.5*r @ Ci @ r + 0.5*np.log(np.linalg.det(cov_p))        # flat prior: up to a constant
    else:
        Pi = np.linalg.inv(prior_cov); F = A.T @ Ci @ A + Pi; b = A.T @ Ci @ y + Pi @ prior_mu
        cov_p = np.linalg.inv(F); th = cov_p @ b
        Sm = cov + A @ prior_cov @ A.T; r = y - A @ prior_mu
        logm = -0.5*r @ np.linalg.inv(Sm) @ r - 0.5*np.log(np.linalg.det(Sm))
    chi2 = float((y - A @ th) @ Ci @ (y - A @ th))
    return th, cov_p, logm, chi2

def run(name, use_prior, dt_free, flip=False, h_prior="gaia", k_sigma=EK_TESS, verbose=True):
    # prior on (gamma, K | h): from the conditioned Gaussian over (K, gamma, k, h) -> reorder to (gamma, K, h)
    idx = [1, 0, 3]; m3 = mu_c[idx]; C3 = C_c[np.ix_(idx, idx)].copy()
    C3[0, 0] += ZP_INSTR**2 + SYS_ABS**2                        # instrument zero point + own absolute systematic act on gamma only
    hs = m3[2] + np.sqrt(C3[2, 2])*np.linspace(-4.5, 4.5, 91) if h_prior == "gaia" else np.linspace(-0.12, 0.12, 121)
    ph = np.exp(-0.5*((hs - m3[2])/np.sqrt(C3[2, 2]))**2) if h_prior == "gaia" else np.ones(len(hs))
    dts = np.arange(-4.0, 4.0001, 0.004) if dt_free else np.array([0.0])
    W = np.zeros((len(dts), len(hs))); TH = np.zeros((len(dts), len(hs), 2)); CV = np.zeros((len(dts), len(hs), 2, 2)); CH = np.zeros((len(dts), len(hs)))
    for a, dt in enumerate(dts):
        for b, h in enumerate(hs):
            if use_prior:
                # prior of (gamma, K) conditional on h
                pm = m3[:2] + C3[:2, 2]/C3[2, 2]*(h - m3[2]); pc = C3[:2, :2] - np.outer(C3[:2, 2], C3[:2, 2])/C3[2, 2]
                th, cv, lm, c2 = linear_post(dt, h, K_TESS, pm, pc, flip)
            else:
                th, cv, lm, c2 = linear_post(dt, h, K_TESS, None, None, flip)
            W[a, b] = lm + np.log(ph[b] + 1e-300); TH[a, b] = th; CV[a, b] = cv; CH[a, b] = c2
    lmax = W.max(); Wn = np.exp(W - lmax); Z = Wn.sum()
    logZ = lmax + np.log(Z*(dts[1] - dts[0] if dt_free else 1.0)*(hs[1] - hs[0]))
    p = Wn/Z
    def mom(val, var=None):
        m = np.sum(p*val); v = np.sum(p*((val - m)**2 + (var if var is not None else 0.0)))
        return float(m), float(np.sqrt(v))
    g_m, g_s = mom(TH[..., 0], CV[..., 0, 0]); K_m, K_s = mom(TH[..., 1], CV[..., 1, 1])
    h_m, h_s = mom(np.broadcast_to(hs, W.shape)); 
    res = dict(name=name, gamma=g_m, gamma_err=g_s, K1=K_m, K1_err=K_s, esinw=h_m, esinw_err=h_s, logZ=float(logZ), chi2_min=float(CH.min()),
               chi2_at_map=float(CH.flat[np.argmax(W)]))
    if dt_free:
        d_m, d_s = mom(np.broadcast_to(dts[:, None], W.shape)); pd_ = p.sum(axis=1); cdf = np.cumsum(pd_)
        q = [float(np.interp(x, cdf, dts)) for x in (0.0013499, 0.02275, 0.15865, 0.5, 0.84135, 0.97725, 0.99865)]
        res.update(dt=d_m, dt_err=d_s, dt_quantiles=q, dt_err_incl_ephemeris=float(np.hypot(d_s, sig_eph)), dt_hours=d_m*24, dt_err_hours=d_s*24,
                   corr_dt_K=float(np.sum(p*(np.broadcast_to(dts[:, None], W.shape) - d_m)*(TH[..., 1] - K_m))/(d_s*K_s)))
    resid = None
    # residuals at the posterior-mean parameters
    s = shape(t, TC0 + (res.get("dt", 0.0)) + (0.5*P_TESS if flip else 0.0), K_TESS, h_m); res["resid"] = (y - g_m - K_m*s).tolist()
    if verbose:
        print(f"[{name}] gamma = {g_m:.3f} +- {g_s:.3f}  K1 = {K_m:.3f} +- {K_s:.3f}  e sin w = {h_m:+.4f} +- {h_s:.4f}" + (f"  dt = {res['dt']:+.4f} +- {res['dt_err']:.4f} d ({res['dt_hours']:+.2f} +- {res['dt_err_hours']:.2f} h); corr(dt,K) {res['corr_dt_K']:+.2f}" if dt_free else "") + f"  chi2(MAP) {res['chi2_at_map']:.2f}  logZ {logZ:.2f}  resid {np.round(res['resid'], 3)}")
    return res
out = dict(inputs=dict(t_bjd=t.tolist(), rv=y.tolist(), cov_rel=COV_REL.tolist(), jitter=JITTER, zp_instr=ZP_INSTR, sys_abs=SYS_ABS, P=P_TESS, T0=T0_TESS, ecosw=K_TESS, ecosw_err=EK_TESS),
           gaia_prior=dict(order=["K1", "gamma", "ecosw", "esinw"], mean=mu_g.tolist(), sd=sd_g.tolist(), mean_cond=mu_c.tolist(), sd_cond=sd_c.tolist()))
out["A_feros_only_dt0"] = run("A FEROS only, dt=0, h Gaia prior", False, False)
out["B_feros_gaia_dt0"] = run("B FEROS + Gaia prior, dt=0 (adopted)", True, False)
out["C_feros_gaia_dtfree"] = run("C FEROS + Gaia prior, dt free", True, True)
out["D_feros_only_dtfree"] = run("D FEROS only, dt free, h Gaia prior", False, True)
out["E_feros_only_dt0_hflat"] = run("E FEROS only, dt=0, h flat in +-0.12", False, False, h_prior="flat")
out["O_opposite"] = run("O opposite orientation, FEROS + Gaia prior, dt=0", True, False, flip=True)
# ---- how strongly is the opposite orientation excluded?
B, O = out["B_feros_gaia_dt0"], out["O_opposite"]
pred_front = B["gamma"] + B["K1"]*shape(t, TC0, K_TESS, B["esinw"])
pg = mu_c[1] + mu_c[0]*shape(t, TC0, K_TESS, mu_c[3]); po = mu_c[1] + mu_c[0]*shape(t, TC0 + 0.5*P_TESS, K_TESS, mu_c[3])
# prediction covariance of the Gaia-prior curve at the three epochs (K, gamma, h uncertainties + zero point), by Monte Carlo from the conditioned Gaussian
rng = np.random.default_rng(3); smp = rng.multivariate_normal(mu_c, C_c, 20000)
def predcov(flip):
    pr = np.array([s_[1] + s_[0]*shape(t, TC0 + (0.5*P_TESS if flip else 0), K_TESS, s_[3]) for s_ in smp[:4000]])
    return pr.mean(axis=0), np.cov(pr.T) + COV_REL + (ZP_INSTR**2 + SYS_ABS**2)*np.ones((3, 3))
mf, Cf = predcov(False); mo, Co = predcov(True)
chi2_f = float((y - mf) @ np.linalg.inv(Cf) @ (y - mf)); chi2_o = float((y - mo) @ np.linalg.inv(Co) @ (y - mo))
out["orientation"] = dict(pred_companion_in_front=mf.tolist(), pred_companion_behind=mo.tolist(), obs=y.tolist(),
                          chi2_front_3dof=chi2_f, chi2_behind_3dof=chi2_o, delta_chi2=chi2_o - chi2_f, ln_bayes_factor_front_vs_behind=B["logZ"] - O["logZ"],
                          K_signed_over_sigma_feros_only=out["A_feros_only_dt0"]["K1"]/out["A_feros_only_dt0"]["K1_err"],
                          equivalent_sigma_behind=float(np.sqrt(chi2_o)))
print(f"prediction (Gaia prior, TESS phase) companion in front: {np.round(mf, 2)}; behind: {np.round(mo, 2)}; observed {np.round(y, 2)}")
print(f"chi2 (3 dof, incl. prior prediction covariance and zero-point allowance): front {chi2_f:.2f}, behind {chi2_o:.0f}; ln Bayes factor {B['logZ'] - O['logZ']:.0f}; FEROS-only K/sigma = {out['orientation']['K_signed_over_sigma_feros_only']:.0f}")
# ---- comparison with Gaia alone
out["K1_gaia_alone"] = dict(value=float(mu_g[0]), err=float(sd_g[0])); out["gamma_gaia_alone"] = dict(value=float(mu_g[1]), err=float(sd_g[1]))
A = out["A_feros_only_dt0"]
out["K1_improvement"] = dict(feros_only_minus_gaia=A["K1"] - float(mu_g[0]), sigma_of_difference=float(np.hypot(A["K1_err"], sd_g[0])),
                             nsig=float((A["K1"] - mu_g[0])/np.hypot(A["K1_err"], sd_g[0])), error_ratio_gaia_over_combined=float(sd_g[0]/B["K1_err"]))
out["gamma_feros_minus_gaia"] = dict(diff=A["gamma"] - float(mu_g[1]), err_stat=float(np.hypot(A["gamma_err"], sd_g[1])), err_with_zero_points=float(np.sqrt(A["gamma_err"]**2 + sd_g[1]**2 + ZP_INSTR**2 + SYS_ABS**2)))
print("K1: Gaia alone %.3f +- %.3f | FEROS only (TESS phase, Gaia e sin w) %.3f +- %.3f | combined %.3f +- %.3f" % (mu_g[0], sd_g[0], A["K1"], A["K1_err"], B["K1"], B["K1_err"]))
print("gamma: Gaia %.3f +- %.3f | FEROS only %.3f +- %.3f (+- %.2f abs. systematic) | diff %+.3f" % (mu_g[1], sd_g[1], A["gamma"], A["gamma_err"], SYS_ABS, A["gamma"] - mu_g[1]))
# sensitivity of K1 to e sin w (FEROS only, dt = 0)
hh = np.array([-0.02, 0.0, 0.02, 0.04]); kk = [linear_post(0.0, h, K_TESS)[0][1] for h in hh]
out["dK1_d_esinw"] = float(np.polyfit(hh, kk, 1)[0]); print("dK1/d(e sin w) = %.2f km/s per unit; K1 at h =" % out["dK1_d_esinw"], dict(zip(hh.tolist(), np.round(kk, 3))))
json.dump(out, open(HERE + "/data/orbit_fit.json", "w"), indent=1)

"""Tests of the light-curve model (slb_model.py).  Writes model_tests.json and prints a summary.
 1. Source-plane integration against the closed form for a uniform disc with the lens at the centre
    (Witt & Mao 1994: A = sqrt(1 + 4 rho^2)), with and without the opaque lens disc.
 2. Source-plane integration against an independent image-plane integration of the lens equation (inverse ray shooting on a
    polar grid) for limb-darkened sources, lens inside, on and outside the limb.
 3. Tabulated fast model against the exact integration at random (z, rho, u1, u2).
 4. Size of the corrections to the small-R_E formula K I(z)/<I> (Agol 2003).
 5. Straight-chord approximation against a full Kepler orbit; conjunction-time offset formula against Kepler's equation.
 6. Convergence of the quadrature.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import slb_model as M

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
rng = np.random.default_rng(7)

# ---- 1. closed forms, uniform source, lens at the centre
rows = []
for rho in (0.01, 0.0237, 0.05, 0.2):
    num = M.exact_excess([0.0], rho, 0.0, 0.0, 0.0)[0]
    ex = np.sqrt(1 + 4 * rho ** 2) - 1
    rwd = 0.58 * rho
    num2 = M.exact_excess([0.0], rho, rwd, 0.0, 0.0)[0]
    rm = 0.5 * (np.sqrt(1 + 4 * rho ** 2) - 1)
    ex2 = ex - (rwd ** 2 - rm ** 2)
    img = M.image_plane_excess([0.0], rho, rwd, 0.0, 0.0)[0]
    rows.append(dict(rho=rho, source_plane=num, witt_mao=ex, rel_err=(num - ex) / ex, source_plane_opaque=num2, closed_opaque=ex2,
                     rel_err_opaque=(num2 - ex2) / ex2, image_plane_opaque=img, rel_err_image=(img - ex2) / ex2))
    print(f"rho={rho:.4f}: source-plane {num:.9e} vs Witt-Mao {ex:.9e} (rel {(num-ex)/ex:+.1e}); with opaque disc {num2:.9e} vs closed form {ex2:.9e}"
          f" (rel {(num2-ex2)/ex2:+.1e}); image-plane {img:.9e} (rel {(img-ex2)/ex2:+.1e})")
out["closed_form"] = rows

# ---- 2. source plane versus image plane, limb darkened
rho, rwd, u1, u2 = 0.0237, 0.0138, 0.35, 0.25
K = 2 * rho ** 2 - rwd ** 2
zs = np.array([0.0, 0.3, 0.58, 0.8, 0.9, 0.95, 1 - 4 * rho, 1 - 2 * rho, 1 - rho, 1 - 0.5 * rho, 1.0, 1 + 0.5 * rho, 1 + rho, 1 + 2 * rho, 1 + 4 * rho, 1.2])
t0 = time.time(); a = M.exact_excess(zs, rho, rwd, u1, u2, nphi=2880, nr=96); ta = time.time() - t0
t0 = time.time(); b = M.image_plane_excess(zs, rho, rwd, u1, u2); tb = time.time() - t0
simple = K * M.ld_profile(zs, u1, u2)
print(f"\nrho={rho}, rwd={rwd}, u=({u1},{u2}), K={K*1e6:.1f} ppm   [source-plane {ta:.1f} s, image-plane {tb:.1f} s]")
print("     z      source-plane   image-plane    diff/K      K*I(z)/<I>   (exact-simple)/K")
cmp = []
for z, x, y, s in zip(zs, a, b, simple):
    print(f"  {z:7.4f}  {x*1e6:11.4f}  {y*1e6:11.4f}  {(x-y)/K:+.2e}  {s*1e6:11.4f}  {(x-s)/K:+.4f}")
    cmp.append(dict(z=float(z), source_plane_ppm=float(x * 1e6), image_plane_ppm=float(y * 1e6), diff_over_K=float((x - y) / K),
                    agol_simple_ppm=float(s * 1e6), exact_minus_simple_over_K=float((x - s) / K)))
out["source_vs_image_plane"] = dict(rho=rho, rwd=rwd, u1=u1, u2=u2, K_ppm=K * 1e6, rows=cmp, max_abs_diff_over_K=float(np.max(np.abs(a - b)) / K))
print(f"  max |source-plane - image-plane| / K = {np.max(np.abs(a-b))/K:.2e}")
# a second configuration: larger rho, different LD, no opaque disc
rho2, u1b, u2b = 0.05, 0.6, 0.1
zs2 = np.array([0.0, 0.5, 0.9, 0.97, 1.0, 1.05])
a2 = M.exact_excess(zs2, rho2, 0.2 * rho2, u1b, u2b, nphi=2880, nr=96); b2 = M.image_plane_excess(zs2, rho2, 0.2 * rho2, u1b, u2b)
K2 = 2 * rho2 ** 2 - (0.2 * rho2) ** 2
out["source_vs_image_plane_2"] = dict(rho=rho2, rwd=0.2 * rho2, u1=u1b, u2=u2b, max_abs_diff_over_K=float(np.max(np.abs(a2 - b2)) / K2))
print(f"  second configuration (rho=0.05, rwd=0.01, u=(0.6,0.1)): max |diff|/K = {np.max(np.abs(a2-b2))/K2:.2e}")

# ---- 3. table versus exact
tab = M.PulseTable(w=0.58, cache=os.path.join(HERE, "cache", "pulse_table_w058.fits"))
errs = []
for _ in range(40):
    r = rng.uniform(0.0185, 0.030); uu1 = rng.uniform(0.2, 0.5); uu2 = rng.uniform(0.1, 0.4)
    z = np.r_[rng.uniform(0, 1.0, 6), 1 + r * rng.uniform(-6, 6, 6)]
    Kt = (2 - 0.58 ** 2) * r * r
    ex = M.exact_excess(z, r, 0.58 * r, uu1, uu2, nphi=1440, nr=64) / Kt
    tb_ = tab.shape(z, Kt, uu1, uu2)
    errs.append(np.max(np.abs(ex - tb_)))
out["table_vs_exact_max_abs_shape_error"] = float(np.max(errs)); out["table_vs_exact_median_abs_shape_error"] = float(np.median(errs))
print(f"\ntable versus exact (40 random parameter sets, 12 z each): max |shape error| = {np.max(errs):.2e}, median {np.median(errs):.2e} (shape is O(1))")

# ---- 4. corrections to the simple formula along a chord, and effect of the opaque-disc fraction w
b_imp = 0.58
x = np.linspace(-1.2, 1.2, 4801)
z = np.sqrt(x * x + b_imp * b_imp)
Kn = (2 - 0.58 ** 2) * 0.0237 ** 2
sh = tab.shape(z, Kn, 0.35, 0.25); si = M.agol_simple(z, 0.35, 0.25)
inside = np.abs(x) < np.sqrt(1 - b_imp ** 2) - 3 * 0.0237
out["simple_formula"] = dict(max_abs_dev_interior=float(np.max(np.abs(sh - si)[inside])), dev_at_centre=float((sh - si)[len(x) // 2]),
                             integral_ratio=float(np.trapezoid(sh, x) / np.trapezoid(si, x)), peak_ratio=float(sh.max() / si.max()))
print(f"exact / simple (b=0.58, rho=0.0237): peak ratio {sh.max()/si.max():.4f}, integral ratio {np.trapezoid(sh,x)/np.trapezoid(si,x):.4f}, "
      f"max |dev| in the interior {np.max(np.abs(sh-si)[inside]):.4f}")
# ingress width: time (in units of tau) between 10 % and 90 % of the plateau edge value
edge = sh[np.argmin(np.abs(np.abs(x) - (np.sqrt(1 - b_imp ** 2) - 4 * 0.0237)))]
xi = x[x < 0]; shi = sh[x < 0]
x10 = xi[np.argmax(shi > 0.1 * edge)]; x90 = xi[np.argmax(shi > 0.9 * edge)]
out["ingress_10_90_in_tau"] = float(x90 - x10)
print(f"  10-90 % rise of the ingress: {x90-x10:.4f} tau  (2 rho / sqrt(1-b^2) = {2*0.0237/np.sqrt(1-b_imp**2):.4f})")
for w in (0.45, 0.70):
    tw = M.PulseTable(w=w, rhos=[0.020, 0.0237, 0.028], nphi=720, nr=48)
    rho_w = np.sqrt(Kn / (2 - w * w))
    shw = tw.shape(z, Kn, 0.35, 0.25)
    out[f"shape_change_w{w}"] = float(np.max(np.abs(shw - sh)))
    print(f"  opaque-disc ratio w = R_WD/R_E = {w}: max |shape change| vs w=0.58 at the same K: {np.max(np.abs(shw-sh)):.4f} (confined to the limb crossing)")

# ---- 5. orbit: straight chord versus Kepler; conjunction offset
def kepler_xyz(t, P, aR, inc, e, w, tperi):
    Mm = 2 * np.pi * (t - tperi) / P
    E = Mm.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - Mm) / (1 - e * np.cos(E))
    f = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    r = aR * (1 - e * np.cos(E))
    X = -r * np.cos(w + f); Y = -r * np.sin(w + f) * np.cos(inc); Z = r * np.sin(w + f) * np.sin(inc)
    return X, Y, Z, f

P, aR, b0 = 79.6028, 99.5, 0.58
worst = 0.0; worst_dt = 0.0
for (h, k) in ((0.0, 0.0), (0.00046, 0.02), (0.00046, -0.03), (0.02, 0.02), (-0.05, 0.1)):
    e = np.hypot(h, k); w = np.arctan2(k, h) if e > 0 else 0.0
    tau_p, bp, tau_o, bo, dt = M.conj_geometry(P, aR, b0, h, k)
    cosi = b0 / aR * (1 + k) / (1 - e * e)
    inc = np.arccos(cosi)
    # time of periastron such that the pulse conjunction (f = pi/2 - w) is at t = 0
    fp = 0.5 * np.pi - w
    Ep = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(fp / 2), np.sqrt(1 + e) * np.cos(fp / 2))
    tperi = -(Ep - e * np.sin(Ep)) * P / (2 * np.pi)
    for (tc, tau, bb, sgn) in ((0.0, tau_p, bp, +1), (dt, tau_o, bo, -1)):
        tt = tc + np.linspace(-0.15, 0.15, 2001)
        X, Y, Z, f = kepler_xyz(tt, P, aR, inc, e, w, tperi)
        zk = np.hypot(X, Y)
        zl = np.sqrt(((tt - tc) / tau) ** 2 + bb ** 2)
        m = zl < 1.1
        worst = max(worst, np.max(np.abs(zk - zl)[m]))
        tmin = tt[np.argmin(zk)]
        worst_dt = max(worst_dt, abs(tmin - tc))
        assert np.all(sgn * Z[m] > 0)
    print(f"  (e cos w, e sin w)=({h},{k}): occ-pulse - P/2 = {(dt-P/2)*1440:+.3f} min; first-order (P/pi) 2 e cos w = {P/np.pi*2*h*1440:+.3f} min")
out["straight_chord_max_error_R1"] = float(worst); out["straight_chord_max_midtime_error_s"] = float(worst_dt * 86400)
print(f"straight-chord approximation versus Kepler: max |dz| = {worst:.2e} R1 inside the events; mid-time error <= {worst_dt*86400:.2f} s (grid step {0.3/2000*86400:.1f} s)")
out["ltt_delay_min"] = M.ltt_delay_days(0.419, 0.94, 0.610) * 1440
print(f"light-travel delay of the occultation for a=0.419 AU, M1=0.94, M2=0.61: {out['ltt_delay_min']:.3f} min")

# ---- 6. quadrature convergence of the exact integration
ref = M.exact_excess(zs, rho, rwd, u1, u2, nphi=5760, nr=128)
for nphi, nr in ((360, 32), (720, 48), (1440, 64), (2880, 96)):
    v = M.exact_excess(zs, rho, rwd, u1, u2, nphi=nphi, nr=nr)
    print(f"  nphi={nphi}, nr={nr}: max |change|/K vs (5760,128) = {np.max(np.abs(v-ref))/K:.2e}")
    out[f"convergence_{nphi}_{nr}"] = float(np.max(np.abs(v - ref)) / K)
json.dump(out, open(os.path.join(HERE, "model_tests.json"), "w"), indent=1)

# ---- 7. the ensemble sampler on a known target: correlated 10-D Gaussian (means, standard deviations, correlations, R-hat)
import slb_joint as J
nd = 10
rs = np.random.default_rng(99)
A = rs.normal(size=(nd, nd)); C = A @ A.T + nd * np.eye(nd); sd = np.sqrt(np.diag(C)); mu = np.arange(nd, dtype=float)
Ci = np.linalg.inv(C)
lnp = lambda x: -0.5 * (x - mu) @ Ci @ (x - mu)
chains = []
for seed in range(4):
    rr = np.random.default_rng(seed)
    ch, lch, acc = J.ensemble(lnp, mu + 0.1 * rr.normal(size=(40, nd)), 16000, rr, thin=10)      # same length and thinning as the science runs
    chains.append(ch[400:])
chains = np.array(chains)
flat = chains.reshape(-1, nd)
rhat = J.gelman_rubin(chains.mean(axis=2))
err_mean = np.max(np.abs(flat.mean(axis=0) - mu) / sd); err_sd = np.max(np.abs(flat.std(axis=0) / sd - 1))
corr_true = C / np.outer(sd, sd); corr_est = np.corrcoef(flat.T)
tau = max(J.autocorr_time(chains[0].mean(axis=1)[:, i]) for i in range(nd)) * 10
out["sampler_test"] = dict(max_mean_error_in_sigma=float(err_mean), max_sd_relative_error=float(err_sd), max_corr_error=float(np.max(np.abs(corr_est - corr_true))),
                           max_rhat=float(rhat.max()), acceptance=float(acc), autocorr_steps=float(tau))
print(f"\nensemble sampler on a correlated 10-D Gaussian: max |mean error| = {err_mean:.3f} sigma, max |sd error| = {100*err_sd:.1f} %, max |corr error| = {np.max(np.abs(corr_est-corr_true)):.3f}, "
      f"max R-hat = {rhat.max():.3f}, acceptance {acc:.2f}, autocorrelation {tau:.0f} steps")
json.dump(out, open(os.path.join(HERE, "model_tests.json"), "w"), indent=1)

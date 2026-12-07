"""Model-independent limit on the duration of the pulse ingress/egress.
The lensing shape is replaced by  K I(z)/<I> x ramp(z),  ramp = clip((1 + w - z)/(2 w), 0, 1): a linear limb crossing of
half-width w (in stellar radii) instead of the Einstein-ring crossing (for which w ~ rho = 0.023).  Profile likelihood over w
with K, the chord duration and the reference time re-optimised (b, limb darkening, period fixed at the joint MAP of
configuration b_aRprior), on the 11 pulse epochs of the main sample.  The ingress duration is T_in = 2 w tau / sqrt(1-b^2).
Output: ingress.json
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
import slb_joint as J, slb_model as M
from slb_common import HERE

JF = json.load(open(os.path.join(HERE, os.environ.get("SLB_JF", "joint_fit.json"))))["b_aRprior"]
th = np.array([JF["map"][k] for k in J.NAMES])
p0 = J.unpack(th, "aR")
data = [e for e in J.build(exclude=[("occ", 27.5)]) if e.kind == "pulse"]
b = p0["b"]; u1, u2 = p0["u1"], p0["u2"]
tau0 = p0["tau_p"]


def chi2(par, w):
    dT, K, sc = par
    tau = tau0 * sc
    tot = 0.0
    for e in data:
        tc = p0["T_ref"] + dT + (e.epoch - J.N_REF) * p0["P"]
        z = np.sqrt(((e.tsub - tc) / tau) ** 2 + b * b)
        mu = np.sqrt(np.clip(1 - np.minimum(z, 1.0) ** 2, 0, 1))
        prof = (1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / M.ld_norm(u1, u2)
        ramp = np.clip((1 + w - z) / (2 * w), 0, 1) if w > 0 else (z < 1).astype(float)
        m = (K * 1e-6 * prof * ramp).mean(axis=1)
        qm = e.Qe.T @ m
        tot += (e.yp2 - 2 * (e.ype @ m) + m @ m - qm @ qm) / e.sig ** 2
    return tot


ws = np.r_[0.002, np.arange(0.01, 0.301, 0.01)]
prof = []
x0 = np.array([0.0, p0["K"] * 1e6, 1.0])
for w in ws:
    r = minimize(lambda x: chi2(x, w), x0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-4, maxiter=2000))
    prof.append((w, r.fun, r.x[0], r.x[1], r.x[2]))
    x0 = r.x
prof = np.array(prof)
c = prof[:, 1] - prof[:, 1].min()
like = np.exp(-0.5 * c)
cdf = np.cumsum(like * np.gradient(ws)); cdf /= cdf[-1]
w95 = float(np.interp(0.95, cdf, ws)); w68 = float(np.interp(0.68, cdf, ws))
wbest = float(ws[np.argmin(c)])
tin = lambda w, sc=1.0: 2 * w * tau0 * sc / np.sqrt(1 - b * b) * 1440          # minutes
dchi_lim = float(np.interp(3.84, c[np.argmin(c):], ws[np.argmin(c):])) if c[-1] > 3.84 else float("nan")
out = dict(b_fixed=b, tau_h=tau0 * 24, w_grid=ws.tolist(), dchi2=c.tolist(), w_best=wbest, ingress_best_min=float(tin(wbest)),
           w_upper_95_flat_prior=w95, ingress_upper_95_min=float(tin(w95)), w_upper_68=w68, ingress_upper_68_min=float(tin(w68)),
           w_dchi2_3p84=dchi_lim, ingress_dchi2_3p84_min=float(tin(dchi_lim)) if np.isfinite(dchi_lim) else None,
           expected_w_einstein_ring=float(np.sqrt(p0["K"] / (2 - 0.58 ** 2))), expected_ingress_min=float(JF["map_derived"]["ingress_ring_min"]),
           dchi2_sharp_vs_best=float(c[0]), note="ingress = duration of the linear limb crossing, 2 w tau / sqrt(1 - b^2)")
json.dump(out, open(os.path.join(HERE, "ingress.json"), "w"), indent=1)
print(f"best w = {wbest:.3f} (ingress {tin(wbest):.1f} min); delta chi2 of a sharp edge {c[0]:.2f}; 95 % upper limit (flat prior in w): w < {w95:.3f} -> ingress < {tin(w95):.1f} min;"
      f" delta chi2 = 3.84 at w = {dchi_lim:.3f} -> {tin(dchi_lim):.1f} min; expected for the Einstein ring: w = {out['expected_w_einstein_ring']:.4f}, {out['expected_ingress_min']:.1f} min")
for w_, c_ in zip(ws[::3], c[::3]):
    print(f"   w = {w_:.3f}  T_in = {tin(w_):5.1f} min  delta chi2 = {c_:.2f}")

# ---------------------------------------------------------------------------------------------------------------------
# Symmetry of the pulse: separate amplitudes for the first and the second half of the chord (same MAP shape, same baselines).
# Lensing by a compact companion is symmetric about mid-pulse; a significant difference would point to something else
# (or to starspots under the chord).  Errors: beta-inflated white noise; null: the same statistic with a symmetric pulse
# injected at event-free trial centres of the same sectors.
import slb_data as D, slb_fit as F
tab = F.table()
rng = np.random.default_rng(4)


def half_templates(e_t, tc, exp_d):
    off = M.subsample_offsets(exp_d)
    tt = e_t[:, None] + off[None, :] - tc
    z = np.sqrt((tt / p0["tau_p"]) ** 2 + b * b)
    s = tab.shape(z.ravel(), p0["K"], u1, u2).reshape(z.shape)
    return (s * (tt < 0)).mean(axis=1), (s * (tt >= 0)).mean(axis=1)


def half_fit(t, y, Q, tc, exp_d, sig):
    h1, h2 = half_templates(t, tc, exp_d)
    X = np.column_stack([h1 - Q @ (Q.T @ h1), h2 - Q @ (Q.T @ h2)])
    yp = y - Q @ (Q.T @ y)
    cov = np.linalg.inv(X.T @ X) * sig ** 2
    co = cov @ (X.T @ yp) / sig ** 2
    d = co[1] - co[0]
    ed = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    return co[0], co[1], d, ed


rows = []; num = den = 0.0; null_d = {}
centres = F.all_event_centres()
for e in data:
    tc = p0["T_ref"] + (e.epoch - J.N_REF) * p0["P"]
    a1, a2, d, ed = half_fit(e.t, e.y, e.Q, tc, e.exp_d, e.sig)
    rows.append(dict(epoch=e.epoch, sector=e.sector, first_half_ppm=1e6 * a1, second_half_ppm=1e6 * a2, diff_ppm=1e6 * d, err_ppm=1e6 * ed))
    num += d / ed ** 2; den += 1 / ed ** 2
    s = D.series(e.sector, e.product); g = s["good"]; ts, fs = s["t"][g], s["f"][g]
    nd = []
    for c in np.arange(ts.min() - e.lo, ts.max() - e.hi, 0.25):
        if np.min(np.abs(centres - c)) < 0.5 or not F.coverage_ok(ts, c, e.lo, e.hi, F.NOM["chord_h"] / 24):
            continue
        m = (ts > c + e.lo) & (ts < c + e.hi)
        tt = ts[m]
        h1, h2 = half_templates(tt, c, e.exp_d)
        yy = fs[m] + p0["K"] * (h1 + h2)
        Qi, _ = np.linalg.qr(F.poly_design(tt - c, e.order))
        nd.append(half_fit(tt, yy, Qi, c, e.exp_d, e.sig)[2:])
    null_d[e.epoch] = np.array(nd)
dmean, derr = num / den, 1 / np.sqrt(den)
# combined null: one null trial per epoch, 2x10^5 draws
N = 200000
nn = np.zeros(N); dd = np.zeros(N)
for e, r in zip(data, rows):
    arr = null_d[e.epoch]
    j = rng.integers(0, len(arr), N)
    nn += arr[j, 0] / arr[j, 1] ** 2; dd += 1 / arr[j, 1] ** 2
null_comb = nn / dd
chi2_h = float(sum(((r["diff_ppm"] - 1e6 * dmean) / r["err_ppm"]) ** 2 for r in rows))
out["asymmetry"] = dict(second_minus_first_half_ppm=float(1e6 * dmean), err_ppm=float(1e6 * derr), z=float(dmean / derr), null_std_ppm=float(1e6 * null_comb.std()),
                        null_mean_ppm=float(1e6 * null_comb.mean()), z_empirical=float((dmean - null_comb.mean()) / null_comb.std()),
                        p_two_sided_empirical=float(np.mean(np.abs(null_comb - null_comb.mean()) >= abs(dmean - null_comb.mean()))),
                        chi2_between_epochs=chi2_h, dof=len(rows) - 1, per_epoch=rows,
                        relative_to_K=float(dmean / p0["K"]))
json.dump(out, open(os.path.join(HERE, "ingress.json"), "w"), indent=1)
print(f"\nasymmetry (second half minus first half of the pulse): {1e6*dmean:+.0f} +- {1e6*derr:.0f} ppm ({dmean/derr:+.1f} sigma formal); null scatter {1e6*null_comb.std():.0f} ppm -> "
      f"{(dmean-null_comb.mean())/null_comb.std():+.1f} sigma empirical, two-sided p = {out['asymmetry']['p_two_sided_empirical']:.3f}; chi2 between epochs {chi2_h:.1f}/{len(rows)-1}")
for r in rows:
    print(f"   n={r['epoch']:4.0f} S{r['sector']}: first {r['first_half_ppm']:6.0f}  second {r['second_half_ppm']:6.0f}  diff {r['diff_ppm']:+6.0f} +- {r['err_ppm']:.0f}")

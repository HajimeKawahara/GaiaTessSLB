"""Shared helpers for the occultation-robustness checks (lightcurve_v2).  Imports the existing modules of ../lightcurve
read-only; nothing in that folder is written.  All numbers: MAP shape of configuration b_aRprior (joint_fit.json)."""
import sys, os, json
LC = "/PROJECT_ROOT/discovery/slb_paper/lightcurve"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LC)
import numpy as np
import slb_common as C, slb_data as D, slb_fit as F, slb_model as M, slb_joint as J
from scipy.optimize import minimize
from scipy import stats

JF = json.load(open(os.path.join(LC, "joint_fit.json")))
TH_MAP = np.array([JF["b_aRprior"]["map"][k] for k in J.NAMES])
P_MAP = J.unpack(TH_MAP, "aR")
TAB = F.table()
AR0, AR0_SIG = C.scale()["aR"]
MAIN_EXCLUDE = [("occ", 27.5)]
CHORD = F.NOM["chord_h"] / 24.0
K_PER_PPM = 283.6892538763459 / 50.0          # star_wd/data/log_s06.txt: dTeff_per_50ppm


def shape(kind, t, tc, exp_d, p=P_MAP):
    """unit-amplitude MAP model shape (positive), exposure-integrated (identical to s10/s11)"""
    off = M.subsample_offsets(exp_d)
    if kind == "pulse":
        x = (t[:, None] + off[None, :] - tc) / p["tau_p"]
        return TAB.shape(np.sqrt(x * x + p["b"] ** 2).ravel(), p["K"], p["u1"], p["u2"]).reshape(x.shape).mean(axis=1)
    x = (t[:, None] + off[None, :] - tc) / p["tau_o"]
    return M.disc_overlap_fraction(np.sqrt(x * x + p["bo"] ** 2).ravel(), J.RWD).reshape(x.shape).mean(axis=1)


def t_pred(kind, epn, p=P_MAP):
    return p["T_ref"] + (epn - J.N_REF) * p["P"] if kind == "pulse" else p["T_ref"] + (epn - 0.5 - J.N_REF) * p["P"] + p["dt_oc"]


def stat(kind, t, f, tc, exp_d, lo, hi, fixed=None, tmpl="map"):
    """the statistic of s11: template at fixed time + polynomial baseline; order by BIC (fixed=None) or fixed"""
    m = (t > tc + lo - 0.02) & (t < tc + hi + 0.02)
    tm = np.zeros(len(t))
    if tmpl == "map":
        tm[m] = shape(kind, t[m], tc, exp_d)
    else:
        tm[m] = (F.pulse_template if kind == "pulse" else F.occ_template)(t[m], tc, exp_d)
    return F.best_order_fit(t, f, tc, tm, lo, hi, sign=1.0 if kind == "pulse" else -1.0, fixed=fixed)


def masked_order(t, f, tc, lo, hi, half=0.5 * CHORD + 0.03, orders=(0, 1, 2, 3, 4)):
    """baseline order by BIC of a polynomial-only fit to the out-of-event cadences (event masked: |t - tc| < half)"""
    m = (t > tc + lo) & (t < tc + hi) & np.isfinite(f) & (np.abs(t - tc) > half)
    x = t[m] - tc; y = f[m]
    best = None
    for o in orders:
        if m.sum() <= o + 4:
            continue
        X = F.poly_design(x, o)
        keep = np.ones(len(x), bool)
        for _ in range(3):
            co, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
            res = y - X @ co
            s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
            new = np.abs(res) < 5.0 * max(s, 1e-12)
            if new.sum() == keep.sum():
                break
            keep = new
        n = int(keep.sum()); rss = float(np.sum(res[keep] ** 2))
        bic = n * np.log(rss / n) + (o + 1) * np.log(n)
        if best is None or bic < best[1] - 1e-9:
            best = (o, bic)
    return best[0] if best else 2


def map_fit(data, k_prior=None, th_start=None):
    """MAP of the joint model, configuration b (a/R1 prior), Powell as in s09_systematics.py.  Returns (theta, derived, chi2)."""
    geom, aRp = "aR", (AR0, AR0_SIG)
    sc = np.array([0.003, 2e-4, 40, 0.05, 0.05, 3.0, 0.08, 50, 1e-4, 0.03])
    best = (J.start_point(geom) if th_start is None else np.array(th_start, float)).copy(); fbest = np.inf
    for it in range(4):
        r = minimize(lambda u: -J.lnprob(best + u * sc, data, geom, aRp, k_prior), np.zeros(10), method="Powell",
                     options=dict(xtol=1e-3, ftol=1e-8, maxfev=6000))
        if np.isfinite(r.fun) and r.fun < fbest - 1e-6:
            best = best + r.x * sc; fbest = r.fun
        else:
            break
    return best, J.derived(best, geom), float(J.chi2(best, data, geom))


def depth_profile_error(data, th, k_prior=None):
    """formal 1-sigma error of D at the MAP from the curvature of chi2 in D alone (other parameters fixed): the depth is
    almost uncorrelated with the remaining parameters, so this is close to the marginal error (cross-check only)."""
    f = lambda d: J.chi2(np.r_[th[:7], d, th[8:]], data, "aR")
    c0, cp, cm = f(th[7]), f(th[7] + 20), f(th[7] - 20)
    return float(20.0 / np.sqrt(max(0.5 * (cp + cm - 2 * c0), 1e-12)))


def set_order(e, order):
    """change the baseline order of a built Epoch (as s09 'order_plus')"""
    e.order = int(order)
    X = F.poly_design(e.t - e.tc_nom, e.order)
    e.Q, _ = np.linalg.qr(X)
    e.yp = e.y - e.Q @ (e.Q.T @ e.y); e.yp2 = float(e.yp @ e.yp); e.Qe = e.Q[e.ie]; e.ype = e.yp[e.ie]
    return e


def wmean(A, s):
    A = np.asarray(A, float); s = np.asarray(s, float)
    w = 1 / s ** 2
    m = float(np.sum(w * A) / np.sum(w)); e = float(1 / np.sqrt(np.sum(w)))
    chi2 = float(np.sum(w * (A - m) ** 2))
    return m, e, chi2


def jdump(obj, name):
    def conv(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.bool_,)): return bool(o)
        raise TypeError(type(o))
    json.dump(obj, open(os.path.join(HERE, name), "w"), indent=1, default=conv)


def two_start_map(data):
    """MAP from the s09 starting point and from the MCMC MAP.  The posterior has two near-degenerate optima (b = 0.58 / 0.65,
    occultation offset 35 / 28 min) whose depths differ by 10 ppm, so shifts are always quoted between fits from the SAME start."""
    r1 = map_fit(data); r2 = map_fit(data, th_start=TH_MAP)
    return r1, r2


def fixed_shape_depths(epochs):
    """per-epoch amplitude and error for the MAP shape at the MAP time, baseline projected out (as s10 'lin_amp')"""
    A, s = [], []
    for e in epochs:
        sign = 1.0 if e.kind == "pulse" else -1.0
        tmv = sign * shape(e.kind, e.t, t_pred(e.kind, e.epoch), e.exp_d)
        tp = tmv - e.Q @ (e.Q.T @ tmv); yp = e.y - e.Q @ (e.Q.T @ e.y)
        A.append(float(tp @ yp / (tp @ tp))); s.append(float(e.sig / np.sqrt(tp @ tp)))
    return np.array(A), np.array(s)

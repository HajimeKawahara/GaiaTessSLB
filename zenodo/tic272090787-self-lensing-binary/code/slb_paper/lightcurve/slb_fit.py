"""Local linear fits (polynomial baseline + fixed-shape template), order selection by BIC, empirical null scans."""
import os
import numpy as np
import slb_model as M
from slb_common import HERE, T0_INI, P_INI, PULSE, OCC, M1_PROV, M2_PROV, A_AU_PROV, R1_PROV, RWD_RSUN_PROV

W_NOM = 0.58                                   # R_WD/R_E used for the limb-crossing shape (0.0125 / 0.0216 Rsun)
_TAB = None
NOM = dict(tau_d=None, chord_h=4.85, b=0.58, u1=0.350, u2=0.247, K=940e-6, rwd=RWD_RSUN_PROV / R1_PROV, occ_off_d=35.0 / 1440)
NOM["tau_d"] = NOM["chord_h"] / 24.0 / (2 * np.sqrt(1 - NOM["b"] ** 2))


def table():
    global _TAB
    if _TAB is None:
        os.makedirs(os.path.join(HERE, "cache"), exist_ok=True)
        _TAB = M.PulseTable(w=W_NOM, cache=os.path.join(HERE, "cache", "pulse_table_w058.fits"))
    return _TAB


def pulse_template(t, tc, exp_d, nom=NOM):
    """shape normalised so that the fitted coefficient is K (amplitude parameter)"""
    return M.pulse_model(t, tc, nom["tau_d"], nom["b"], nom["K"], nom["u1"], nom["u2"], table(), exp_d) / nom["K"]


def occ_template(t, tc, exp_d, nom=NOM):
    """unit-depth occultation (positive template; fitted coefficient = depth, sign convention: flux = base - depth*template)"""
    return -M.occ_model(t, tc, nom["tau_d"], nom["b"], 1.0, nom["rwd"], exp_d)


def poly_design(x, order):
    return np.vander(x, order + 1, increasing=True)


def local_fit(t, y, tc, tmpl, lo=-1.0, hi=1.0, order=2, clip=5.0, min_pts=12, sign=+1.0):
    """y = poly(order) + sign*A*tmpl on tc+lo < t < tc+hi; unweighted; error from the residual rms.
    Returns dict(A, eA, rms, n, nin, bic, order, coef, mask, resid) or None."""
    m = (t > tc + lo) & (t < tc + hi) & np.isfinite(y)
    if m.sum() < max(min_pts, order + 4):
        return None
    x = (t[m] - tc)
    yy = y[m]
    tm = sign * tmpl[m]
    keep = np.ones(m.sum(), bool)
    for _ in range(3):
        X = np.column_stack([poly_design(x[keep], order), tm[keep]])
        try:
            co, *_ = np.linalg.lstsq(X, yy[keep], rcond=None)
        except np.linalg.LinAlgError:
            return None
        res = yy - np.column_stack([poly_design(x, order), tm]) @ co
        s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new = np.abs(res) < clip * max(s, 1e-12)
        if new.sum() == keep.sum():
            break
        keep = new
    n = int(keep.sum()); p = order + 2
    if n <= p + 2:
        return None
    r = res[keep]
    rss = float(np.sum(r * r)); s2 = rss / (n - p)
    try:
        cov = np.linalg.inv(X.T @ X) * s2
    except np.linalg.LinAlgError:
        return None
    nin = int((np.abs(tm[keep]) > 0.5).sum())
    idx = np.where(m)[0]
    return dict(A=float(co[-1]), eA=float(np.sqrt(cov[-1, -1])), rms=float(np.sqrt(s2)), n=n, nin=nin, order=order,
                bic=float(n * np.log(rss / n) + p * np.log(n)), coef=co, idx=idx[keep], resid=r, x=x[keep], nclip=int(m.sum() - n))


def best_order_fit(t, y, tc, tmpl, lo=-1.0, hi=1.0, orders=(0, 1, 2, 3, 4), sign=+1.0, fixed=None):
    """order chosen by the Bayesian information criterion of the joint (baseline + template) fit"""
    if fixed is not None:
        return local_fit(t, y, tc, tmpl, lo, hi, fixed, sign=sign)
    best = None
    for o in orders:
        r = local_fit(t, y, tc, tmpl, lo, hi, o, sign=sign)
        if r is not None and (best is None or r["bic"] < best["bic"] - 1e-9):
            best = r
    return best


def segment_limits(t, tc, window, max_gap=0.1, settle=0.1):
    """Window limits (lo, hi) relative to tc, restricted to the continuous data segment that contains the event: the window
    is cut at any gap longer than max_gap (orbit gaps, momentum dumps, flagged stretches) and at the first/last cadence, and
    the first `settle` days after a gap or after the start of the data are dropped (pointing / thermal settling)."""
    tt = np.sort(t[np.abs(t - tc) < window])
    if len(tt) < 5:
        return -window, window
    lo, hi = -window, window
    if tt[0] - tc > -window + 0.05:
        lo = tt[0] - tc + settle
    if tt[-1] - tc < window - 0.05:
        hi = tt[-1] - tc + 1e-4
    for i in np.where(np.diff(tt) > max_gap)[0]:
        if tt[i + 1] <= tc:
            lo = max(lo, tt[i + 1] - tc + settle)
        elif tt[i] >= tc:
            hi = min(hi, tt[i] - tc + 1e-4)
        else:                       # gap straddles the event centre: keep the longer side
            if tc - tt[i] > tt[i + 1] - tc:
                hi = min(hi, tt[i] - tc + 1e-4)
            else:
                lo = max(lo, tt[i + 1] - tc + settle)
    return float(lo), float(hi)


def coverage_ok(t, tc, lo, hi, chord_d, min_frac=0.85, max_gap=0.12):
    """continuous coverage of the window and of the event itself"""
    m = (t > tc + lo) & (t < tc + hi)
    if m.sum() < 12:
        return False
    tt = t[m]
    cad = np.median(np.diff(tt)) if len(tt) > 2 else 1.0
    if (len(tt) * cad) / (hi - lo) < min_frac:
        return False
    if np.max(np.diff(np.r_[tc + lo, tt, tc + hi])) > max_gap:
        return False
    k = (tt > tc - 0.5 * chord_d) & (tt < tc + 0.5 * chord_d)
    return k.sum() * cad > 0.85 * chord_d


def null_scan(t, y, exp_d, kind, real_centres, lo=-1.0, hi=1.0, step=0.25, exclude=0.5, fixed_order=None, tmpl_fn=None):
    """Same fit at trial centres stepped through the series, avoiding the real events.  Returns arrays (tc, A, eA, order)."""
    tmpl_fn = tmpl_fn or (pulse_template if kind == "pulse" else occ_template)
    sign = +1.0 if kind == "pulse" else -1.0
    chord = NOM["chord_h"] / 24.0
    out = []
    if len(t) < 50:
        return np.zeros((0, 4))
    for tc in np.arange(t.min() - lo, t.max() - hi + 1e-9, step):
        if any(abs(tc - r) < exclude for r in real_centres):
            continue
        if not coverage_ok(t, tc, lo, hi, chord):
            continue
        m = (t > tc + lo - 0.01) & (t < tc + hi + 0.01)
        tm = np.zeros(len(t)); tm[m] = tmpl_fn(t[m], tc, exp_d)
        r = best_order_fit(t, y, tc, tm, lo, hi, sign=sign, fixed=fixed_order)
        if r is None:
            continue
        out.append((tc, r["A"], r["eA"], r["order"]))
    return np.array(out) if out else np.zeros((0, 4))


def robust_sigma(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def event_list():
    """[(kind, epoch, sector, predicted centre)] with the provisional ephemeris; occultations at phase 0.5 + nominal offset"""
    ev = [("pulse", float(n), s, T0_INI + n * P_INI) for n, s in PULSE.items()]
    ev += [("occ", float(n), s, T0_INI + n * P_INI + NOM["occ_off_d"]) for n, s in OCC.items()]
    return sorted(ev, key=lambda e: e[3])


def all_event_centres(sector_t=None):
    """centres of every pulse and occultation of the ephemeris (for exclusion in null scans)"""
    n = np.arange(-2, 40)
    return np.r_[T0_INI + n * P_INI, T0_INI + (n + 0.5) * P_INI + NOM["occ_off_d"]]

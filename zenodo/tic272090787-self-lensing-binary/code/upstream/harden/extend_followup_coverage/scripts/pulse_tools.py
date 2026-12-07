"""Shared helpers: ephemeris, pulse template (same formula as discovery/gaia_tess/orbits.ld_pulse), fits with empirical errors."""
import numpy as np
T0, P = 1488.7629741991007, 79.60280087214021          # BTJD, d  (cache/cand_TIC272090787.json)
T0_ERR, P_ERR = 0.005731609136710876, 0.00036744553942778314
D0_H, B_IMP = 5.044433963553929, 0.3288976368771281    # central-chord crossing time [h], impact parameter
U1, U2 = 0.45, 0.20
CHORD_H = D0_H*np.sqrt(1 - B_IMP**2)                   # 4.764 h

def t_pred(n): return T0 + n*P
def t_err(n): return np.sqrt(T0_ERR**2 + (n*P_ERR)**2)   # ignores the T0-P covariance (conservative for n>0 only roughly)

def ld_pulse(t, t0, amp0=1.0, dur0_h=D0_H, b=B_IMP, u1=U1, u2=U2):
    x = (np.asarray(t) - t0)*24.0/(0.5*dur0_h)
    r2 = x*x + b*b
    mu = np.sqrt(np.clip(1 - r2, 0, 1))
    prof = (1 - u1*(1 - mu) - u2*(1 - mu)**2)/(1 - u1/3 - u2/6)
    return np.where(r2 < 1.0, amp0*prof, 0.0)

def ld_pulse_binned(t, t0, exp_d, nsub=9, **kw):
    """Template integrated over the exposure (exp_d days)."""
    off = (np.arange(nsub) + 0.5)/nsub - 0.5
    return np.mean([ld_pulse(t + o*exp_d, t0, **kw) for o in off], axis=0)

PEAK_OVER_A0 = float(ld_pulse(np.array([0.0]), 0.0)[0])   # 1.193

def fit_amp(t, f, tc, exp_d, win=1.25, order=2, lo=None, hi=None):
    """Linear LSQ of normalised flux f in [tc-win, tc+win] (or [lo,hi]) with polynomial baseline + A0*template.
    Returns A0, formal white-noise error (residual rms based), n_in (points inside chord), n_tot, residual rms."""
    lo = tc - win if lo is None else lo; hi = tc + win if hi is None else hi
    m = (t >= lo) & (t <= hi) & np.isfinite(f)
    if m.sum() < order + 6: return np.nan, np.nan, 0, int(m.sum()), np.nan
    x = (t[m] - tc)/win; pu = ld_pulse_binned(t[m], tc, exp_d)
    n_in = int((pu > 0.5).sum())
    X = np.column_stack([pu] + [x**k for k in range(order + 1)])
    y = f[m]
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ c
    # one round of 4-sigma clipping on residuals
    s = 1.4826*np.median(np.abs(r - np.median(r)))
    g = np.abs(r - np.median(r)) < 4*s if s > 0 else np.ones(len(r), bool)
    if g.sum() < len(r):
        c, *_ = np.linalg.lstsq(X[g], y[g], rcond=None); r = y[g] - X[g] @ c; X = X[g]
        n_in = int((X[:, 0] > 0.5).sum())
    dof = max(len(r) - X.shape[1], 1); s2 = np.sum(r**2)/dof
    try: cov = np.linalg.inv(X.T @ X)*s2; e = float(np.sqrt(cov[0, 0]))
    except np.linalg.LinAlgError: e = np.nan
    return float(c[0]), e, n_in, int(len(r)), float(np.sqrt(s2))

def empirical_error(t, f, exp_d, real_tcs, win=1.25, order=2, step=0.25, geom=None, min_frac=0.8, n_in_ref=None):
    """Slide the same fit over pulse-free trial centres in the same light curve.
    geom=(dlo, dhi): window relative to the trial centre (default symmetric +-win).
    Returns robust sigma (1.4826 MAD), std, number of trials, array of trial amplitudes."""
    amps = []
    dlo, dhi = (-win, win) if geom is None else geom
    for tc in np.arange(t.min() - dlo, t.max() - dhi + 1e-9, step):
        if any(abs(tc - r) < 0.45 for r in real_tcs): continue
        lo, hi = tc + dlo, tc + dhi
        m = (t >= lo) & (t <= hi)
        if m.sum() < 10: continue
        # require continuous coverage (no big gap) inside the window
        tt = np.sort(t[m]); cover = (tt[-1] - tt[0])/(hi - lo)
        if cover < min_frac or np.max(np.diff(tt)) > 0.2: continue
        a, e, n_in, n_tot, rms = fit_amp(t, f, tc, exp_d, win=win, order=order, lo=lo, hi=hi)
        if not np.isfinite(a): continue
        if n_in_ref is not None and n_in < 0.7*n_in_ref: continue
        amps.append(a)
    amps = np.array(amps)
    if len(amps) < 4: return np.nan, np.nan, len(amps), amps
    return float(1.4826*np.median(np.abs(amps - np.median(amps)))), float(np.std(amps)), len(amps), amps

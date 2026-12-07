"""Exact three-point orbit solution for the target (own code).
RV(t) = gamma + K [cos(nu + omega) + e cos(omega)], with the period, the time of conjunction (companion in front,
nu + omega = pi/2) and k = e cos(omega) fixed by TESS; unknowns gamma, K and h = e sin(omega): three data, three unknowns.
For given h the model is linear in (gamma, K); h is found from the root of the residual of the third point.
Monte-Carlo errors: velocities drawn from their covariance, ephemeris and k drawn from their TESS errors."""
import numpy as np
from scipy.optimize import brentq
def kepler_E(M, e):
    E = M + e*np.sin(M)
    for _ in range(40): E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    return E
def shape(tt, tc, k, h, P):
    e = np.hypot(k, h); w = np.arctan2(h, k)
    nu_c = np.pi/2 - w; E_c = 2*np.arctan2(np.sqrt(1 - e)*np.sin(nu_c/2), np.sqrt(1 + e)*np.cos(nu_c/2)); M_c = E_c - e*np.sin(E_c)
    E = kepler_E(M_c + 2*np.pi*(np.asarray(tt, float) - tc)/P, e)
    nu = 2*np.arctan2(np.sqrt(1 + e)*np.sin(E/2), np.sqrt(1 - e)*np.cos(E/2))
    return np.cos(nu + w) + e*np.cos(w)
def solve3(t, y, tc, P, k, hlim=0.3):
    """Exact solution (gamma, K, h); returns None if no root with |h| < hlim."""
    def lin(h):
        s = shape(t, tc, k, h, P)
        K = (y[0] - y[1])/(s[0] - s[1]); g = y[0] - K*s[0]
        return g, K, y[2] - g - K*s[2]
    f = lambda h: lin(h)[2]
    hs = np.linspace(-hlim, hlim, 61); fv = np.array([f(h) for h in hs])
    idx = np.where(np.sign(fv[:-1]) != np.sign(fv[1:]))[0]
    if len(idx) == 0: return None
    j = idx[np.argmin(np.abs(hs[idx]))]                 # root closest to a circular orbit
    h = brentq(f, hs[j], hs[j + 1], xtol=1e-12)
    g, K, _ = lin(h)
    return g, K, h
def mc(t, y, cov, tc, etc, P, eP, k, ek, n=20000, seed=11):
    rng = np.random.default_rng(seed)
    Y = rng.multivariate_normal(y, cov, n); TC = tc + etc*rng.standard_normal(n); PP = P + eP*rng.standard_normal(n); KK = k + ek*rng.standard_normal(n)
    out = []
    for i in range(n):
        r = solve3(t, Y[i], TC[i], PP[i], KK[i])
        if r is not None: out.append(r)
    return np.array(out)
def summary(S):
    q = lambda v: [float(x) for x in np.percentile(v, [15.865, 50, 84.135])]
    g, K, h = S[:, 0], S[:, 1], S[:, 2]
    return dict(n=int(len(S)), gamma=q(g), K1=q(K), esinw=q(h), K1_mean=float(K.mean()), K1_sd=float(K.std(ddof=1)), esinw_mean=float(h.mean()), esinw_sd=float(h.std(ddof=1)),
                gamma_sd=float(g.std(ddof=1)), corr_K_h=float(np.corrcoef(K, h)[0, 1]))

# ---------------------------------------------------------------- vectorised versions (same equations; checked against solve3 in v12)
def shape_vec(t, tc, k, h, P):
    """t: (3,) epochs; tc, k, h, P: (n,) arrays -> (n, 3)"""
    tc, k, h, P = (np.atleast_1d(np.asarray(a, float))[:, None] for a in (tc, k, h, P))
    e = np.hypot(k, h); w = np.arctan2(h, k)
    nu_c = np.pi/2 - w; E_c = 2*np.arctan2(np.sqrt(1 - e)*np.sin(nu_c/2), np.sqrt(1 + e)*np.cos(nu_c/2)); M_c = E_c - e*np.sin(E_c)
    M = M_c + 2*np.pi*(np.asarray(t, float)[None, :] - tc)/P
    E = M + e*np.sin(M)
    for _ in range(40): E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    nu = 2*np.arctan2(np.sqrt(1 + e)*np.sin(E/2), np.sqrt(1 - e)*np.cos(E/2))
    return np.cos(nu + w) + e*np.cos(w)
def _lin(Y, s):
    K = (Y[:, 0] - Y[:, 1])/(s[:, 0] - s[:, 1]); g = Y[:, 0] - K*s[:, 0]
    return g, K, Y[:, 2] - g - K*s[:, 2]
def solve3_vec(t, Y, tc, P, k, niter=14):
    """Exact (gamma, K, h) for each row of Y by secant iteration on h starting at the circular orbit."""
    n = len(Y); h0 = np.zeros(n); h1 = np.full(n, 0.005)
    f0 = _lin(Y, shape_vec(t, tc, k, h0, P))[2]; f1 = _lin(Y, shape_vec(t, tc, k, h1, P))[2]
    for _ in range(niter):
        d = f1 - f0; step = np.where(np.abs(d) > 1e-300, -f1*(h1 - h0)/np.where(d == 0, 1.0, d), 0.0)
        h0, f0 = h1, f1; h1 = np.clip(h1 + step, -0.6, 0.6); f1 = _lin(Y, shape_vec(t, tc, k, h1, P))[2]
        if np.max(np.abs(step)) < 1e-13: break
    g, K, f = _lin(Y, shape_vec(t, tc, k, h1, P))
    return np.stack([g, K, h1], axis=1), np.abs(f) < 1e-8
def mc_vec(t, y, cov, tc, etc, P, eP, k, ek, n=200000, seed=11):
    rng = np.random.default_rng(seed)
    Y = rng.multivariate_normal(y, cov, n); TC = tc + etc*rng.standard_normal(n); PP = P + eP*rng.standard_normal(n); KK = k + ek*rng.standard_normal(n)
    S, ok = solve3_vec(t, Y, TC, PP, KK)
    return S[ok], KK[ok], float(ok.mean())
def solve_dt_vec(t, Y, tc, P, k, h, niter=20):
    """Exact (dt, K, gamma) with h given: conjunction time offset from tc by secant iteration."""
    n = len(Y); d0 = np.zeros(n); d1 = np.full(n, 0.05)
    f0 = _lin(Y, shape_vec(t, tc + d0, k, h, P))[2]; f1 = _lin(Y, shape_vec(t, tc + d1, k, h, P))[2]
    for _ in range(niter):
        d = f1 - f0; step = np.where(np.abs(d) > 1e-300, -f1*(d1 - d0)/np.where(d == 0, 1.0, d), 0.0)
        d0, f0 = d1, f1; d1 = np.clip(d1 + step, -10, 10); f1 = _lin(Y, shape_vec(t, tc + d1, k, h, P))[2]
        if np.max(np.abs(step)) < 1e-11: break
    g, K, f = _lin(Y, shape_vec(t, tc + d1, k, h, P))
    return np.stack([d1, K, g], axis=1), np.abs(f) < 1e-7

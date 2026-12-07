"""Common machinery for the joint system solution of TIC 272090787 (self-lensing binary Letter).

Inputs (all read-only, produced by the finished analyses):
  Gaia DR3 NSS AstroSpectroSB1 row + corr_vec   harden/refute_A_orbit/data/nss_two_body_orbit.csv
  TESS joint-fit chains                         slb_paper/lightcurve/chains_*.fits, lc_results.json, cache/pulse_table_w058.fits
  FEROS velocities                              slb_paper/spectra/spec_results.json
  primary star, white-dwarf models              slb_paper/star_wd/star_wd_results.json, phot.py + cache (via j01_wdgrid.py)

Reused after checking (logic copied, not imported, because the originals run a full analysis at import time):
  harden/refute_A_orbit/orbit_mc.py  lines 34-131: corr_vec unpacking (column-major upper triangle, 15 parameters),
     Thiele-Innes -> Campbell conversion, and the delta-method change of variables to
     y = [plx, a0, cos i, Omega, omega_astro - omega_spec, a1 sin i, gamma, P, e cos w, e sin w, lambda0]
     in which the near-circular (omega, T0) degeneracy is a straight line.  gaia_y() below reproduces the logged values
     of orbit_mc_log.txt (checked in j02 with an assert).
Conventions (validated there against SB9): companion in front of the primary when true anomaly + omega = +90 deg;
  omega = argument of periastron of the visible star; RV1 = gamma + K1 [cos(f + w) + e cos w];
  lambda0 = omega - 2 pi T_peri / P with T_peri counted from J2016.0 = JD 2457389.0.
"""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/PROJECT_ROOT/discovery"
LC = os.path.join(ROOT, "slb_paper/lightcurve")
SPEC = os.path.join(ROOT, "slb_paper/spectra")
SWD = os.path.join(ROOT, "slb_paper/star_wd")
GAIA = os.path.join(ROOT, "harden/refute_A_orbit")

# IAU 2015 nominal constants
GM_SUN = 1.3271244e20; C_LIGHT = 299792458.0; AU = 1.495978707e11; RSUN = 6.957e8; DAY = 86400.0; G_SI = 6.67430e-11
AU_RSUN = AU / RSUN
KAPPA = 2 * np.pi * AU / DAY / 1e3                      # km/s per (AU/day) = 10879.0
CE = 4 * GM_SUN * AU / C_LIGHT ** 2 / RSUN ** 2         # R_E^2 [Rsun^2] = CE * M_lens [Msun] * d_LS [AU]
KEP = GM_SUN * DAY ** 2 / (4 * np.pi ** 2) / AU ** 3    # a^3 [AU^3] = KEP * Mtot [Msun] * P^2 [d^2]
JD_J2016 = 2457389.0; BTJD0 = 2457000.0
N_REF = 12                                              # reference pulse epoch of the light-curve chains

# ---------------------------------------------------------------------------------------------------------------- Gaia
GNAMES = ["ra", "dec", "parallax", "pmra", "pmdec", "a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes",
          "c_thiele_innes", "h_thiele_innes", "center_of_mass_velocity", "eccentricity", "period", "t_periastron"]
YLAB = ["plx", "a0_mas", "cosi", "Om", "dw", "a1sini", "gam", "P", "ecw", "esw", "lam0"]


def _campbell(p):
    """one 15-vector of Gaia parameters -> y (11-vector); follows orbit_mc.derive / to_y"""
    plx = p[2]; A, B, F, G, C, H = p[5:11]; gam, e, P, T0 = p[11:15]
    u = 0.5 * (A * A + B * B + F * F + G * G); v = A * G - B * F
    a0 = np.sqrt(u + np.sqrt(max(u * u - v * v, 0.0)))
    cosi = v / a0 ** 2
    wpO = np.arctan2(B - F, A + G); wmO = np.arctan2(-B - F, A - G)
    w_astro = 0.5 * (wpO + wmO); Om = 0.5 * (wpO - wmO)
    w_spec = np.arctan2(C, H)
    dw = (w_astro - w_spec + np.pi / 2) % np.pi - np.pi / 2
    w_astro_b = w_spec + dw
    Om_b = (Om if np.cos(w_astro - w_astro_b) > 0 else Om + np.pi) % (2 * np.pi)
    a1sini = np.hypot(C, H)
    lam0 = w_spec - 2 * np.pi * T0 / P
    return np.array([plx, a0, cosi, Om_b, dw, a1sini, gam, P, e * np.cos(w_spec), e * np.sin(w_spec), lam0])


def gaia_y():
    """-> y0 (11), COVY (11x11), raw dict.  Delta-method transformation of the full 15x15 Gaia covariance."""
    import pandas as pd
    row = pd.read_csv(os.path.join(GAIA, "data/nss_two_body_orbit.csv")).iloc[0]
    mu = np.array([row[n] for n in GNAMES], float)
    sig = np.array([row[n + "_error"] for n in GNAMES], float)
    cv = np.array([float(x) for x in row["corr_vec"].strip("{}()[]").split(",")])
    n = len(GNAMES)
    assert len(cv) == n * (n - 1) // 2 and int(row["bit_index"]) == 65535
    R = np.eye(n); k = 0
    for j in range(1, n):
        for i in range(j):
            R[i, j] = R[j, i] = cv[k]; k += 1
    COV = R * np.outer(sig, sig)
    w, V = np.linalg.eigh(COV); COV = (V * np.clip(w, 0, None)) @ V.T
    y0 = _campbell(mu)
    J = np.zeros((len(y0), n))
    for i in range(n):
        h = 1e-4 * sig[i]
        pp = mu.copy(); pm = mu.copy(); pp[i] += h; pm[i] -= h
        dy = _campbell(pp) - _campbell(pm)
        dy[[3, 4, 10]] = (dy[[3, 4, 10]] + np.pi) % (2 * np.pi) - np.pi
        J[:, i] = dy / (2 * h)
    COVY = J @ COV @ J.T
    extra = {k2: (float(row[k2]) if k2 in row and np.isfinite(pd.to_numeric(row[k2], errors="coerce")) else None)
             for k2 in ["goodness_of_fit", "obj_func", "astrometric_n_good_obs_al", "rv_n_good_obs_primary", "significance",
                        "efficiency", "astrometric_jitter"]}
    return y0, COVY, dict(mu=mu, sig=sig, extra=extra)


# --------------------------------------------------------------------------------------------------------------- orbit
def conj_anomaly(ecw, esw):
    """mean anomaly at the conjunction with the companion in front (f = pi/2 - omega), and omega"""
    e = np.hypot(ecw, esw); w = np.arctan2(esw, ecw)
    f = np.pi / 2 - w
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(f / 2), np.sqrt(1 + e) * np.cos(f / 2))
    return E - e * np.sin(E), w, e


def rv_basis(t, Tc, P, ecw, esw):
    """c_i = cos(f_i + w) + e cos w for times t (n_t,) and sample arrays (N,): RV = gamma + K1 c.  Returns (N, n_t)."""
    Mc, w, e = conj_anomaly(ecw, esw)
    M = Mc[:, None] + 2 * np.pi * (t[None, :] - Tc[:, None]) / P[:, None]
    E = M.copy()
    for _ in range(8):
        E = E - (E - e[:, None] * np.sin(E) - M) / (1 - e[:, None] * np.cos(E))
    f = 2 * np.arctan2(np.sqrt(1 + e[:, None]) * np.sin(E / 2), np.sqrt(1 - e[:, None]) * np.cos(E / 2))
    return np.cos(f + w[:, None]) + ecw[:, None]


def lam0_model(Tc_bjd, P, ecw, esw, ref):
    """Gaia mean longitude at J2016.0 implied by a conjunction time (wrapped to the branch of ref)"""
    Mc, w, e = conj_anomaly(ecw, esw)
    lam = w + Mc - 2 * np.pi * (Tc_bjd - JD_J2016) / P
    return ref + (lam - ref + np.pi) % (2 * np.pi) - np.pi


def m2_from_fm(fm, mtot, sini):
    return np.cbrt(fm * mtot ** 2) / sini


def m2_from_fm_m1(fm, m1, sini):
    m2 = np.full(np.broadcast(fm, m1).shape, 0.6)
    for _ in range(80):
        m2 = np.cbrt(fm * (m1 + m2) ** 2) / sini
    return m2


def mass_function(K1, P, e):
    """Msun; K1 km/s, P d"""
    return (K1 * 1e3) ** 3 * P * DAY * (1 - e ** 2) ** 1.5 / (2 * np.pi * GM_SUN)


# ---------------------------------------------------------------------------------------------------------- TESS chains
_TAB = None


def pulse_table():
    global _TAB
    if _TAB is None:
        from astropy.io import fits
        with fits.open(os.path.join(LC, "cache/pulse_table_w058.fits")) as h:
            _TAB = dict(w=float(h[0].header["W"]), S=np.array(h[1].data, float), z=np.array(h[2].data, float), rhos=np.array(h[3].data, float))
    return _TAB


def S_of_b(b, K, u1, u2):
    """vectorised copy of slb_model.PulseTable.shape at z = b: pulse height / K (K dimensionless)"""
    T = pulse_table()
    rho = np.clip(np.sqrt(np.clip(K, 1e-12, None) / (2 - T["w"] ** 2)), T["rhos"][0], T["rhos"][-1])
    j = np.clip(np.searchsorted(T["rhos"], rho) - 1, 0, len(T["rhos"]) - 2)
    f = (rho - T["rhos"][j]) / (T["rhos"][j + 1] - T["rhos"][j])
    c = np.array([1 - u1 - u2, u1 + 2 * u2, -u2]) / (1 - u1 / 3 - u2 / 6)
    B = np.array([[np.interp(np.abs(b), T["z"], T["S"][jj, k], right=0.0) for k in range(3)] for jj in range(len(T["rhos"]))])
    idx = np.arange(len(b))
    Sj = np.einsum("kn,kn->n", c, B[j, :, idx].T); Sj1 = np.einsum("kn,kn->n", c, B[j + 1, :, idx].T)
    return (1 - f) * Sj + f * Sj1


def ld_profile(b, u1, u2):
    mu = np.sqrt(np.clip(1 - b * b, 0, 1))
    return (1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / (1 - u1 / 3 - u2 / 6)


def K_from_H(H, b, u1, u2):
    """same two-step inversion as slb_joint.unpack; H, K dimensionless"""
    K = H / np.maximum(ld_profile(b, u1, u2), 1e-6)
    return H / np.maximum(S_of_b(b, K, u1, u2), 1e-6)


def load_chain(name):
    """-> dict of arrays; G is the chord duration [h] (a_free) or a/R1 (others); K, aR, Tch added"""
    from astropy.io import fits
    with fits.open(os.path.join(LC, f"chains_{name}.fits")) as h:
        d = {c: np.array(h[1].data[c], float) for c in h[1].columns.names}
    H = d["H_ppm"] * 1e-6
    d["K"] = K_from_H(H, d["b"], d["u1"], d["u2"])
    e2 = d["ecosw"] ** 2 + d["esinw"] ** 2
    if name == "a_free":
        tau = (d["G"] / 24.0) / (2 * np.sqrt(np.clip(1 - d["b"] ** 2, 1e-9, None)))
        d["aR"] = d["P"] * np.sqrt(1 - e2) / (2 * np.pi * tau * (1 + d["esinw"])); d["Tch"] = d["G"].copy()
    else:
        d["aR"] = d["G"].copy()
        tau = d["P"] * np.sqrt(1 - e2) / (2 * np.pi * d["aR"] * (1 + d["esinw"]))
        d["Tch"] = 2 * tau * np.sqrt(np.clip(1 - d["b"] ** 2, 0, None)) * 24
    return d


def load_wdgrid(fn):
    """wd_grid.fits (j01_wdgrid.py) -> dict with MG, TG, R_H, age_H, logg_H, Q_H, R_He, ..., f1_tess_fnu, PC_cm"""
    from astropy.io import fits
    out = {}
    with fits.open(fn) as h:
        out["f1_tess_fnu"] = float(h[0].header["F1TESS"]); out["PC_cm"] = float(h[0].header["PCCM"])
        for hdu in h[1:]:
            out[hdu.header["KEY"]] = np.array(hdu.data, float)
    return out


def wq(x, w, q=(0.15865, 0.5, 0.84135)):
    """weighted quantiles"""
    x = np.asarray(x, float); w = np.asarray(w, float)
    m = np.isfinite(x) & (w > 0)
    if not m.any():
        return np.full(len(q), np.nan)
    o = np.argsort(x[m]); xs = x[m][o]; cw = np.cumsum(w[m][o]); cw = (cw - 0.5 * w[m][o]) / cw[-1]
    return np.interp(q, cw, xs)


def ess(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum())

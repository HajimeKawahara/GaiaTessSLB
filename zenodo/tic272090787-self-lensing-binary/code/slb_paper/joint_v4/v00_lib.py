"""Library for the Gaia-free re-solution of TIC 272090787 (joint_v4 = joint_v3 with the velocities WITHOUT the telluric
zero-point correction: the velocity standards of spectra/validation were reduced without it and do not support it;
the statistical errors of epochs 1 and 2 then no longer contain the telluric zero-point error.  Model C as in joint_v3:
A + independent calibration systematic of 0.05 km/s per epoch, the size measured in spectra/validation).

The machinery is that of joint/j02_solve.py (importance sampling of the TESS light-curve chains, exact conditional
Gaussian for (gamma, K1), analytic parallax marginalisation of the Gaia likelihood).  The functions below are COPIES of the
j02 functions with three things made explicit through a configuration object:
   s_rv   per-epoch velocity errors (three models, see below)
   m1,r1  Gaussian priors of the primary (mean, sd) and their correlation rho
   ltt    light-travel treatment: "j02" = exactly as j02 (regression test), "full" = see tc_bary()/t_rv()
Nothing in joint/, lightcurve/, spectra/ or star_wd/ is modified; joint/j00_common.py is imported read-only.

Velocity-error models (independent per epoch, km/s)
   A0  sqrt(err_relative_to_epoch3^2 + 0.05^2)          exactly the j02 errors (regression only)
   A   sqrt(err_stat^2 + 0.05^2)                        err_stat of spec_results.json + jitter allowance
   B   sqrt(err_stat^2 + 0.05^2 + 0.10^2)               A + independent calibration systematic of 0.10 km/s per epoch
"""
import os, sys, json
import numpy as np

V2DIR = os.path.dirname(os.path.abspath(__file__))
JOINT = os.path.join(os.path.dirname(V2DIR), "joint")
for _p in (V2DIR, JOINT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from j00_common import *            # noqa  (read-only original; note that it defines HERE = joint/)

SEED = 20261115                      # seed base of j02 (regression runs)
SEED2 = 20261116                     # seed base of the joint_v2 runs

# ------------------------------------------------------------------------------------------------------------ inputs
y0, COVY, graw = gaia_y()
sy = np.sqrt(np.diag(COVY))
IG = [0, 1, 2, 4, 5, 7, 8, 9, 10]            # plx, a0, cosi, dw, a1sini, P, ecw, esw, lam0  (as j02)

spec = json.load(open(os.path.join(SPEC, "spec_results.json")))
_tab = spec["radial_velocities"]["table"]
T_RV = np.array([r["bjd_tdb_mid"] for r in _tab]); V_RV = np.array([r["rv_without_telluric_correction"] for r in _tab])
V_RV_TELLURIC_CORRECTED = np.array([r["rv"] for r in _tab])
JIT = spec["radial_velocities"]["error_budget"]["activity_jitter_allowance_in_orbit_fit"]
ERR_REL = np.array([r["err_relative_to_epoch3"] for r in _tab]); ERR_STAT_WITH_TELLURIC = np.array([r["err_stat"] for r in _tab])
_eb = spec["radial_velocities"]["error_budget"]
ERR_STAT = np.sqrt(np.array(list(_eb["relative_weighted_err"]) + [0.0]) ** 2 + _eb["segment_scatter_sem_epoch3"] ** 2)   # no telluric zero-point term
CAL_SYS = 0.10
CAL_SYS_C = 0.05   # measured: spectra/validation (velocity standards, telluric-treatment spread)
S_RV = dict(A0=np.sqrt(ERR_REL ** 2 + JIT ** 2), A=np.sqrt(ERR_STAT ** 2 + JIT ** 2), B=np.sqrt(ERR_STAT ** 2 + JIT ** 2 + CAL_SYS ** 2), C=np.sqrt(ERR_STAT ** 2 + JIT ** 2 + CAL_SYS_C ** 2))
ZP_ABS = spec["radial_velocities"]["error_budget"]["absolute_zero_point_systematic_adopted"]      # 0.2 km/s (FEROS absolute)
ZP_INSTR = 0.30                                                                                    # FEROS - Gaia RVS scale (spectra/s17_orbit.py)

star = json.load(open(os.path.join(SWD, "star_wd_results.json")))
M1_0, M1_S = star["primary"]["M1"]["value"], star["primary"]["M1"]["err"]
R1_0, R1_S = star["primary"]["R1"]["value"], star["primary"]["R1"]["err"]
F1_SYS = star["white_dwarf"]["inputs"]["F1_sys"]
M1_S_BROAD = 0.060

lc = json.load(open(os.path.join(LC, "lc_results.json")))
_fa = lc["fits"]["a_free"]
SYS = dict(K=_fa["K_ppm"]["sys"] * 1e-6, D=_fa["D_ppm"]["sys"] * 1e-6, ecw=_fa["ecosw"]["sys"], b=_fa["b"]["sys"],
           T_ref=lc["adopted"]["ephemeris"]["T_ref_btjd"]["sys"], P=lc["adopted"]["ephemeris"]["P_d"]["sys"])
CHPR = {k: lc["fits"][k]["_priors"] for k in ("a_free", "b_aRprior", "c_aR_gaiak", "d_aR_rvk")}
TREF_NOM = lc["adopted"]["ephemeris"]["T_ref_btjd"]["value"] + BTJD0; P_NOM = lc["adopted"]["ephemeris"]["P_d"]["value"]

WG = load_wdgrid(os.path.join(JOINT, "wd_grid.fits"))
MG, TG = WG["MG"], WG["TG"]
BETA_G_OVER_D = 1.3                           # G-band / TESS-band flux fraction of the white dwarf (as j02)
LTT_A1_J02 = 0.1623 * AU / C_LIGHT / DAY      # j02: T_conj = T_midpulse - a1/c
A1_AU, A_AU = 0.1622, 0.4247                  # for the light-travel terms only (FEROS a1 sin i; Kepler III separation)
A2_AU = A_AU - A1_AU
LT1 = A1_AU * AU / C_LIGHT / DAY; LT2 = A2_AU * AU / C_LIGHT / DAY


class Cfg:
    def __init__(self, name, vel="A", m1=None, r1=None, rho=0.0, ltt="full"):
        self.name = name; self.vel = vel; self.s_rv = S_RV[vel].copy()
        self.m1 = tuple(m1) if m1 is not None else (M1_0, M1_S)
        self.r1 = tuple(r1) if r1 is not None else (R1_0, R1_S)
        self.rho = float(rho); self.ltt = ltt

    def describe(self):
        return dict(name=self.name, velocity_model=self.vel, s_rv_kms=[float(x) for x in self.s_rv], M1_prior=list(self.m1), R1_prior=list(self.r1),
                    rho_M1_R1=self.rho, light_travel=self.ltt)


def tc_bary(Tref_btjd, cfg):
    """barycentric time at which the two stars are aligned (companion in front), from the observed mid-pulse time.
    j02:  T_conj = T_pulse - a1/c.
    full: the ray leaves the star at tau_e, passes the lens a/c later and is observed (referred to the barycentre) at
          tau_e + a1/c; alignment gives tau_e = T_conj - a2/c, hence T_pulse = T_conj - (a2 - a1)/c (50 s earlier).
          Both corrections are 1-2 per cent of the velocity-derived timing error and matter for nothing below."""
    if cfg.ltt == "j02":
        return Tref_btjd + BTJD0 - LTT_A1_J02
    return Tref_btjd + BTJD0 + (LT2 - LT1)


def t_rv(cfg):
    """times to which the velocity model is applied.  full: emission times tau = t - z1/c with z1 = a1 sin(theta)"""
    if cfg.ltt == "j02":
        return T_RV
    th = np.pi / 2 + 2 * np.pi * (T_RV - (TREF_NOM + LT2 - LT1)) / P_NOM
    return T_RV - LT1 * np.sin(th)


def lnN(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))


def ln_m1_given_r1(M1, R1, cfg):
    m, s = cfg.m1; r, sr = cfg.r1
    if cfg.rho == 0.0:
        return lnN(M1, m, s)
    return lnN(M1, m + cfg.rho * s * (R1 - r) / sr, s * np.sqrt(1 - cfg.rho ** 2))


def interp2(grid, m, t, log=True):
    i = np.clip(np.searchsorted(MG, m) - 1, 0, len(MG) - 2); j = np.clip(np.searchsorted(TG, t) - 1, 0, len(TG) - 2)
    a = (m - MG[i]) / (MG[i + 1] - MG[i]); b = (t - TG[j]) / (TG[j + 1] - TG[j])
    g = np.log(grid) if log else grid
    v = (1 - a) * (1 - b) * g[i, j] + a * (1 - b) * g[i + 1, j] + (1 - a) * b * g[i, j + 1] + a * b * g[i + 1, j + 1]
    return np.exp(v) if log else v


_LOGQ = {}


def wd_teff(m, D, dpc, f1s, atm="H"):
    target = D / (1 - D) * WG["f1_tess_fnu"] * f1s * (dpc * WG["PC_cm"]) ** 2
    lo = np.full(np.shape(m), TG[0]); hi = np.full(np.shape(m), TG[-1])
    Q = WG["Q_" + atm]
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        up = interp2(Q, m, mid) > target
        hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
    return 0.5 * (lo + hi)


def wd_R(m, teff, atm="H"):
    return interp2(WG["R_" + atm], m, teff)


# ------------------------------------------------------------------------------------------------------ likelihood pieces
def feros(Tc, P, ecw, esw, cfg, v=None):
    """(gamma, K1) linear: conditional Gaussian of K1 (gamma marginalised), ln evidence, sums for gamma | K1, chi2"""
    v = V_RV if v is None else v
    c = rv_basis(t_rv(cfg), Tc, P, ecw, esw)
    w = 1 / cfg.s_rv ** 2
    Sw = w.sum(); Sc = (w * c).sum(1); Scc = (w * c * c).sum(1); Sv = (w * v).sum(-1); Scv = (w * c * v).sum(1)
    det = Sw * Scc - Sc ** 2
    Kh = (Sw * Scv - Sc * Sv) / det; gh = (Scc * Sv - Sc * Scv) / det
    chi2 = (w * (v - gh[:, None] - Kh[:, None] * c) ** 2).sum(1)
    return Kh, np.sqrt(Sw / det), -0.5 * chi2 - 0.5 * np.log(det), (Sv, Sc, Sw), chi2


def gaia_like(a1_au, cosi, a1sini, P, ecw, esw, lam0, dphot, scale=1.0, drop=()):
    keep = [k for k in IG if YLAB[k] not in drop]
    W = np.linalg.inv(COVY[np.ix_(keep, keep)] * scale ** 2)
    N = len(P); r = np.zeros((N, len(keep))); d = np.zeros((N, len(keep)))
    a0f = a1_au * (1 - dphot)
    mod = dict(plx=(np.zeros(N), np.ones(N)), a0_mas=(a0f * y0[0] - y0[1], a0f), cosi=(cosi - y0[2], 0), dw=(np.zeros(N) - y0[4], 0),
               a1sini=(a1sini - y0[5], 0), P=(P - y0[7], 0), ecw=(ecw - y0[8], 0), esw=(esw - y0[9], 0), lam0=(lam0 - y0[10], 0))
    for n, k in enumerate(keep):
        r[:, n], d[:, n] = mod[YLAB[k]]
    rW = r @ W
    rWr = np.einsum("ij,ij->i", rW, r); dWr = np.einsum("ij,ij->i", rW, d); dWd = np.einsum("ij,ij->i", d @ W, d)
    chi2 = rWr - dWr ** 2 / dWd
    return -0.5 * chi2 - 0.5 * np.log(dWd), chi2, y0[0] - dWr / dWd, 1 / np.sqrt(dWd)


def gaia_both_signs(rng, d, a1, a1sini, lam, q, use_gaia=True, scale=1.0, drop=()):
    dph = BETA_G_OVER_D * d["D"] * (1 + q) / q
    if not use_gaia:
        sg = np.where(rng.random(len(a1)) < 0.5, 1.0, -1.0)
        return np.zeros(len(a1)), sg, d["plx0"], np.full(len(a1), np.nan), np.full(len(a1), 0.5)
    Lp = gaia_like(a1, +d["ci"], a1sini, d["P"], d["ecw"], d["esw"], lam, dph, scale, drop)
    Lm = gaia_like(a1, -d["ci"], a1sini, d["P"], d["ecw"], d["esw"], lam, dph, scale, drop)
    lnL = np.logaddexp(Lp[0], Lm[0]) + np.log(0.5)
    pm = np.exp(Lm[0] - np.logaddexp(Lp[0], Lm[0]))
    neg = rng.random(len(a1)) < pm
    plx = np.where(neg, Lm[2], Lp[2]) + np.where(neg, Lm[3], Lp[3]) * rng.normal(size=len(a1))
    return lnL, np.where(neg, -1.0, 1.0), plx, np.where(neg, Lm[1], Lp[1]), pm


_CH = {}


def chain(name):
    if name not in _CH:
        _CH[name] = load_chain(name)
    return _CH[name]


def prep(name, rng, cfg, sys=True, n=None):
    ch = chain(name)
    N = len(ch["P"])
    idx = np.arange(N) if n is None else rng.integers(0, N, n)
    z = lambda s: (rng.normal(0, s, len(idx)) if sys else 0.0)
    d = dict(idx=idx, K=ch["K"][idx] + z(SYS["K"]), D=np.clip(ch["D_ppm"][idx] * 1e-6 + z(SYS["D"]), 5e-5, None),
             ecw=ch["ecosw"][idx] + z(SYS["ecw"]), esw=ch["esinw"][idx], b=np.abs(ch["b"][idx] + z(SYS["b"])),
             Tref=ch["T_ref"][idx] + z(SYS["T_ref"]), P=ch["P"][idx] + z(SYS["P"]), aR=ch["aR"][idx], u1=ch["u1"][idx], u2=ch["u2"][idx],
             K_raw=ch["K"][idx], b_raw=ch["b"][idx], Tch_raw=ch["Tch"][idx], H_raw=ch["H_ppm"][idx] * 1e-6)
    d["Tc"] = tc_bary(d["Tref"], cfg)
    d["e2"] = d["ecw"] ** 2 + d["esw"] ** 2
    d["g"] = (1 - d["e2"]) / (1 + d["esw"])
    d["ci"] = d["b"] / (d["aR"] * d["g"]); d["sini"] = np.sqrt(1 - d["ci"] ** 2)
    d["plx0"] = rng.normal(y0[0], sy[0], len(idx)); d["f1s"] = 1 + rng.normal(0, F1_SYS, len(idx))
    return d


def stat(x, w, q=(0.15865, 0.5, 0.84135)):
    lo, md, hi = wq(x, w, q)
    return dict(value=float(md), minus=float(md - lo), plus=float(hi - md))


def msd(x, w):
    m = float(np.average(x, weights=w))
    return m, float(np.sqrt(np.average((x - m) ** 2, weights=w)))


def block_se(x, w, nb=4):
    n = len(x) // nb
    m = [wq(x[i * n:(i + 1) * n], w[i * n:(i + 1) * n], (0.5,))[0] for i in range(nb) if w[i * n:(i + 1) * n].sum() > 0]
    return float(np.std(m, ddof=1) / np.sqrt(len(m)))


# ------------------------------------------------------------------------------------------------------------ route DYN
def run_dyn(cfg, seed=1, n=400000, use_gaia=True, use_feros=True, scale=1.0, flat="M2", esw_prop=(0.004, 0.010), seed0=SEED):
    """FEROS (+ Gaia) + M1; TESS only through P, mid-pulse time and e cos w.  flat = "M2" (j02: flat prior in M2) or "K1"."""
    rng = np.random.default_rng(seed0 + seed)
    d = prep("a_free", rng, cfg, n=n)
    d["esw"] = rng.normal(esw_prop[0], esw_prop[1], n); lq = lnN(d["esw"], *esw_prop)
    if use_gaia:
        d["ci"] = np.abs(rng.normal(0, 0.05, n)); lq += lnN(d["ci"], 0, 0.05)
    else:                                                    # no astrometry: transit geometry only, |cos i| < R1/a
        d["ci"] = rng.uniform(0, 0.0099, n)
    d["e2"] = d["ecw"] ** 2 + d["esw"] ** 2; d["sini"] = np.sqrt(1 - d["ci"] ** 2)
    e = np.sqrt(d["e2"])
    Kh, sK, lnZ, (Sv, Sc, Sw), chi2F = feros(d["Tc"], d["P"], d["ecw"], d["esw"], cfg)
    if use_feros:
        K1 = Kh + sK * rng.normal(size=n)
    else:
        K1 = rng.normal(22.41, 0.6, n); lq += lnN(K1, 22.41, 0.6); lnZ = np.zeros(n)
    M1 = rng.normal(cfg.m1[0], cfg.m1[1], n)
    fm = mass_function(K1, d["P"], e)
    M2 = m2_from_fm_m1(fm, M1, d["sini"])
    a1sini = K1 * d["P"] * np.sqrt(1 - d["e2"]) / KAPPA; a1 = a1sini / d["sini"]
    lam = lam0_model(d["Tc"] - N_REF * d["P"], d["P"], d["ecw"], d["esw"], y0[10])
    lnG, sg, plx, chi2G, pm = gaia_both_signs(rng, d, a1, a1sini, lam, M2 / M1, use_gaia, scale)
    lnJ = np.log(3 * M2 / (K1 * (3 - 2 * M2 / (M1 + M2)))) if flat == "M2" else 0.0
    lw = lnG + lnZ + lnJ - lq
    w = np.exp(lw - lw.max())
    a = np.cbrt(KEP * (M1 + M2) * d["P"] ** 2)
    return dict(w=w, M1=M1, M2=M2, K1=K1, fm=fm, esw=d["esw"], ecw=d["ecw"], cosi=sg * d["ci"], a1sini=a1sini, a=a, plx=plx,
                gamF=(Sv - K1 * Sc) / Sw + rng.normal(size=n) / np.sqrt(Sw), P=d["P"], e=e, pm=pm, Tc=d["Tc"], lam0=lam, D=d["D"])


# ----------------------------------------------------------------------------------------------------------- route LENS
def lens_solve(K, aR, R1, P, g, D, dpc, f1s, atm):
    a = aR * R1 / AU_RSUN
    mtot = a ** 3 / (KEP * P ** 2)
    rw = np.full(len(K), 0.0126)
    for _ in range(10):
        ML = (K * R1 ** 2 + rw ** 2) / (2 * CE * g * a)
        mc = np.clip(ML, MG[0], MG[-1])
        te = wd_teff(mc, D, dpc, f1s, atm); rw = wd_R(mc, te, atm)
    return ML, mtot - ML, rw, te, a


def run_lens(cfg, chain_name="d_aR_rvk", seed=2, atm="H", esw_target=None, use_m1=True, sys=True, seed0=SEED, asis=False):
    """TESS + R1 (+ M1 and Kepler III for the separation) + white-dwarf M-R relation.  No K1, a0 or a1 sin i.
    The Gaussian priors that the chain carried (a/R1, e sin w) are divided out; esw_target = (mean, sd) is then applied.
    a_free: the chain is flat in the chord duration, converted to flat in a/R1 by the factor aR/T_chord (asis=True keeps
    the chain as it is: photometry + R1 only, as j02 'lens_phot_R1_only')."""
    rng = np.random.default_rng(seed0 + seed)
    d = prep(chain_name, rng, cfg, sys)
    N = len(d["K"]); R1 = rng.normal(cfg.r1[0], cfg.r1[1], N); dpc = 1000 / d["plx0"]
    ML, M1, rw, te, a = lens_solve(d["K"], d["aR"], R1, d["P"], d["g"], d["D"], dpc, d["f1s"], atm)
    pri = CHPR[chain_name]
    if asis:
        lw = np.zeros(N)
    else:
        eps = 1e-4
        A = lens_solve(d["K"] * (1 + eps), d["aR"], R1, d["P"], d["g"], d["D"], dpc, d["f1s"], atm)
        B = lens_solve(d["K"], d["aR"] * (1 + eps), R1, d["P"], d["g"], d["D"], dpc, d["f1s"], atm)
        J = np.abs(((A[0] - ML) * (B[1] - M1) - (A[1] - M1) * (B[0] - ML)) / (eps * d["K"] * eps * d["aR"]))
        lw = np.log(J) - np.log(d["aR"])
        if pri["aR_prior"] is not None:
            lw -= lnN(d["aR"], *pri["aR_prior"])
        else:
            lw += np.log(d["aR"]) - np.log(d["Tch_raw"])
        if use_m1:
            lw += ln_m1_given_r1(M1, R1, cfg)
        if pri["k_prior"] is not None:
            lw -= lnN(d["esw"], *pri["k_prior"])
        if esw_target is not None:
            lw += lnN(d["esw"], *esw_target)
    ok = (ML > MG[0]) & (ML < MG[-1]) & np.isfinite(lw)
    w = np.where(ok, np.exp(lw - lw[ok].max()), 0.0)
    return dict(w=w, ML=ML, M1=M1, R1=R1, rwd=rw, teff=te, a=a, K=d["K"], aR=d["aR"], b=d["b"], esw=d["esw"], frac_outside=float(1 - ok.mean()),
                RE=np.sqrt(CE * ML * a * d["g"]), u1=d["u1"], u2=d["u2"], P=d["P"])


# ----------------------------------------------------------------------------------------------- routes COMB and NOSTAR
def comb_solve(K, aR, fm, P, g, sini, D, dpc, f1s, atm):
    c3 = 2 * CE * g * np.cbrt(fm) / sini * (aR / AU_RSUN) ** 3 / (KEP * P ** 2) ** (2 / 3)
    rw = np.full(len(K), 0.0126); R1 = K / c3
    for _ in range(8):
        for _ in range(12):
            F = c3 * R1 ** 3 - K * R1 ** 2 - rw ** 2
            R1 = R1 - F / (3 * c3 * R1 ** 2 - 2 * K * R1)
        a = aR * R1 / AU_RSUN; mtot = a ** 3 / (KEP * P ** 2); M2 = m2_from_fm(fm, mtot, sini)
        mc = np.clip(M2, MG[0], MG[-1])
        te = wd_teff(mc, D, dpc, f1s, atm); rw = wd_R(mc, te, atm)
    return R1, mtot - M2, M2, rw, te, a


def run_comb(cfg, chain_name="d_aR_rvk", seed=3, atm="H", use_gaia=True, use_m1=True, sys=True, scale=1.0, drop=(), seed0=SEED):
    """TESS chain + FEROS (+ Gaia) + R1 (+ M1) + M-R relation, lens mass = M2."""
    rng = np.random.default_rng(seed0 + seed)
    d = prep(chain_name, rng, cfg, sys)
    N = len(d["K"]); dpc = 1000 / d["plx0"]; e = np.sqrt(d["e2"])
    Kh, sK, lnZ, (Sv, Sc, Sw), chi2F = feros(d["Tc"], d["P"], d["ecw"], d["esw"], cfg)
    K1 = Kh + sK * rng.normal(size=N)
    fm = mass_function(K1, d["P"], e)
    args = (d["P"], d["g"], d["sini"], d["D"], dpc, d["f1s"], atm)
    R1, M1, M2, rw, te, a = comb_solve(d["K"], d["aR"], fm, *args)
    eps = 1e-4
    cols = []
    for (dk, da, df) in ((eps, 0, 0), (0, eps, 0), (0, 0, eps)):
        r = comb_solve(d["K"] * (1 + dk), d["aR"] * (1 + da), fm * (1 + df), *args)
        cols.append([(r[1] - M1), (r[2] - M2), (r[0] - R1)])
    Jm = np.array(cols)
    det = np.abs(np.linalg.det(np.transpose(Jm, (2, 0, 1)))) / (eps ** 3 * d["K"] * d["aR"] * fm) * (3 * fm / K1)
    a1sini = K1 * d["P"] * np.sqrt(1 - d["e2"]) / KAPPA; a1 = a1sini / d["sini"]
    lam = lam0_model(d["Tc"] - N_REF * d["P"], d["P"], d["ecw"], d["esw"], y0[10])
    lnG, sg, plx, chi2G, pm = gaia_both_signs(rng, d, a1, a1sini, lam, M2 / M1, use_gaia, scale, drop)
    pri = CHPR[chain_name]
    lw = np.log(det) - np.log(d["aR"]) + lnN(R1, *cfg.r1) + lnG + lnZ - lnN(d["aR"], *pri["aR_prior"])
    if use_m1:
        lw += ln_m1_given_r1(M1, R1, cfg)
    if pri["k_prior"] is not None:
        lw -= lnN(d["esw"], *pri["k_prior"])
    ok = (M2 > MG[0]) & (M2 < MG[-1]) & np.isfinite(lw) & (R1 > 0.5) & (R1 < 1.5)
    w = np.where(ok, np.exp(lw - lw[ok].max()), 0.0)
    tau = d["P"] * np.sqrt(1 - d["e2"]) / (2 * np.pi * d["aR"] * (1 + d["esw"]))
    RE = np.sqrt(CE * M2 * a * d["g"])
    q = M2 / M1
    return dict(w=w, M1=M1, M2=M2, R1=R1, rwd=rw, teff=te, a=a, K1=K1, fm=fm, K=d["K"], aR=d["aR"], b=d["b"], ecw=d["ecw"], esw=d["esw"], e=e,
                cosi=sg * d["ci"], abscosi=d["ci"], inc=np.degrees(np.arccos(sg * d["ci"])), P=d["P"], Tref=d["Tref"], Tc=d["Tc"], plx=plx, u1=d["u1"], u2=d["u2"], D=d["D"],
                gamF=(Sv - K1 * Sc) / Sw + rng.normal(size=N) / np.sqrt(Sw), a1sini=a1sini, a1=a1, pm=pm, chi2G=chi2G, chi2F=chi2F,
                Tch=2 * tau * np.sqrt(np.clip(1 - d["b"] ** 2, 0, None)) * 24, RE=RE, RE_R1=RE / R1,
                peak=d["K"] * S_of_b(d["b"], d["K"], d["u1"], d["u2"]), age=interp2(WG["age_" + atm], np.clip(M2, MG[0], MG[-1]), te) / 1e9,
                lam0=lam, dph=BETA_G_OVER_D * d["D"] * (1 + q) / q, frac_outside=float(1 - ok.mean()))


# ----------------------------------------------------------------------------------------------------------- route FREE
def run_free(cfg, chain_name="d_aR_rvk", seed=4, atm="H", use_gaia=True, sys=True, seed0=SEED):
    """Dynamics (FEROS (+ Gaia) + M1 + R1) and TESS geometry, pulse amplitude K left free:
    s = M_lens / M2 (R_WD from the M-R relation at M2) and, for s = 1, R_WD^2 = 2 R_E^2 - K R1^2."""
    rng = np.random.default_rng(seed0 + seed)
    d = prep(chain_name, rng, cfg, sys)
    N = len(d["K"]); dpc = 1000 / d["plx0"]; e = np.sqrt(d["e2"])
    Kh, sK, lnZ, (Sv, Sc, Sw), chi2F = feros(d["Tc"], d["P"], d["ecw"], d["esw"], cfg)
    K1 = Kh + sK * rng.normal(size=N)
    fm = mass_function(K1, d["P"], e)
    R1 = rng.normal(cfg.r1[0], cfg.r1[1], N)
    a = d["aR"] * R1 / AU_RSUN; mtot = a ** 3 / (KEP * d["P"] ** 2); M2 = m2_from_fm(fm, mtot, d["sini"]); M1 = mtot - M2
    a1sini = K1 * d["P"] * np.sqrt(1 - d["e2"]) / KAPPA; a1 = a1sini / d["sini"]
    lam = lam0_model(d["Tc"] - N_REF * d["P"], d["P"], d["ecw"], d["esw"], y0[10])
    lnG, sg, plx, chi2G, pm = gaia_both_signs(rng, d, a1, a1sini, lam, M2 / M1, use_gaia)
    pri = CHPR[chain_name]
    lw0 = np.log(3 * M2 * mtot / (d["aR"] * K1)) - np.log(d["aR"]) + ln_m1_given_r1(M1, R1, cfg) + lnG + lnZ
    if pri["aR_prior"] is not None:
        lw0 = lw0 - lnN(d["aR"], *pri["aR_prior"])
    else:                                                    # a_free: chain flat in the chord duration -> flat in a/R1
        lw0 = lw0 + np.log(d["aR"]) - np.log(d["Tch_raw"])
    if pri["k_prior"] is not None:
        lw0 -= lnN(d["esw"], *pri["k_prior"])
    mc = np.clip(M2, MG[0], MG[-1]); te = wd_teff(mc, d["D"], dpc, d["f1s"], atm); rmr = wd_R(mc, te, atm)
    twoRE2 = 2 * CE * d["g"] * M2 * a
    rw2 = twoRE2 - d["K"] * R1 ** 2
    s = (d["K"] * R1 ** 2 + rmr ** 2) / twoRE2
    ok = np.isfinite(lw0) & (M2 > MG[0]) & (M2 < MG[-1])
    w0 = np.where(ok, np.exp(lw0 - lw0[ok].max()), 0.0)
    return dict(w_r=w0 * R1 ** 2, w_s=w0 * R1 ** 2 / twoRE2, w0=w0, s=s, rw2=rw2, rmr=rmr, M1=M1, M2=M2, R1=R1, K=d["K"], aR=d["aR"], a=a,
                K1=K1, teff=te, twoRE2=twoRE2, b=d["b"], fm=fm)


# ------------------------------------------------------------------------------------------------------------- helpers
def log_budget(y, cols, names, w):
    """weighted linear regression of ln y on the logarithms of the inputs: exponents and contributions to sd(ln y)"""
    w = w / w.sum()
    X = np.c_[tuple(np.log(c) for c in cols)]
    Xc = X - (w[:, None] * X).sum(0); yv = np.log(y); yc = yv - (w * yv).sum()
    cov = (Xc * w[:, None]).T @ Xc
    beta = np.linalg.solve(cov, (Xc * w[:, None]).T @ yc)
    var = np.diag(cov)
    return dict(names=names, exponent=[float(b) for b in beta], sd_lnx=[float(v) for v in np.sqrt(var)],
                contribution_sd=[float(v) for v in np.abs(beta) * np.sqrt(var)], total_sd_ln=float(np.sqrt((w * yc ** 2).sum())),
                explained_sd=float(np.sqrt(beta @ cov @ beta)), corr_inputs=(cov / np.sqrt(np.outer(var, var))).round(3).tolist())


def sig1(p):
    """Gaussian-equivalent (one-sided) sigma of a tail probability"""
    from scipy import stats as st
    p = min(max(p, 1e-300), 1 - 1e-16)
    return float(abs(st.norm.isf(min(p, 1 - p))))


def k1_gaia():
    """Gaia K1 from the y-vector (delta method), as j03"""
    def k1_of(y): return KAPPA * y[5] / y[7] / np.sqrt(1 - y[8] ** 2 - y[9] ** 2)
    gk = np.array([(k1_of(y0 + np.eye(11)[i] * 1e-6) - k1_of(y0 - np.eye(11)[i] * 1e-6)) / 2e-6 for i in range(11)])
    return float(k1_of(y0)), float(np.sqrt(gk @ COVY @ gk))


def a0_gaia_au():
    ga = np.zeros(11); ga[1] = 1 / y0[0]; ga[0] = -y0[1] / y0[0] ** 2
    return float(y0[1] / y0[0]), float(np.sqrt(ga @ COVY @ ga))

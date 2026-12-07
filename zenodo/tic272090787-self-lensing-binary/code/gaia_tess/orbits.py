"""Orbit geometry for Gaia NSS astrometric binaries (vectorised numpy).

Conventions
-----------
* Thiele-Innes constants A,B,F,G describe the photocentre orbit (mas);
  C,H (AU) exist for AstroSpectroSB1 only.
* z (line of sight, positive away from the observer) of the photocentre/primary
  is  z = r sin(nu + omega) sin i.  The primary is *behind* its companion
  (companion transits / lenses the primary) at  nu = 90deg - omega  ("conj A"
  when omega is the true argument of periastron of the primary).  For an
  astrometry-only orbit (omega, Omega) and (omega+180, Omega+180) are
  indistinguishable, so "conj B" at nu = 270deg - omega is equally likely to be
  the lensing conjunction.  AstroSpectroSB1 resolves the ambiguity through H
  (H = a1 cos(omega) sin i): after orientation, conj A is the lensing one.
* Times: t_periastron is in days from the catalogue reference epoch
  (J2016.0 for DR3, J2017.5 for DR4), barycentric.  We convert to
  BTJD = BJD - 2457000 (the TESS time system; TCB-TDB differences are < 20 s).
"""
import numpy as np

RSUN_AU = 1.0 / 215.032
SL_COEFF = 3.652e-3      # 2 R_E^2/R1^2 for M2=1 Msun, r=1 AU, R1=1 Rsun
DUR_COEFF_H = 12.98      # central chord crossing time [h] for R1=1, a=1 AU, Mtot=1, circular


def ref_epoch_btjd(epoch_jyear):
    """BTJD of the Gaia reference epoch (t_periastron zero point)."""
    return 2451545.0 + (epoch_jyear - 2000.0) * 365.25 - 2457000.0


def ti_to_campbell(A, B, F, G):
    """Thiele-Innes -> (a0 [same unit as A], cos i, omega [rad, 0..2pi), Omega [rad, 0..pi))."""
    A, B, F, G = map(np.asarray, (A, B, F, G))
    u = 0.5 * (A * A + B * B + F * F + G * G)
    v = A * G - B * F
    a0 = np.sqrt(u + np.sqrt(np.clip((u + v) * (u - v), 0, None)))
    wpO = np.arctan2(B - F, A + G)
    wmO = np.arctan2(-B - F, A - G)
    w = 0.5 * (wpO + wmO)
    O = 0.5 * (wpO - wmO)
    neg = O < 0
    O = np.where(neg, O + np.pi, O)
    w = np.where(neg, w + np.pi, w)
    big = O >= np.pi
    O = np.where(big, O - np.pi, O)
    w = np.where(big, w - np.pi, w)
    cosi = np.clip(v / a0 ** 2, -1, 1)
    return a0, cosi, np.mod(w, 2 * np.pi), O


def orient_with_H(w, O, H):
    """AstroSpectroSB1: pick the omega branch for which H*cos(omega) >= 0 (nsstools convention)."""
    flip = (H * np.cos(w)) < 0
    return np.mod(np.where(flip, w + np.pi, w), 2 * np.pi), np.where(flip, O + np.pi, O)


def nu_to_meananom(nu, e):
    E = 2.0 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    return np.mod(E - e * np.sin(E), 2 * np.pi)


def conjunction_phase(w, e):
    """Mean-anomaly phase (0..1) and r/a at the two conjunctions.

    Returns (phA, rA, phB, rB): A at nu = pi/2 - w (primary behind for the nominal omega),
    B at nu = 3pi/2 - w.
    """
    nuA = np.pi / 2 - w
    nuB = 3 * np.pi / 2 - w
    phA = nu_to_meananom(nuA, e) / (2 * np.pi)
    phB = nu_to_meananom(nuB, e) / (2 * np.pi)
    rA = (1 - e ** 2) / (1 + e * np.sin(w))
    rB = (1 - e ** 2) / (1 - e * np.sin(w))
    return phA, rA, phB, rB


def conj_speed_factor(w, e):
    """Sky-plane relative speed at the conjunctions in units of 2 pi a / P."""
    s = np.sqrt(1 - e ** 2)
    return (1 + e * np.sin(w)) / s, (1 - e * np.sin(w)) / s


# ---------------------------------------------------------------------------
# covariance handling (order as in nsstools; correlation vector = upper triangle, column-major)
def nss_param_order(soltype):
    base = ['ra', 'dec', 'parallax', 'pmra', 'pmdec', 'a_thiele_innes', 'b_thiele_innes',
            'f_thiele_innes', 'g_thiele_innes', 'c_thiele_innes', 'h_thiele_innes']
    if soltype == 'Orbital':
        return base + ['eccentricity', 'period', 't_periastron']
    if 'OrbitalAlternative' in soltype or 'OrbitalTargetedSearch' in soltype:
        return base + ['period', 'eccentricity', 't_periastron']
    if soltype == 'AstroSpectroSB1':
        return base + ['center_of_mass_velocity', 'eccentricity', 'period', 't_periastron']
    raise ValueError(soltype)


def corr_matrix(corr_vec, n):
    """Unpack the Gaia corr_vec (first n(n-1)/2 finite entries) into an n x n correlation matrix."""
    c = np.eye(n)
    k = 0
    for j in range(n):
        for i in range(j):
            c[i, j] = c[j, i] = corr_vec[k]
            k += 1
    return c


WANT = ['parallax', 'a_thiele_innes', 'b_thiele_innes', 'f_thiele_innes', 'g_thiele_innes',
        'c_thiele_innes', 'h_thiele_innes', 'eccentricity', 'period', 't_periastron']


def draw_samples(row, nsamp, rng, use_corr=True):
    """Draw MC samples of the orbital parameters of one NSS row (dict-like).

    Uses the full correlation matrix when 'corr_vec' is present and consistent,
    otherwise independent Gaussians.  Returns dict of arrays (length nsamp), with the
    nominal solution in element 0.
    """
    st = str(row['nss_solution_type']).strip()
    names = nss_param_order(st)
    val = {k: float(row[k]) if k in row and row[k] is not None else np.nan for k in names}
    err = {k: float(row[k + '_error']) if (k + '_error') in row and row[k + '_error'] is not None else np.nan
           for k in names}
    cv = row.get('corr_vec', None) if hasattr(row, 'get') else None
    fitted = None
    cm = None
    if use_corr and cv is not None:
        cv = np.asarray(np.ma.filled(cv, np.nan), float)
        cv = cv[np.isfinite(cv)]
        # parameters that were actually fitted: those with a finite error.  ra..pmdec errors are not
        # needed here (we only use the sub-block), but they define the indexing.
        fit_flags = [True] * 5 + [np.isfinite(err[k]) for k in names[5:]]
        n = int(np.sum(fit_flags))
        if len(cv) >= n * (n - 1) // 2 and n >= 9:
            cm = corr_matrix(cv[:n * (n - 1) // 2], n)
            fitted = [k for k, f in zip(names, fit_flags) if f]
    out = {}
    want = [k for k in WANT if k in names and np.isfinite(err.get(k, np.nan)) and err[k] > 0]
    if cm is not None:
        idx = [fitted.index(k) for k in want]
        sub = cm[np.ix_(idx, idx)]
        sig = np.array([err[k] for k in want])
        cov = sub * np.outer(sig, sig)
        # guard against slightly non positive-definite matrices (float32 rounding)
        wv, V = np.linalg.eigh(cov)
        wv = np.clip(wv, 1e-12 * wv.max(), None)
        L = V * np.sqrt(wv)
        z = rng.standard_normal((nsamp, len(want)))
        d = z @ L.T
    else:
        sig = np.array([err[k] for k in want])
        d = rng.standard_normal((nsamp, len(want))) * sig
    d[0] = 0.0
    for j, k in enumerate(want):
        out[k] = val[k] + d[:, j]
    for k in WANT:
        if k not in out:
            v = val.get(k, np.nan)
            out[k] = np.full(nsamp, v if np.isfinite(v) else (0.0 if k == 'eccentricity' else np.nan))
    out['eccentricity'] = np.clip(np.abs(out['eccentricity']), 0, 0.98)
    out['_corr_used'] = cm is not None
    return out


# ---------------------------------------------------------------------------
# stellar parameters from Gaia photometry (no extinction correction)
# Pecaut & Mamajek-like dwarf sequence: BP-RP, Teff, M_G, mass, radius
_MS = np.array([
    [-0.04, 9700, 1.00, 2.30, 2.20],
    [0.25, 8080, 1.90, 1.88, 1.75],
    [0.38, 7220, 2.50, 1.59, 1.61],
    [0.59, 6510, 3.40, 1.33, 1.47],
    [0.78, 5930, 4.40, 1.08, 1.12],
    [0.82, 5770, 4.67, 1.00, 1.01],
    [0.85, 5660, 4.90, 0.98, 0.96],
    [0.98, 5280, 5.70, 0.87, 0.82],
    [1.10, 5040, 6.20, 0.78, 0.76],
    [1.41, 4440, 7.00, 0.69, 0.69],
    [1.71, 4070, 7.80, 0.63, 0.64],
    [1.84, 3850, 8.20, 0.57, 0.59],
    [2.09, 3680, 8.90, 0.50, 0.50],
    [2.30, 3550, 9.60, 0.44, 0.45],
    [2.50, 3400, 10.40, 0.37, 0.39],
    [2.83, 3200, 11.80, 0.23, 0.26],
    [3.30, 3050, 13.60, 0.16, 0.20]])


def ms_from_color(bp_rp):
    c = np.clip(bp_rp, _MS[0, 0], _MS[-1, 0])
    return (np.interp(c, _MS[:, 0], _MS[:, 1]), np.interp(c, _MS[:, 0], _MS[:, 2]),
            np.interp(c, _MS[:, 0], _MS[:, 3]), np.interp(c, _MS[:, 0], _MS[:, 4]))


def ms_absmag_from_mass(m):
    """M_G of a main-sequence star of mass m (for the AMRF class limits)."""
    return np.interp(m, _MS[::-1, 3], _MS[::-1, 2])


def bc_g(teff):
    """Gaia G bolometric correction (Andrae et al. 2018)."""
    x = np.asarray(teff, float) - 5772.0
    hot = np.polyval([-7.197e-15, 2.859e-11, -6.647e-08, 6.731e-05, 6.000e-02], x)
    cool = np.polyval([-4.183e-14, -8.966e-11, 3.737e-07, 1.977e-03, 1.749e+00], x)
    return np.where(np.asarray(teff) >= 4000, hot, cool)


def tess_mag(G, bp_rp):
    """Stassun et al. (2019) T from Gaia G and BP-RP (dwarfs); G-0.43 when colour missing."""
    c = np.asarray(bp_rp, float)
    T = G - 0.00522555 * c ** 3 + 0.0891337 * c ** 2 - 0.633923 * c + 0.0324473
    return np.where(np.isfinite(c), T, G - 0.430)


def stellar_params(G, bp_rp, plx, teff_gsp=None, logg_gsp=None):
    """Rough primary Teff, radius, mass and evolutionary flag from Gaia data.

    Returns teff, R1 [Rsun], M1 [Msun], evol (0 = MS, 1 = subgiant, 2 = giant), dMS
    (M_G minus main-sequence M_G at that colour; negative = above the MS).
    """
    G = np.asarray(G, float); c = np.asarray(bp_rp, float); plx = np.asarray(plx, float)
    MG = G + 5 * np.log10(np.clip(plx, 1e-3, None) / 100.0)
    t_ms, mg_ms, m_ms, r_ms = ms_from_color(np.where(np.isfinite(c), c, 0.82))
    teff = np.array(t_ms, float)
    if teff_gsp is not None:
        tg = np.asarray(teff_gsp, float)
        ok = np.isfinite(tg) & (tg > 3000) & (tg < 10000)
        teff = np.where(ok, tg, teff)
    teff_c = np.clip(teff, 3300, 8000)
    Mbol = MG + bc_g(teff_c)
    L = 10 ** (-0.4 * (Mbol - 4.74))
    R = np.sqrt(L) * (5772.0 / teff_c) ** 2
    dMS = MG - mg_ms
    evol = np.zeros(G.shape, int)
    evol[(dMS < -1.0)] = 1
    evol[(dMS < -2.0) & (np.where(np.isfinite(c), c, 0) > 0.85)] = 2
    evol[(R > 4.0)] = 2
    # masses: MS -> colour relation nudged by luminosity; subgiants ~ turn-off; giants 1.2
    m = np.array(m_ms, float)
    m = np.where(evol == 0, np.clip(m * 10 ** (-0.4 * dMS * 0.10), 0.1, 3.0), m)
    m = np.where(evol == 1, np.clip(np.maximum(m, 1.15), 1.0, 2.5), m)
    m = np.where(evol == 2, 1.2, m)
    R = np.clip(R, 0.1, 200.0)
    return teff, R, m, evol, dMS


# ---------------------------------------------------------------------------
# astrometric mass function / AMRF
def solve_m2_dark(a0_au, P_yr, M1):
    """Companion mass for a *dark* companion: a0^3/P^2 = M2^3/(M1+M2)^2."""
    f = np.asarray(a0_au, float) ** 3 / np.asarray(P_yr, float) ** 2
    M1 = np.asarray(M1, float)
    m2 = np.cbrt(f * M1 ** 2) + 0.1
    for _ in range(60):
        g = m2 ** 3 - f * (M1 + m2) ** 2
        dg = 3 * m2 ** 2 - 2 * f * (M1 + m2)
        m2 = np.clip(m2 - g / np.where(np.abs(dg) > 1e-12, dg, 1e-12), 1e-4, 1e3)
    return m2


def amrf(a0_mas, plx_mas, P_d, M1):
    return (a0_mas / plx_mas) * M1 ** (-1.0 / 3.0) * (P_d / 365.25) ** (-2.0 / 3.0)


def amrf_limits(M1):
    """A_MS (single MS companion) and A_triple (close MS pair companion) limits, Shahaf+ 2019 style,
    using the G-band mass-luminosity relation of the dwarf table."""
    M1 = np.atleast_1d(np.asarray(M1, float))
    q = np.linspace(0.02, 1.0, 200)[None, :]
    m2 = q * M1[:, None]
    L1 = 10 ** (-0.4 * ms_absmag_from_mass(M1))[:, None]
    S = 10 ** (-0.4 * ms_absmag_from_mass(m2)) / L1
    A_ms = np.max(q / (1 + q) ** (2 / 3) * np.abs(1 - S * (1 + q) / (q * (1 + S))), axis=1)
    qt = 2 * q
    St = 2 * S
    A_tr = np.max(qt / (1 + qt) ** (2 / 3) * np.abs(1 - St * (1 + qt) / (qt * (1 + St))), axis=1)
    return A_ms, A_tr


# ---------------------------------------------------------------------------
# self-lensing expectations
def sl_amplitude(M2, r_au, R1):
    """Uniform-disc self-lensing pulse height 2(R_E/R1)^2 (R_E << R1), minus nothing for the WD transit."""
    return SL_COEFF * M2 * r_au / R1 ** 2


def sl_duration_h(R1, a_au, Mtot, speed_factor=1.0, b=0.0):
    return DUR_COEFF_H * R1 * np.sqrt(a_au / Mtot) / speed_factor * np.sqrt(np.clip(1 - b ** 2, 0, None))


def tess_noise_1h_ppm(T):
    """Approximate TESS FFI 1-hour photometric precision (ppm) versus T magnitude."""
    T = np.asarray(T, float)
    star = 200.0 * 10 ** (0.2 * (T - 10.0))
    sky = 250.0 * 10 ** (0.4 * (T - 12.0))
    return np.sqrt(60.0 ** 2 + star ** 2 + sky ** 2)


def ld_pulse(t, t0, dur0_h, amp0, b=0.0, u1=0.40, u2=0.22):
    """Self-lensing pulse (R_E << R1 limit; Agol 2003): dF/F = amp0 * I(r)/<I> inside the disc.

    t, t0 in days; dur0_h = full central-chord crossing time 2R1/v [h]; amp0 = 2(R_E/R1)^2;
    b = impact parameter in stellar radii; quadratic limb darkening (TESS-band solar-like default).
    """
    x = (np.asarray(t) - t0) * 24.0 / (0.5 * dur0_h)          # position along chord in R1
    r2 = x * x + b * b
    inside = r2 < 1.0
    mu = np.sqrt(np.clip(1 - r2, 0, 1))
    prof = (1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / (1 - u1 / 3 - u2 / 6)
    return np.where(inside, amp0 * prof, 0.0)


# ---------------------------------------------------------------------------
def system_mc(row, M1, R1, nsamp, rng, ref_epoch=2016.0, use_corr=True):
    """Monte-Carlo the orbit of one system (row = dict with NSS values, errors and optionally corr_vec).

    Returns dict of sample arrays: P, T0 (BTJD), e, omega (rad; oriented for AstroSpectroSB1),
    cosi, a0_mas, plx, M2 (dark-companion mass), a_au, tA/tB (BTJD of the conjunction following T0),
    rA/rB (separation/a at conjunction), bA/bB (impact parameter in R1), vA/vB (speed factors).
    Element 0 is the nominal solution.
    """
    s = draw_samples(row, nsamp, rng, use_corr=use_corr)
    a0, cosi, w, Om = ti_to_campbell(s['a_thiele_innes'], s['b_thiele_innes'], s['f_thiele_innes'], s['g_thiele_innes'])
    st = str(row['nss_solution_type']).strip()
    if st == 'AstroSpectroSB1':
        C = s['c_thiele_innes']; H = s['h_thiele_innes']
        proj = np.where(np.isfinite(C), C, 0.0) * np.sin(w) + np.where(np.isfinite(H), H, 0.0) * np.cos(w)
        flip = proj < 0
        w = np.mod(np.where(flip, w + np.pi, w), 2 * np.pi)
    e = s['eccentricity']
    P = np.clip(s['period'], 1.0, None)
    plx = np.clip(s['parallax'], 1e-3, None)
    T0 = s['t_periastron'] + ref_epoch_btjd(ref_epoch)
    M2 = solve_m2_dark(a0 / plx, P / 365.25, M1)
    a_au = np.cbrt((M1 + M2) * (P / 365.25) ** 2)
    phA, rA, phB, rB = conjunction_phase(w, e)
    vA, vB = conj_speed_factor(w, e)
    k = a_au / (R1 * RSUN_AU)
    return dict(P=P, T0=T0, e=e, omega=w, cosi=cosi, a0_mas=a0, plx=plx, M2=M2, a_au=a_au,
                tA=T0 + P * phA, tB=T0 + P * phB, rA=rA, rB=rB, bA=cosi * k * rA, bB=cosi * k * rB,
                vA=vA, vB=vB, corr_used=s['_corr_used'])


def prob_conj_in_window(tc, P, t1, t2):
    """Fraction of MC samples with a conjunction (tc + kP) inside [t1, t2]."""
    k = np.ceil((t1 - tc) / P)
    return float(np.mean(tc + k * P <= t2))


def nearest_conj_offset(tc, P, t):
    """Per-sample offset (t - nearest conjunction) in days."""
    d = np.mod(t - tc + 0.5 * P, P) - 0.5 * P
    return d

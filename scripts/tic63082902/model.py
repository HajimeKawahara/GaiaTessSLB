"""Geometry-only and DA variants of the TIC 63082902 joint likelihood.

Times in BTJD TDB, velocities in km/s, angles in radians, AL in mas.
Each TESS window has its own integrated Gaussian quadratic baseline.
"""

from functools import lru_cache
from math import sqrt, log, exp, pi, sin, cos, log10
import numpy as np
from numba import njit, prange
from astropy.constants import R_sun
from joint_slb.wd import _tracks, _bandpass
from . import ROOT
from .orbit import elements, centers, state, light, EARTH, GSUN, TAU

ATM = (
    ROOT
    / "results/full_sample/candidate_272090787/epoch_refit_20261208/atmosphere_band_grid.npz"
)
MODES = {"geometry": 0, "standard": 1, "free": 2, "large": 3, "no_pulse": 4}
BASE_KEYS = (
    "period",
    "t_geo",
    "h",
    "k",
    "cosi",
    "node",
    "K",
    "m2",
    "half_chord",
    "parallax",
    "gaia",
    "apogee",
    "neid",
    "q1",
    "q2",
    "third",
    "ln_gaia",
    "ln_ext",
    "ln_phot",
    "ln_red",
    "ln_tau",
    "ln_white",
    "ln_transit",
)


def keys(model):
    if model in ("geometry", "large", "no_pulse"):
        return BASE_KEYS + ("depth", "beta", "radius")
    return (
        BASE_KEYS
        + ("t1", "log_tilted_temperature")
        + (("radius",) if model == "free" else ())
    )


@lru_cache(None)
def grids():
    rows = list(_tracks())
    for p in sorted((ROOT / "data/raw/slc6_wd_extension").glob("seq_*_thick.txt")):
        vals = np.array([s.split() for s in p.read_text().splitlines()[5::3]], float)[
            ::-1
        ]
        rows.append(
            (
                int(p.name.split("_")[1]) / 100,
                np.log(vals[:, 1]),
                np.log(vals[:, 3] / R_sun.cgs.value),
            )
        )
    mass = np.array([r[0] for r in rows])
    assert np.allclose(mass, np.arange(0.4, 1.301, 0.05))
    size = max(len(row[1]) for row in rows)
    lt = np.array(
        [np.r_[t, t[-1] + np.arange(1, size - len(t) + 1)] for _, t, _ in rows]
    )
    lr = np.array([np.pad(r, (0, size - len(r)), mode="edge") for _, _, r in rows])
    logflux = []
    temps = np.arange(3000.0, 6001.0, 5.0)
    for band in ("TESS", "G"):
        w, through = _bandpass(band)
        b = (
            2
            * np.pi
            * 299792458.0
            / (w**4 * np.expm1(0.014387768775039337 / w / temps[:, None]))
        )
        logflux.append(np.log(np.trapezoid(b * through, w, axis=1)))
    with np.load(ATM) as g:
        return (
            mass,
            lt,
            lr,
            g["DA_temp"],
            g["DA_logg"],
            g["DA_TESS"],
            g["DA_G"],
            temps,
            *logflux,
        )


@njit(cache=True)
def cooling(m, t, grid):
    mg, lt, lr = grid[:3]
    j = min(len(mg) - 2, max(0, np.searchsorted(mg, m) - 1))
    lo = np.interp(log(t), lt[j], lr[j])
    hi = np.interp(log(t), lt[j + 1], lr[j + 1])
    return exp(lo + (m - mg[j]) * (hi - lo) / (mg[j + 1] - mg[j]))


@njit(cache=True)
def surface(temp, logg, tg, gg, v):
    j = min(len(gg) - 2, max(0, np.searchsorted(gg, logg) - 1))
    a = np.interp(temp, tg, v[j])
    b = np.interp(temp, tg, v[j + 1])
    return a + (b - a) * (logg - gg[j]) / (gg[j + 1] - gg[j])


@njit(cache=True)
def emission(q, orb, mode, grid):
    m2, r1 = q[7], orb[10]
    if mode == 0 or mode >= 3:
        return q[25] * EARTH, q[23] * 1e-6, q[24], 0.0
    # Temperature at fixed m2 and r1 is log-uniform. This shear has unit
    # determinant in log T and counteracts the radius/brightness degeneracy.
    base_r = cooling(m2, 14000.0, grid) if mode == 1 else q[25] * EARTH
    t = q[23]
    temp = (
        exp(q[24])
        * (r1 / 0.66) ** 1.1
        * (0.0065 / base_r) ** 1.1
        * (t / 4400.0) ** 2.25
    )
    r = cooling(m2, temp, grid) if mode == 1 else base_r
    tg, gg, ft, fg, t1, bbt, bbg = grid[3:]
    g = log10(GSUN * m2 / r**2)
    if temp < 3000 or temp > 40000 or g < gg[0] or g > gg[-1]:
        return r, -1.0, -1.0, temp
    ratio = (r / r1) ** 2 * exp(surface(temp, g, tg, gg, ft) - np.interp(t, t1, bbt))
    gr = (r / r1) ** 2 * exp(surface(temp, g, tg, gg, fg) - np.interp(t, t1, bbg))
    return r, ratio / (1 + ratio) / (1 + q[15]), gr / (1 + gr), temp


@njit(cache=True)
def logprior(q, orb, mode):
    m1, r1, jac = orb[9:]
    if m1 < 0.25 or m1 > 1.25 or r1 < 0.35 or r1 > 1.25:
        return -np.inf
    lp = log(jac) - 0.5 * ((m1 - 0.66) / 0.08) ** 2 - 0.5 * ((r1 - 0.67) / 0.07) ** 2
    lp -= 0.5 * (q[15] / 0.03) ** 2
    # Half-normal priors on jitter and red amplitude in their natural units.
    for j, scale in enumerate((3.0, 0.25, 0.001, 0.002, 1.0, 0.1, 0.1)):
        if j != 4:
            lp += q[16 + j] - 0.5 * (exp(q[16 + j]) / scale) ** 2
    if mode == 1 or mode == 2:
        lp -= 0.5 * ((q[23] - 4400.0) / 100.0) ** 2
    if mode == 3:
        lp -= 0.5 * ((q[25] - 1.54) / 0.07) ** 2
    return lp


@njit(cache=True)
def radial(q, orb, rv, store):
    """Independent instrument origins, common extra scatter for Table 1."""
    a1 = orb[7] * orb[8]
    terms = np.zeros(3)
    for i in range(len(rv)):
        inst = int(rv[i, 3])
        v = q[10 + inst] + state(rv[i, 0], orb, a1)[4]
        var = rv[i, 2] ** 2 + exp(2 * q[16 if inst == 0 else 17])
        terms[inst] -= 0.5 * ((rv[i, 1] - v) ** 2 / var + log(TAU * var))
        if len(store):
            store[i] = v
    return terms


@njit(cache=True)
def integrate(G, n):
    """Integrate n unit-normal columns. Residual alternatives are the last columns."""
    ld = 0.0
    for i in range(n):
        v = 1 + G[i, i]
        ld += log(v)
        for j in range(i + 1, len(G)):
            f = G[i, j] / v
            for k in range(j, len(G)):
                G[j, k] -= f * G[i, k]
    return ld


@njit(cache=True)
def along_scan(q, orb, beta, ast, ix, store):
    """Exact per-transit rank-one covariance and Gaussian nuisance integrals."""
    G = np.zeros((8, 8))
    white2, common2 = exp(2 * q[21]), exp(2 * q[22])
    co, so, ci = cos(q[5]), sin(q[5]), q[4]
    a, B = orb[7:9]
    ld = len(ast) * log(TAU)
    g = np.empty(8)
    h = np.empty(8)
    for n in range(len(ix) - 1):
        h[:] = 0.0
        wt = 0.0
        for i in range(ix[n], ix[n + 1]):
            t, y, err, ct, st, pf = ast[i, :6]
            first = state(t, orb, a * B)
            second = state(t, orb, a * (B - 1))
            x = q[9] * ((1 - beta) * first[0] + beta * second[0])
            v = q[9] * ci * ((1 - beta) * first[1] + beta * second[1])
            base = x * (ct * co + st * so)
            tilt = v * (st * co - ct * so)
            if len(store):
                store[i, 0] = base + tilt
                store[i, 1] = base - tilt
            g[:6] = ast[i, 6:]
            g[6] = y - pf * q[9] - base - tilt
            g[7] = y - pf * q[9] - base + tilt
            var = err * err + white2
            ld += log(var)
            wt += 1 / var
            for j in range(8):
                coef = g[j] / var
                h[j] += coef
                for k in range(j, 8):
                    G[j, k] += coef * g[k]
        ld += log(1 + common2 * wt)
        coeff = common2 / (1 + common2 * wt)
        for j in range(8):
            for k in range(j, 8):
                G[j, k] -= coeff * h[j] * h[k]
    ld += integrate(G, 6)
    return -0.5 * (ld + G[6, 6]), -0.5 * (ld + G[7, 7])


@njit(cache=True)
def photometric(q, orb, rwd, depth, mode, phot, ix, sec, store, xe, we):
    """One Kalman recursion per event. The same whitening acts on the baseline."""
    G = np.empty((4, 4))
    state0 = np.empty(4)
    v = np.empty(4)
    jitter2, red2, tau = exp(2 * q[18]), exp(2 * q[19]), exp(q[20])
    u1 = 2 * sqrt(q[13]) * q[14]
    u2 = sqrt(q[13]) * (1 - 2 * q[14])
    dilute = 1 / (1 + q[15]) - depth
    tf, tb = centers(orb)
    loglikes = np.zeros(len(sec))
    for e in range(len(sec)):
        start, end = ix[e], ix[e + 1]
        G[:, :] = 0.0
        state0[:] = 0.0
        var = red2
        ld = (end - start) * log(TAU)
        ref = tb if sec[e] else tf
        ref += round((phot[start, 0] - ref) / q[0]) * q[0]
        for i in range(start, end):
            t, y, err, ex, dt = phot[i]
            # Maximum permitted stellar radius and local orbital speeds put all
            # contacts within 0.19 d. Center the shortcut on each trial orbit.
            f = 0.0
            if abs(t - ref) < 0.19 and (mode != 4 or sec[e]):
                f = light(t, ex, orb, q[7], rwd, u1, u2, depth, dilute, sec[e], xe, we)
            if len(store):
                store[i] = f
            v[0] = 0.02 * (1 + f)
            v[1] = v[0] * dt
            v[2] = v[1] * dt
            v[3] = y - f
            rho = exp(-(t - phot[i - 1, 0]) / tau) if i != start else 1.0
            var = rho**2 * var + (1 - rho**2) * red2
            noise = jitter2 + err**2
            total = var + noise
            ld += log(total)
            gain = var / total
            var = gain * noise
            for j in range(4):
                pred = rho * state0[j]
                v[j] -= pred
                state0[j] = pred + gain * v[j]
            for j in range(4):
                a = v[j] / total
                for k in range(j, 4):
                    G[j, k] += a * v[k]
        ld += integrate(G, 3)
        loglikes[e] = -0.5 * (G[3, 3] + ld)
    return loglikes


def limits(name):
    """Physical flat bounds, including the selected local period mode."""
    int_bounds = [
        (10.29, 10.31),
        (3266.6, 3267.0),
        (-0.10, 0.10),
        (-0.10, 0.10),
        (0.0, 0.08),
        (-pi, pi),
        (55.0, 95.0),
        (0.40001, 1.29999),
        (0.001, 0.15),
        (6.0, 8.5),
        (0.0, 50.0),
        (0.0, 50.0),
        (0.0, 50.0),
        (0.001, 0.999),
        (0.001, 0.999),
        (0.0, 0.3),
        (-12.0, 3.0),
        (-12.0, 1.0),
        (-16.0, -5.0),
        (-16.0, -4.0),
        (log(0.01), log(2.0)),
        (-16.0, 0.0),
        (-16.0, 0.0),
    ]
    if name in ("geometry", "no_pulse", "large"):
        int_bounds += [(0.0, 12000.0), (0.0, 0.04), (0.05, 2.8)]
    else:
        int_bounds += [(3000.0, 6000.0), (3.0, 16.0)]
        if name == "free":
            int_bounds.append((0.05, 2.8))
    return np.asarray(int_bounds)


def initial(name):
    q = [
        10.298575,
        3266.81465,
        0.01310,
        -0.00915,
        0.007,
        -1.378,
        73.02,
        1.085,
        0.042,
        7.235,
        23.0,
        24.25,
        24.10,
        0.43,
        0.36,
        0.018,
        log(2.0),
        log(0.08),
        log(0.0002),
        log(0.00035),
        log(0.11),
        log(0.016),
        log(0.018),
    ]
    if name in ("geometry", "no_pulse", "large"):
        q += [3700.0, 0.009, 1.54 if name == "large" else 0.75]
    else:
        q += [4400.0, log(15500.0)]
        if name == "free":
            q.append(0.78)
    return np.array(q)


@njit(cache=True)
def components(q, mode, obs, grid, xe, we):
    orb = elements(q)
    prior = logprior(q, orb, mode)
    if not np.isfinite(prior):
        return -np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    r, depth, beta, t2 = emission(q, orb, mode, grid)
    if depth <= 0:
        return -np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    phot, ix, sec, rv, ast, ax = obs
    blank = np.empty(0)
    rvs = radial(q, orb, rv, blank)
    a, b = along_scan(q, orb, beta, ast, ax, np.empty((0, 2)))
    p = photometric(q, orb, r, depth, mode, phot, ix, sec, blank, xe, we)
    return prior, rvs[0], rvs[1], rvs[2], a, b, p[~sec].sum(), p[sec].sum()


@njit(cache=True)
def density(q, mode, obs, grid, bounds, xe, we):
    for j in range(len(q)):
        if not bounds[j, 0] < q[j] < bounds[j, 1]:
            return -np.inf
    lp, ga, ap, ne, a, b, pk, sc = components(q, mode, obs, grid, xe, we)
    return lp + ga + ap + ne + np.logaddexp(a, b) - log(2.0) + pk + sc


@njit(cache=True, parallel=True)
def batch(x, mode, obs, grid, bounds, xe, we):
    result = np.empty(len(x))
    for i in prange(len(x)):
        result[i] = density(x[i], mode, obs, grid, bounds, xe, we)
    return result


def args(name, obs, order=12):
    x, w = np.polynomial.legendre.leggauss(order)
    return MODES[name], obs, grids(), limits(name), x / 2, w / 2


def detailed(q, mode, obs, grid, bounds, xe, we):
    phot, ix, sec, rv, ast, ax = obs
    orb = elements(q)
    r, depth, beta, t2 = emission(q, orb, mode, grid)
    al = np.empty((len(ast), 2))
    vel = np.empty(len(rv))
    flux = np.empty(len(phot))
    plus, minus = along_scan(q, orb, beta, ast, ax, al)
    rvlike = radial(q, orb, rv, vel)
    plike = photometric(q, orb, r, depth, mode, phot, ix, sec, flux, xe, we)
    return dict(
        flux=flux,
        al=al,
        vel=vel,
        plike=plike,
        rvlike=rvlike,
        al_like=np.array([plus, minus]),
        depth=depth,
        beta=beta,
        rwd=r,
        t2=t2,
        probability=exp(minus - np.logaddexp(plus, minus)),
    )

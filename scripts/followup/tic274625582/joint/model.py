"""SLC epoch likelihood in the TIC 63082902 orbit convention, anchored on the pulse."""
from functools import lru_cache
from math import exp, log, log10, sqrt, pi
import json

import numpy as np
from numba import njit
from joint_slb.wd import _bandpass
from scripts.tic63082902.model import grids, cooling, surface, along_scan, radial, integrate
from scripts.tic63082902.orbit import (
    TAU, GM, GSUN, RSUN_AU, AU_KMS, longitude, centers, light, relative,
)
from .prepare import DATA, PERIOD, T0

EPOCH = T0 + 47 * PERIOD
INFO = json.loads((DATA / "inputs.json").read_text())
M, R, T = INFO["star"]
KEYS = ("period", "offset", "h", "k", "b", "node", "K", "m2", "r1", "parallax", "gamma",
        "q1", "q2", "third", "ln_rv", "ln_phot", "ln_red", "ln_tau", "ln_white",
        "ln_transit", "t1", "ln_t2")
BOUNDS = np.array([
    (40.65, 40.85), (-.6, .6), (-.1, .1), (-.1, .1), (0., 1.), (-pi, pi),
    (10., 50.), (.400001, 1.299999), (.5, 3.), (2., 8.), (-80., 80.),
    (.001, .999), (.001, .999), (0., .3), (-12., 2.3), (-16., -5.),
    (-16., -4.), (log(.01), log(2.)), (-16., 0.), (-16., 0.),
    (4500., 8500.), (log(3000.01), log(39999.9)),
])
assert len(KEYS) == len(BOUNDS)


def observations():
    with np.load(DATA / "observations.npz") as src:
        return tuple(src[k] for k in ("phot", "ix", "sec", "rv", "ast", "ax"))


@lru_cache(None)
def grid():
    # Extend the primary blackbody lookup to include this hotter star.
    temp = np.arange(4500., 8501., 5.)
    bands = []
    for band in ("TESS", "G"):
        wave, throughput = _bandpass(band)
        flux = TAU * 299792458 / (wave**4 * np.expm1(.014387768775039337 / wave / temp[:, None]))
        bands.append(np.log(np.trapezoid(flux * throughput, wave, axis=1)))
    return grids()[:7] + (temp, *bands)


@njit(cache=True)
def orbit(q):
    period, dt, h, k, b, node, K, m2, r1 = q[:9]
    n = TAU / period
    e2 = h*h + k*k
    # At fixed total mass, cos(i) = b R1 / r_conj. At fixed b, sin(i) also
    # varies with mass. Include that dependence in |d M1 / d K| below.
    edge_a1 = K * sqrt(1-e2) / (AU_KMS * n)
    edge_mt = sqrt(GM / n**2 * (m2 / edge_a1)**3)
    edge_a = edge_a1 * edge_mt / m2
    alpha = r1 * RSUN_AU / edge_a * (1+k) / (1-e2)
    # a = edge_a * sqrt(sin i). Solve cos(i) sqrt(sin i) = alpha b
    # on the unique high-inclination branch.
    ci = b * alpha
    for _ in range(8):
        ci = b * alpha / (1-ci*ci)**.25
    si = sqrt(1-ci*ci)
    mt = edge_mt * si**1.5
    a = edge_a * sqrt(si)
    jac = n * (alpha / sqrt(si)) * (1.5*mt/K) / (1-.5*(ci/si)**2)
    return n, EPOCH+dt, longitude(h, k), h, k, ci, si, a, m2/mt, mt-m2, r1, jac


@njit(cache=True)
def emission(q, orb, g):
    r1, t1, t2 = q[8], q[20], exp(q[21])
    r = cooling(q[7], t2, g)
    tg, gg, ft, fg, t, bt, bg = g[3:]
    gravity = log10(GSUN * q[7] / r**2)
    if not gg[0] <= gravity <= gg[-1]:
        return r, -1., -1.
    ratio = (r/r1)**2 * exp(surface(t2, gravity, tg, gg, ft)-np.interp(t1, t, bt))
    gr = (r/r1)**2 * exp(surface(t2, gravity, tg, gg, fg)-np.interp(t1, t, bg))
    return r, ratio / (1+ratio) / (1+q[13]), gr / (1+gr)


@njit(cache=True)
def timings(orb):
    # centers() uses a geometric rear reference. Rebase without changing the orbit.
    n, front, lam, h, k = orb[:5]
    back_lam = longitude(-h, -k) - pi
    back = front + (back_lam-lam)/n
    tf, tb = centers((n, back, back_lam) + orb[3:])
    return tf, tb + TAU/n


@njit(cache=True)
def profile(q, orb, r, depth, phot, ix, sec, xe, we):
    f = np.zeros(len(phot))
    u1 = 2*sqrt(q[11])*q[12]
    u2 = sqrt(q[11])*(1-2*q[12])
    dilute = 1/(1+q[13])-depth
    tf, tb = timings(orb)
    # Conservative support in time around the nearest apparent conjunction.
    radius = 2*(q[8]+.1)*RSUN_AU/(orb[0]*orb[7]) + .03
    for j in range(len(sec)):
        c = tb if sec[j] else tf
        for i in range(ix[j], ix[j+1]):
            t = phot[i, 0]
            if abs(t-c-round((t-c)/q[0])*q[0]) < radius:
                f[i] = light(t, phot[i, 3], orb, q[7], r, u1, u2, depth, dilute, sec[j], xe, we)
    return f


@njit(cache=True)
def photometry(q, phot, ix, model):
    # The same OU innovations and 0.02 Gaussian quadratic baseline as for TIC 63082902.
    jitter, amp, tau = exp(2*q[15]), exp(2*q[16]), exp(q[17])
    mat = np.empty((4, 4))
    y, state = np.empty(4), np.empty(4)
    terms = np.empty(len(ix)-1)
    for j in range(len(terms)):
        mat[:, :] = 0.
        state[:] = 0.
        var = amp
        ld = (ix[j+1]-ix[j])*log(TAU)
        for i in range(ix[j], ix[j+1]):
            t, flux, err, ex, dt = phot[i]
            y[0] = .02*(1+model[i])
            y[1], y[2], y[3] = y[0]*dt, y[0]*dt**2, flux-model[i]
            rho = exp(-(t-phot[i-1, 0])/tau) if i != ix[j] else 1.
            var = rho**2*var + (1-rho**2)*amp
            noise = jitter + err**2
            total = var+noise
            gain = var/total
            var = gain*noise
            ld += log(total)
            for m in range(4):
                pred = rho*state[m]
                y[m] -= pred
                state[m] = pred + gain*y[m]
            for m in range(4):
                z = y[m]/total
                for l in range(m, 4):
                    mat[m, l] += z*y[l]
        ld += integrate(mat, 3)
        terms[j] = -.5*(mat[3, 3]+ld)
    return terms


@njit(cache=True)
def gaia(q, orb, beta, rv, ast, ax, vel, pos):
    # Map nuisance slots into the Selection 5 code. All RVs here are from Gaia.
    x = np.zeros(23)
    x[4], x[5], x[9], x[10], x[16] = orb[5], q[5], q[9], q[10], q[14]
    x[21], x[22] = q[18], q[19]
    lp = radial(x, orb, rv, vel)[0]
    a, b = along_scan(x, orb, beta, ast, ax, pos)
    return lp, a, b


@njit(cache=True)
def prior(q, orb):
    m1, r1, jac = orb[9:]
    if not .5 < m1 < 3.:
        return -np.inf
    lp = log(jac) - .5*((m1-M)/(.15*M))**2 - .5*((r1-R)/(.15*R))**2
    lp -= .5*((q[20]-T)/200)**2 + .5*(q[13]/.03)**2
    for i, scale in enumerate((1., .001, .002, 1., .1, .1)):
        if i != 3:
            lp += q[14+i] - .5*(exp(q[14+i])/scale)**2
    return lp


@njit(cache=True)
def density(q, obs, g, xe, we):
    for j in range(len(q)):
        if not BOUNDS[j, 0] < q[j] < BOUNDS[j, 1]:
            return -np.inf
    orb = orbit(q)
    lp = prior(q, orb)
    if not np.isfinite(lp):
        return -np.inf
    r, depth, beta = emission(q, orb, g)
    if depth < 0:
        return -np.inf
    phot, ix, sec, rv, ast, ax = obs
    rv_lp, a, b = gaia(q, orb, beta, rv, ast, ax, np.empty(0), np.empty((0, 2)))
    model = profile(q, orb, r, depth, phot, ix, sec, xe, we)
    return lp + rv_lp + np.logaddexp(a, b)-log(2.) + photometry(q, phot, ix, model).sum()


def args(order=12):
    x, w = np.polynomial.legendre.leggauss(order)
    return observations(), grid(), x/2, w/2

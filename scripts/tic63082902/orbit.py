"""Small-lens photometry and apparent Keplerian orbit in AU, days, solar units.

The observed epoch is the independent variable. Combine the primary and secondary
retardation equations separately with Kepler's equation. This avoids a nested
light-time iteration. The reference implementation is checked in validate.py.
"""

from math import pi, sqrt, sin, cos, atan2, acos
from numba import njit
from astropy import constants as ac
import numpy as np
from joint_slb.model import RSUN_AU, AU_KMS, C_AUDAY, GM

EARTH = (ac.R_earth / ac.R_sun).value
LENS = 4 * GM / (C_AUDAY * RSUN_AU) ** 2
GSUN = (ac.G * ac.M_sun / ac.R_sun**2).cgs.value
TAU = 2 * pi
# The surface-brightness integral is regular after a sin^2 change of variable.
_z, _w = np.polynomial.legendre.leggauss(12)
_u = pi * (_z + 1) / 4
_RAD, _DR = np.sin(_u) ** 2, np.sin(2 * _u) * (_w * pi / 4)
_EX, _WE = [a / 2 for a in np.polynomial.legendre.leggauss(12)]


@njit(cache=True)
def longitude(h, k):
    """Mean longitude of the primary at true longitude +pi/2."""
    s = sqrt(1 - h * h - k * k)
    return pi / 2 - 2 * atan2(h, 1 + s + k) - s * h / (1 + k)


@njit(cache=True)
def elements(q):
    # q[1] is *geometric*, before light travel, at true longitude -pi/2.
    period, tb, h, k, ci, node, K, m2, half = q[:9]
    sini = sqrt(1 - ci * ci)
    ecc2 = h * h + k * k
    n = TAU / period
    a1 = K * sqrt(1 - ecc2) / (AU_KMS * n * sini)
    mt = (GM / n**2 * (m2 / a1) ** 3) ** 0.5
    B = m2 / mt
    a = a1 / B
    sep = a / RSUN_AU * (1 - ecc2) / (1 - k)
    speed = a / RSUN_AU * n * (1 - k) / sqrt(1 - ecc2)
    r1 = sqrt((speed * half) ** 2 + (ci * sep) ** 2)
    lam = longitude(-h, -k) - pi
    jac = 1.5 * mt / K * speed**2 * half / r1 * n
    return n, tb, lam, h, k, ci, sini, a, B, mt - m2, r1, jac


@njit(cache=True)
def state(t, orb, scale):
    """Position, apparent transverse velocity, physical LOS velocity, in the orbit frame."""
    n, tb, lam, h, k, ci, si = orb[:7]
    beta = 1 / (1 + sqrt(1 - h * h - k * k))
    ax, by, ab = 1 - beta * k * k, 1 - beta * h * h, beta * h * k
    phase = (lam + n * (t - tb) + pi) % TAU - pi
    # F-h sin F + k cos F + n scale sin(i) y(F)/c = lambda(t_obs).
    d = n * scale * si / C_AUDAY
    m = phase + d * k
    hh = h - d * by
    kk = k + d * ab
    F = m
    for _ in range(5):
        sf, cf = sin(F), cos(F)
        change = (F - hh * sf + kk * cf - m) / (1 - hh * cf - kk * sf)
        F -= change
        if abs(change) < 1.0e-14:
            break
    sf, cf = sin(F), cos(F)
    x = scale * (ax * cf + ab * sf - h)
    y = scale * (by * sf + ab * cf - k)
    fdot = n / (1 - h * cf - k * sf)
    vx = scale * (-ax * sf + ab * cf) * fdot
    vy = scale * (by * cf - ab * sf) * fdot
    rt = 1 + vy * si / C_AUDAY
    return x, y, vx / rt, vy / rt, vy * si * AU_KMS


@njit(cache=True)
def relative(t, orb):
    a, B = orb[7:9]
    u = state(t, orb, a * B)
    v = state(t, orb, -a * (1 - B))
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2], u[3] - v[3])


@njit(cache=True)
def centers(orb):
    n, tb, lam, h, k = orb[:5]
    tf = tb + (longitude(h, k) - lam) / n
    for _ in range(3):
        for front in [False, True]:
            x, y, vx, vy = relative(tf if front else tb, orb)
            step = (x * vx + y * vy * orb[5] ** 2) / (vx**2 + (vy * orb[5]) ** 2)
            if front:
                tf -= step
            else:
                tb -= step
    return tf, tb


@njit(cache=True)
def overlap(z, r):
    """Overlap area in units of the stellar disc area."""
    if z >= 1 + r:
        return 0.0
    if z <= 1 - r:
        return r * r
    u = (z * z + r * r - 1) / (2 * z * r)
    v = (z * z + 1 - r * r) / (2 * z)
    # Use atan2 for the two arcs and a shared common chord.
    height = sqrt(max(0.0, (1 + r - z) * (1 + r + z) * (z + 1 - r) * (z - 1 + r))) * 0.5
    return (r * r * atan2(height, u * r * z) + atan2(height, v * z) - height) / pi


@njit(cache=True)
def blocked(z, r, u1, u2):
    """Limb-darkened disc integral, normalized to unit stellar light."""
    if z >= 1 + r:
        return 0.0
    den = 1 - u1 / 3 - u2 / 6
    if z < 1 - 4 * r:
        mu = sqrt(1 - z * z)
        m1 = mu - r * r / 8 * (1 / mu + 1 / mu**3)
        m1 -= r**4 / 192 * ((2 + z * z) / mu**5 + 3 * (2 + 3 * z * z) / mu**7)
        m2 = 1 - z * z - r * r / 2
        return r * r * (1 - u1 - u2 + (u1 + 2 * u2) * m1 - u2 * m2) / den
    low = abs(z - r)
    width = min(1.0, z + r) - low
    v = 0.0
    for j in range(len(_RAD)):
        rho = low + width * _RAD[j]
        alpha = acos(min(1.0, max(-1.0, (rho * rho + z * z - r * r) / (2 * rho * z))))
        mu = sqrt(max(0.0, 1 - rho * rho))
        v += _DR[j] * rho * alpha * mu * (u1 + 2 * u2 - u2 * mu)
    return ((1 - u1 - u2) * overlap(z, r) + 2 / pi * width * v) / den


@njit(cache=True)
def light(t, ex, orb, m2, rwd, u1, u2, depth, dilute, secondary, xe=_EX, we=_WE):
    """Average over one rectangular exposure. depth is the observed full secondary depth."""
    x, y, vx, vy = relative(t, orb)
    ci, si, r1 = orb[5], orb[6], orb[10]
    unit = RSUN_AU * r1
    rw = rwd / r1
    re = sqrt(LENS * m2 * abs(y) * si) / r1
    radius = sqrt(x * x + (ci * y) ** 2) / unit
    edge = max(rw, re) + 0.51 * ex * sqrt(vx * vx + (ci * vy) ** 2) / unit
    if radius > 1 + edge:
        return 0.0
    if secondary and radius < 1 - edge:
        return -depth
    acc = -(orb[0] ** 2) * (orb[7] / sqrt(x * x + y * y)) ** 3
    if ex == 0.0:
        if secondary:
            return -depth * overlap(radius, rw) / (rw * rw)
        return dilute * (2 * blocked(radius, re, u1, u2) - blocked(radius, rw, u1, u2))

    # Split the integral at *both* contacts, essential when the occulted
    # disc is much smaller than the sky path traversed in one exposure.
    # Quadratic sky-plane motion is retained in the integrand. A locally
    # linear contact estimate only partitions the integration domain.
    cuts = np.empty(10)
    cuts[0] = -0.5 * ex
    count = 1
    if abs(radius - 1) <= edge:
        v2 = (vx**2 + (ci * vy) ** 2) / unit**2
        vdot = (x * vx + ci**2 * y * vy) / unit**2
        for i in range(2 if secondary else 4):
            k = rw if i < 2 else re
            zc = 1 - k if i % 2 == 0 else 1 + k
            disc = vdot**2 - v2 * (radius**2 - zc**2)
            if disc <= 0.0:
                continue
            for sign in (-1.0, 1.0):
                u = (-vdot + sign * sqrt(disc)) / v2
                if -0.5 * ex < u < 0.5 * ex:
                    j = count
                    while j > 0 and cuts[j - 1] > u:
                        cuts[j] = cuts[j - 1]
                        j -= 1
                    cuts[j] = u
                    count += 1
    cuts[count] = 0.5 * ex
    ans = 0.0
    for idx in range(count):
        width = cuts[idx + 1] - cuts[idx]
        center = 0.5 * (cuts[idx] + cuts[idx + 1])
        total = 0.0
        for j in range(len(xe)):
            dt = center + xe[j] * width
            factor = 1 + 0.5 * acc * dt**2
            xx = x * factor + vx * dt
            yy = y * factor + vy * dt
            z = sqrt(xx * xx + (ci * yy) ** 2) / unit
            if secondary:
                total -= we[j] * depth * overlap(z, rw) / (rw * rw)
            else:
                rr = sqrt(LENS * m2 * abs(yy) * si) / r1
                total += (
                    we[j]
                    * dilute
                    * (2 * blocked(z, rr, u1, u2) - blocked(z, rw, u1, u2))
                )
        ans += total * width / ex
    return ans

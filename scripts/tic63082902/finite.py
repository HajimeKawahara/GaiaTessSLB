"""Finite-source opaque-lens check, independent of the inverted-transit recipe.

Integrate the two point-lens images over source points in polar coordinates
centered on the projected WD. Mask each image at the *image* plane WD limb.
The formal lens mapping assumes a point-mass exterior, rectilinear rays away
from the lens and the leading weak-field deflection. Ignore lens emission
here because it enters through the same dilution used for the main fit.
"""

import argparse
from pathlib import Path
from math import sqrt, acos, cos, sin, pi
import numpy as np
from numba import njit, prange
from scipy.linalg import cho_factor, cho_solve
from . import WORK
from .common import save, table
from .model import detailed
from .predict import noise, stratified, eval_curve, bounds
from .summarize import load
from .orbit import LENS, RSUN_AU, elements, relative, centers


def nodes(n):
    x, w = np.polynomial.legendre.leggauss(n)
    u, v = (x + 1) / 2, w / 2
    return np.sin(pi * u / 2) ** 2, v * pi / 2 * np.sin(pi * u), 1.0 - u * u, 2 * v * u


@njit(cache=True)
def source(z, e, r, u1, u2, nodes):
    """z, Einstein radius e and opaque radius r are in units of R1."""
    rho, dr, phi, dphi = nodes
    p = r / e
    # x = angular separation of the source element from the lens in
    # Einstein units. When r<e, the secondary image is visible at x<xc.
    # When r>e, both images are hidden at x<xc.
    xc = abs(p - 1 / p) if p > 0 else 1.0e20
    lim = abs(1 - z) / e
    low = max(0.0, (z - 1) / e)
    high = (z + 1) / e
    edges = np.empty(14)
    edges[0] = low
    k = 1
    for w in (lim, xc, 0.03125, 0.125, 0.50, 2.0, 8.0, 32.0, 128.0, 512.0):
        if w <= low or w >= high:
            continue
        j = k
        while j > 0 and edges[j - 1] > w:
            edges[j] = edges[j - 1]
            j -= 1
        edges[j] = w
        k += 1
    edges[k] = high
    s = 0.0
    for j in range(k):
        step = edges[j + 1] - edges[j]
        if step <= 0:
            continue
        for i in range(len(rho)):
            x = edges[j] + step * rho[i]
            a = e * x
            # x * (A_point-1)/2 in a cancellation-free form.
            sq = sqrt(x * x + 4)
            small = 2 / (sq * (x * x + 2 + x * sq))
            if p >= 1 and x < xc:
                weight = -x
            elif p < 1 and x < xc:
                weight = 2 * small
            else:
                weight = small
            # The star subtends -alpha < theta < alpha on the ring.
            base = 1 - z * z - a * a
            coeff = 2 * z * a
            if a + z <= 1:
                alpha = pi
            elif coeff == 0.0:
                continue
            else:
                alpha = acos(min(1.0, max(-1.0, -base / coeff)))
            mu = 0.0
            for h in range(len(phi)):
                mu += dphi[h] * sqrt(max(0.0, base + coeff * cos(phi[h] * alpha)))
            intensity = alpha * (
                1.0 - u1 - u2 + (u1 + 2 * u2) * mu - u2 * base
            ) - u2 * coeff * sin(alpha)
            s += intensity * weight * dr[i] * step
    return 2 * e * e * s / (pi * (1 - u1 / 3 - u2 / 6))


@njit(cache=True)
def exact_datum(t, ex, orb, m2, rwd, u1, u2, dilute, grid, xe, we):
    ci, si, r1 = orb[5], orb[6], orb[10]
    unit = r1 * RSUN_AU
    x, y, vx, vy = relative(t, orb)
    z = sqrt(x * x + (ci * y) ** 2) / unit
    # Transit of the source limb is a weak, integrable singularity. Split
    # the exposure at this point. Evaluate the orbit at every time node.
    a = -0.5 * ex
    ans = 0.0
    v = (x * vx + ci**2 * y * vy) / (unit**2 * max(z, 1e-15))
    mid = (1 - z) / v if abs(v) > 1.0e-10 else ex
    for b in (mid, 0.5 * ex):
        if b <= a or b > 0.5 * ex:
            continue
        for j in range(len(xe)):
            xx, yy, _, _ = relative(t + 0.5 * (b + a) + (b - a) * xe[j], orb)
            d = sqrt(xx * xx + (ci * yy) ** 2) / unit
            e = sqrt(LENS * m2 * abs(yy) * si) / r1
            ans += we[j] * (b - a) * source(d, e, rwd / r1, u1, u2, grid)
        a = b
    return ans * dilute / ex


@njit(cache=True, parallel=True)
def replacement(q, phot, rr, depth, grid, xe, we):
    ans = np.empty((len(q), len(phot)))
    for i in prange(len(q)):
        orb = elements(q[i])
        u = 2 * sqrt(q[i, 13]) * q[i, 14]
        v = sqrt(q[i, 13]) - u
        f = 1 / (1 + q[i, 15]) - depth[i]
        for j in range(len(phot)):
            ans[i, j] = exact_datum(
                phot[j, 0], phot[j, 3], orb, q[i, 7], rr[i], u, v, f, grid, xe, we
            )
    return ans


def compute(q, phot, rr, depth, spatial, temporal):
    x, w = np.polynomial.legendre.leggauss(temporal)
    return replacement(
        q, np.ascontiguousarray(phot), rr, depth, nodes(spatial), x * 0.5, w * 0.5
    )


def sanity():
    ratios = [0.0, 0.03, 0.3, 0.75, 0.99, 1.0, 1.1, 1.75, 2.2]
    checks = []
    for e in [0.01, 0.025, 0.07]:
        for p in ratios:
            # A centered uniform star maps to a circular annulus.
            outer = (1.0 + sqrt(1.0 + 4 * e**2)) / 2.0
            inner = e**2 / outer
            area = outer**2 - max(inner, e * p) ** 2 - 1
            value = source(0.0, e, e * p, 0.0, 0.0, nodes(16))
            checks.append(abs(value - area))
    assert max(checks) < 1.0e-10
    return dict(tests=len(checks), max_absolute_error=max(checks))


def marginal(q, phot, model):
    t, y, e, _, dt = phot.T
    design = 0.02 * (1 + model)[:, None] * np.vander(dt, 3, increasing=True)
    C = noise(q, t, e) + design @ design.T
    L = cho_factor(C)
    return -0.5 * (
        (y - model) @ cho_solve(L, y - model)
        + len(t) * np.log(2 * pi)
        + 2 * np.log(np.diag(L[0])).sum()
    )


def test(name, n, ns, nt):
    d, chain, _, a, meta = load(WORK / name)
    q = stratified(chain, n)
    phot, idx, secondary, *_ = a[1]
    cuts = [np.arange(idx[j], idx[j + 1]) for j, b in enumerate(secondary) if not b]
    subset = np.concatenate(cuts)
    p = phot[subset]
    z = [detailed(row, *a) for row in q]
    r, depth = [np.array([y[k] for y in z]) for k in ["rwd", "depth"]]
    # A separate 600s exposure at each draw's own mid-transit.
    ref = np.array([v["flux"][subset] for v in z])
    timing = np.array([centers(elements(row))[0] for row in q])

    def peak(i, num):
        x, w = np.polynomial.legendre.leggauss(num)
        row = q[i]
        u = 2 * np.sqrt(row[13]) * row[14]
        return exact_datum(
            timing[i],
            1 / 144,
            elements(row),
            row[7],
            r[i],
            u,
            np.sqrt(row[13]) - u,
            1 / (1 + row[15]) - depth[i],
            nodes(num),
            x * 0.5,
            w * 0.5,
        )

    y = compute(q, p, r, depth, ns, nt)
    check = np.unique(
        np.r_[
            0,
            1,
            n // 2,
            n - 1,
            np.argmin(r),
            np.argmax(r),
            np.argmax(np.max(abs(y - ref), axis=1)),
        ]
    )
    high = compute(q[check], p, r[check], depth[check], ns * 2, nt * 2)
    delta_max = 1e6 * np.max(abs(high - y[check]))
    rows = []
    for i, row in enumerate(q):
        exact_peak = peak(i, ns)
        basic = eval_curve(
            row, np.array([timing[i]]), np.array([1 / 144.0]), r[i], depth[i]
        )[0]
        j = 0
        dx = 0.0
        test0 = 0.0
        ref0 = 0.0
        for m, b in enumerate(secondary):
            if b:
                continue
            count = idx[m + 1] - idx[m]
            k = slice(j, j + count)
            dx += marginal(row, p[k], y[i, k]) - z[i]["plike"][m]
            test0 += marginal(row, p[k], ref[i, k])
            ref0 += z[i]["plike"][m]
            j += count
        assert abs(ref0 - test0) < 1e-5
        diff = (y[i] - ref[i]) * 1e6
        rows.append(
            dict(
                model=name,
                index=i,
                radius_solar=r[i],
                peak_ppm=basic * 1e6,
                exact_ppm=exact_peak * 1e6,
                change_peak_ppm=(exact_peak - basic) * 1e6,
                max_ppm=max(abs(diff)),
                rms_ppm=np.sqrt(np.mean(diff**2)),
                change_loglike=dx,
            )
        )
    result = dict(
        n=len(q),
        n_time=len(p),
        test_indices=check.tolist(),
        max_order_difference_ppm=delta_max,
    )
    for k in ("change_peak_ppm", "max_ppm", "rms_ppm", "change_loglike"):
        v = np.array([row[k] for row in rows])
        result[k] = {**bounds(v), "max_abs": max(abs(v))}
    print(
        name,
        "quad",
        delta_max,
        "delta ppm/lnL",
        *[
            result[k]["max_abs"]
            for k in ("change_peak_ppm", "max_ppm", "change_loglike")
        ],
        flush=True,
    )
    return rows, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "finite")
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--temporal", type=int, default=10)
    parser.add_argument("--spatial", type=int, default=12)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stats = dict(spatial=args.spatial, temporal=args.temporal, centered=sanity())
    rows = []
    for key in ["geometry", "standard", "large"]:
        group, stats[key] = test(key, args.n, args.spatial, args.temporal)
        rows.extend(group)
    table(out / "finite.csv", rows)
    save(out / "finite.json", stats)


if __name__ == "__main__":
    main()

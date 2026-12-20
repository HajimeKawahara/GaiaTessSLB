"""Independent epoch, Jacobian, flux and likelihood tests on saved draws."""

import argparse
from pathlib import Path
from math import pi
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import roots_legendre

from joint_slb import model as ref
from .model import detailed, density, elements, args
from .orbit import LENS, RSUN_AU
from .summarize import load
from .common import save


def physical(q):
    """Independent classical elements from K and the mass function."""
    P, tc, h, k, ci, node, K, m2, half = q[:9]
    e = np.hypot(h, k)
    w = np.arctan2(k, h)
    f = P * (K / ref.AU_KMS) ** 3 * (1 - e**2) ** 1.5 / (2 * pi * ref.GM)
    m1 = np.sqrt((m2 * np.sqrt(1 - ci**2)) ** 3 / f) - m2
    a = (ref.GM * (m1 + m2) * (P / (2 * pi)) ** 2) ** (1 / 3)
    r1 = (
        a
        / ref.RSUN_AU
        * np.hypot(
            ci * (1 - e**2) / (1 - k), half * 2 * pi * (1 - k) / P / np.sqrt(1 - e**2)
        )
    )
    v = -pi / 2 - w
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(v / 2), np.sqrt(1 + e) * np.cos(v / 2))
    lam = w + E - e * np.sin(E) + 2 * pi * (ref.EPOCH - tc) / P
    return dict(
        period=P,
        lambda0=lam,
        h=h,
        k=k,
        cosi=ci,
        node=node,
        m1=m1,
        m2=m2,
        r1=r1,
        gamma=0.0,
        third_light=q[15],
        q1=q[13],
        q2=q[14],
        parallax=q[9],
    )


def jacobian(q):
    columns = []
    for j, step in [(1, 0.0005), (6, 0.0005), (8, 1e-6)]:
        base = np.zeros_like(q)
        base[j] = step
        a, b = physical(q + base), physical(q - base)
        columns.append([(a[n] - b[n]) / (2 * step) for n in ("lambda0", "m1", "r1")])
    return np.log(abs(np.linalg.det(columns)))


def sky_pos(t, p, beta):
    a = (ref.GM * (p["m1"] + p["m2"]) * (p["period"] / (2 * pi)) ** 2) ** (1 / 3)
    B = p["m2"] / (p["m1"] + p["m2"])
    x, y = ref.apparent_positions(t, p, dict(a_au=a, B=B))
    return p["parallax"] * ((1 - beta) * x + beta * y)


def external_flux(t, ex, p, rwd, depth):
    """Slow retarded orbit plus independent annular and exposure integration."""
    a = (ref.GM * (p["m1"] + p["m2"]) * (p["period"] / (2 * pi)) ** 2) ** (1 / 3)
    B = p["m2"] / (p["m1"] + p["m2"])
    q, w = roots_legendre(512)
    sample = t[:, None] + 0.5 * ex[:, None] * q
    x, y = ref.apparent_positions(sample, p, dict(a_au=a, B=B))
    rel = x - y
    z = np.linalg.norm(rel[..., :2], axis=-1) / (p["r1"] * RSUN_AU)
    re = np.sqrt(LENS * p["m2"] * abs(rel[..., 2])) / p["r1"]
    r = rwd / p["r1"]
    u1 = 2 * np.sqrt(p["q1"]) * p["q2"]
    u2 = np.sqrt(p["q1"]) * (1 - 2 * p["q2"])
    s = np.zeros_like(z)
    i = rel[..., 2] > 0
    s[i] = (
        2 * ref.blocked_flux(z[i], re[i], u1, u2, 96)
        - ref.blocked_flux(z[i], r, u1, u2, 96)
    ) * (1 / (1 + p["third_light"]) - depth)
    s[~i] = -depth * np.clip(ref.blocked_flux(z[~i], r, 0, 0, 96) / r**2, 0, 1)
    return s @ (w / 2)


def dense(r, cov):
    factor = cho_factor(cov, lower=True)
    return -0.5 * (
        np.sum(r * cho_solve(factor, r), axis=0)
        + len(r) * np.log(2 * pi)
        + 2 * np.log(np.diag(factor[0])).sum()
    )


def validate_one(q, stored, a, spectral=False):
    mode, obs, grid, bounds, xe, we = a
    phot, ix, sec, rv, ast, ax = obs
    pars = physical(q)
    o = elements(q)
    z = detailed(q, *a)
    d = dict(
        replay=abs(stored - density(q, *a)),
        log_jacobian=abs(jacobian(q) - np.log(o[-1])),
    )
    vel = ref.radial_velocity(rv[:, 0], pars) + q[10 + rv[:, 3].astype(int)]
    d["rv_kms"] = np.max(abs(vel - z["vel"]))
    noise = rv[:, 2] ** 2 + np.exp(2 * q[16 + (rv[:, 3] != 0).astype(int)])
    d["rv_ll"] = abs(dense(rv[:, 1] - vel, np.diag(noise)) - z["rvlike"].sum())
    pred = []
    for sign in [1, -1]:
        sky = sky_pos(ast[:, 0], dict(pars, cosi=sign * pars["cosi"]), z["beta"])
        pred.append(np.sum(ast[:, 3:5] * sky[:, :2], axis=1))
    pred = np.array(pred).T
    d["al_mas"] = np.max(abs(pred - z["al"]))
    residual = ast[:, 1, None] - pred - q[9] * ast[:, 5, None]
    C = np.diag(ast[:, 2] ** 2 + np.exp(2 * q[21]))
    for i, j in zip(ax, ax[1:]):
        C[i:j, i:j] += np.exp(2 * q[22])
    d["al_ll"] = np.max(
        abs(dense(residual, C + ast[:, 6:] @ ast[:, 6:].T) - z["al_like"])
    )
    delta = []
    for i, j in zip(ix, ix[1:]):
        t, y, err, ex, x = phot[i:j].T
        f = z["flux"][i:j]
        X = 0.02 * (1 + f[:, None]) * np.vander(x, 3, increasing=True)
        cov = np.diag(err**2 + np.exp(2 * q[18])) + np.exp(
            2 * q[19] - abs(t[:, None] - t) / np.exp(q[20])
        )
        delta.append(dense(y - f, cov + X @ X.T))
    d["phot_ll"] = np.max(abs(np.array(delta) - z["plike"]))
    test = detailed(
        q,
        *args(
            {0: "geometry", 1: "standard", 2: "free", 3: "large", 4: "no_pulse"}[mode],
            obs,
            48,
        ),
    )
    d["quad_ppm"] = 1e6 * np.max(abs(test["flux"] - z["flux"]))
    d["quad_ll"] = abs((test["plike"] - z["plike"]).sum())
    if mode != 4:
        # Select the entire ingress/egress in one real primary and one secondary.
        subset = np.r_[ix[0] : ix[2]]
        subset = subset[abs(phot[subset, 4]) < 0.072]
        f2 = external_flux(*phot[subset][:, [0, 3]].T, pars, z["rwd"], z["depth"])
        d["independent_ppm"] = 1.0e6 * np.max(abs(z["flux"][subset] - f2))
    if spectral and mode == 1:
        from slc6.secondary import derived

        g = derived(dict(pars, t1=q[23], t2=z["t2"]))
        d.update(
            radius_solar=abs(float(g["rwd_solar"]) - z["rwd"]),
            depth_ppm=abs(float(g["secondary_depth_ppm"]) - z["depth"] * 1e6),
            G_fraction=abs(float(g["beta_g"]) - z["beta"]),
        )
    return d


def validate(folder, out, count=12):
    d, q, lp, a, meta = load(folder)
    y = q.reshape(-1, q.shape[-1])
    rng = np.random.default_rng(62815)
    idx = list(rng.choice(len(y), count, replace=False)) + [int(np.argmax(lp))]
    if d["name"] in ("geometry", "free"):
        idx.extend([np.argmin(y[:, 25]), np.argmax(y[:, 25])])
    rows = [validate_one(y[i], lp.ravel()[i], a, True) for i in idx]
    limits = dict(
        replay=1e-7,
        log_jacobian=1e-7,
        rv_kms=1e-7,
        rv_ll=1e-6,
        al_mas=1e-9,
        al_ll=3e-5,
        phot_ll=1e-6,
        quad_ppm=0.05,
        quad_ll=0.0001,
        independent_ppm=2.0,
        radius_solar=1e-9,
        depth_ppm=0.03,
        G_fraction=1e-7,
    )
    stats = {k: max(r[k] for r in rows) for k in rows[0]}
    passed = all(stats[k] < limits[k] for k in stats)
    save(
        out,
        dict(
            name=d["name"],
            indices=idx,
            values=rows,
            maximum=stats,
            limits=limits,
            passed=passed,
        ),
    )
    print(stats, flush=True)
    if not passed:
        raise ValueError("Check verification tolerances.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    validate(opt.folder, opt.out)

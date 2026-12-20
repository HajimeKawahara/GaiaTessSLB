"""Shared photospheric and opaque radius conditioned on XP and GALEX FUV.

XP measures *total* flux outside eclipse. Give its optical normalization a
common log-scale offset. The full TESS light curves enter once. They supply
both the secondary and the primary. No independent likelihood on the depth,
no prior on the emitting radius from an SED fit, and no NUV likelihood.
"""

import argparse
from pathlib import Path
from math import log, log10, exp, pi
import time
import numpy as np
from numba import njit, prange
from . import WORK
from .common import read, save, table
from .model import (
    grids,
    limits,
    logprior,
    radial,
    along_scan,
    photometric,
    cooling,
    surface,
    BASE_KEYS,
)
from .orbit import elements, EARTH, GSUN
from .sample import start, unpack
from .spectra import white, absolute
from .inputs import observations

VARIANTS = {
    "common": (False, "prf", 0.03),
    "common_track": (True, "prf", 0.03),
    "common_pipeline": (False, "pipeline", 0.03),
    "common_flexible": (False, "prf", 0.12),
}
LOGIT = np.array([4, 13, 14, 15], np.int64)


def definition(name):
    constrained, photometric_extraction, sigma = VARIANTS[name]
    values = read(WORK / "external/checks.json")
    uv = next(o["FUV"] for o in values["gr6"] if o["obsid"] == 5475)
    assert uv["artifact"] == uv["extraction"] == 0
    totals = values["xp"][0]["microjy"]
    flux = uv["microjy"]
    error = np.hypot(uv["error"], 0.05 * flux)
    keys = list(BASE_KEYS) + ["log_temperature", "log_XP_scale"]
    bounds = limits("geometry")[:25].copy()
    bounds[23] = np.log([3000.0, 40000.0])
    bounds[24] = [-0.9, 0.9]
    if not constrained:
        keys.append("radius")
        bounds = np.vstack([bounds, [0.05, 2.8]])
    return dict(
        name=name,
        phot=photometric_extraction,
        keys=keys,
        bounds=bounds,
        constrained=constrained,
        scale_width=sigma,
        conditioning=totals,
        Av=0.09,
        fuv=flux,
        fuv_error=error,
        occulting_equals_emitting=True,
        use_nuv=False,
        third_light="TESS only. XP total binary flux is conditioned on its observed mean.",
    )


def arguments(d):
    obs, meta, _ = observations(name=d["phot"])
    atm = white("DA", d["Av"])
    g, t = atm.grid
    logflux = np.ascontiguousarray(atm.values.transpose(2, 0, 1))
    scaling = np.array(
        [d["conditioning"][f] for f in ("TESS", "G")]
        + [absolute(1.0, 1.0, 1.0), d["fuv"], d["fuv_error"], d["scale_width"]]
    )
    xe, we = np.polynomial.legendre.leggauss(12)
    return (
        obs,
        grids()[:3],
        (t, g, logflux),
        scaling,
        np.array(d["bounds"]),
        xe * 0.5,
        we * 0.5,
    ), meta


@njit(cache=True)
def prediction(q, tracks, atm, s):
    temp = exp(q[23])
    radius = cooling(q[7], temp, tracks) if len(q) == 25 else q[25] * EARTH
    g = log10(GSUN * q[7] / radius**2)
    ts, gg, v = atm
    if g < gg[0] or g > gg[-1]:
        return radius, -1.0, -1.0, np.zeros(7)
    scale = s[2] * (q[9] * radius) ** 2
    flux = np.empty(7)
    for i in range(7):
        flux[i] = scale * exp(surface(temp, g, ts, gg, v[i]))
    # Flux order FUV NUV TESS G g r i. These absolute model fluxes are
    # reddened, but exclude light from the primary and any third source.
    xp = exp(q[24])
    depth = flux[2] / (s[0] * xp * (1.0 + q[15]))
    beta = flux[3] / (s[1] * xp)
    return radius, depth, beta, flux


@njit(cache=True)
def posterior_log(q, obs, tracks, atm, s, bounds, xe, we):
    for j in range(len(q)):
        if not bounds[j, 0] < q[j] < bounds[j, 1]:
            return -np.inf
    orb = elements(q)
    lp = logprior(q, orb, 0)
    if not np.isfinite(lp):
        return -np.inf
    r, d, beta, f = prediction(q, tracks, atm, s)
    if d <= 0 or d * (1 + q[15]) >= 1 or beta <= 0 or beta >= 1:
        return -np.inf
    # Independent Gaussian scale in log-flux. Constant priors in log Teff
    # and R are already in these coordinates. No depth Jacobian applies.
    lp -= 0.5 * ((q[24] / s[5]) ** 2 + ((f[0] - s[3]) / s[4]) ** 2) + log(
        2 * pi * s[4] * s[5]
    )
    phot, ix, sec, rv, ast, ax = obs
    blank = np.empty(0)
    lrv = radial(q, orb, rv, blank).sum()
    plus, minus = along_scan(q, orb, beta, ast, ax, np.empty((0, 2)))
    al = np.logaddexp(plus, minus) - log(2.0)
    lt = photometric(q, orb, r, d, 0, phot, ix, sec, blank, xe, we)
    return lp + lrv + al + lt[~sec].sum() + lt[sec].sum()


@njit(cache=True, parallel=True)
def advance_flux(y, lp, steps, coins, obs, tracks, atm, s, bounds, xe, we):
    out = np.empty_like(steps)
    vals = np.empty_like(coins)
    rates = np.zeros(len(lp))
    for i in prange(len(y)):
        u = y[i].copy()
        initial = lp[i]
        for j in range(steps.shape[1]):
            trial = u + steps[i, j]
            q, jac = unpack(trial, LOGIT, bounds)
            val = posterior_log(q, obs, tracks, atm, s, bounds, xe, we) + jac
            if val > initial + coins[i, j]:
                u = trial
                initial = val
                rates[i] += 1.0
            out[i, j] = u
            vals[i, j] = initial
    return out, vals, rates / steps.shape[1]


def run(d, args):
    opt = d["sampler"]
    rng = np.random.default_rng(opt["seed"])
    n, chains, warmup, thin = [opt[k] for k in ["n", "chains", "warmup", "thin"]]
    assert warmup % 250 == 0 and n % 250 == 0 and 250 % thin == 0
    mu, scale = start("geometry")
    mu[23:] = [log(11300.0), 0.0, 1.05]
    scale[23:] = [0.011, d["scale_width"], 0.043]
    if d["constrained"]:
        mu = mu[:-1]
        scale = scale[:-1]
        mu[7] = 0.98
        mu[23] = log(11600.0)
        mu[24] = -0.035
    first = mu + rng.normal(size=(chains, len(mu))) * scale * 0.63
    x = first.copy()
    startvals, det = zip(*(unpack(u, LOGIT, args[4]) for u in x))
    vals = np.array([posterior_log(q, *args) for q in startvals]) + det
    assert np.isfinite(vals).all()
    metric = np.diag(scale**2)
    factor = 2.22 / np.sqrt(len(mu))
    warm = []
    logp = []
    draws = []
    hist = []
    before = time.monotonic()
    for k in range(0, warmup + n, 250):
        step = (
            rng.normal(size=(chains, 250, len(mu)))
            @ np.linalg.cholesky(metric).T
            * factor
        )
        if k >= warmup:
            mix = rng.random((chains, 250))
            nuisance = mix < 0.16
            step[nuisance, :16] = 0.0
            step[nuisance, 23:] = 0.0
            step[nuisance, 16:23] *= 1.9
            surface_block = (mix >= 0.16) & (mix < 0.24)
            step[surface_block, :13] = 0.0
            step[surface_block, 16:23] = 0.0
            step[surface_block] *= 1.50
        yy, ll, accept = advance_flux(
            x, vals, step, np.log(rng.random((chains, 250))), *args
        )
        x = yy[:, -1].copy()
        vals = ll[:, -1].copy()
        hist.append(
            dict(
                step=k + 250,
                mean=accept.mean(),
                minimum=accept.min(),
                maximum=accept.max(),
                factor=factor,
            )
        )
        if k < warmup:
            warm.append(yy[:, 80::4])
            pooled = np.concatenate(warm[-7:], axis=1).reshape(-1, len(mu))
            z = 0.38 if k < 500 else (0.08 if k < 1500 else 0.005)
            metric = (1 - z) * np.cov(pooled.T) + z * np.diag(scale**2)
            factor *= np.exp(1.45 * (accept.mean() - 0.234))
        else:
            draws.append(yy[:, thin - 1 :: thin])
            logp.append(ll[:, thin - 1 :: thin])
        if k % 5000 == 0 or k + 250 in [warmup, warmup + n]:
            print(
                k + 250,
                "logp",
                np.round(np.percentile(vals, [0, 50, 100]), 1),
                "accept",
                round(accept.mean(), 3),
                "elapsed",
                round(time.monotonic() - before, 1),
                flush=True,
            )
    y = np.concatenate(draws, axis=1)
    q, lj = zip(*(unpack(u, LOGIT, args[4]) for u in y.reshape(-1, len(mu))))
    q = np.array(q).reshape(y.shape)
    det = np.array(lj).reshape(y.shape[:2])
    lp = np.concatenate(logp, axis=1) - det
    np.testing.assert_allclose(
        [posterior_log(v, *args) for v in q[:, -1]], lp[:, -1], atol=1.0e-7, rtol=0.0
    )
    return dict(q=q, lp=lp, logjac=det, metric=metric, initial=first), hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=list(VARIANTS))
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=63189908)
    p.add_argument("--chains", type=int, default=16)
    p.add_argument("--warmup", type=int, default=7500)
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--thin", type=int, default=25)
    opt = p.parse_args()
    folder = opt.out or WORK / opt.name
    folder.mkdir(parents=True, exist_ok=False)
    d = definition(opt.name)
    args, m = arguments(d)
    d["sampler"] = {k: vars(opt)[k] for k in ["seed", "chains", "warmup", "n", "thin"]}
    save(folder / "model.json", d)
    table(folder / "windows.csv", m)
    result, hist = run(d, args)
    np.savez_compressed(folder / "chains.npz", **result)
    table(folder / "acceptance.csv", hist)
    print(np.median(result["q"], axis=(0, 1))[[6, 7, 13, 23, -1]], flush=True)


if __name__ == "__main__":
    main()

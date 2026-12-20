"""Parallel random-walk Metropolis with a frozen post-warmup metric.

Pooled warmup learns covariance only. Each retained chain uses fresh independent
proposals at a fixed metric. No proposal relies on any other retained chain.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from .inputs import observations
from .common import WORK, save, table
from .model import MODES, limits, initial, keys, density, args, batch


# Parameters with nearby hard boundaries are sampled in logit coordinates.
def chart(name):
    b = limits(name)
    keys_logit = [4, 13, 14, 15]
    if name in ("geometry", "no_pulse", "large"):
        keys_logit.append(24)
    if name != "standard":
        keys_logit.append(25)
    return np.array(keys_logit, dtype=np.int64), b


def start(name):
    q = initial(name)
    s = np.array(
        [
            1.5e-5,
            0.001,
            0.00046,
            0.00045,
            0.7,
            0.026,
            0.046,
            0.055,
            0.0018,
            0.025,
            0.7,
            0.085,
            0.038,
            1.2,
            1.2,
            1.0,
            0.6,
            0.5,
            0.75,
            1.0,
            1.0,
            0.9,
            0.7,
        ]
    )
    if name in ("geometry", "no_pulse", "large"):
        s = np.r_[s, 260.0, 1.0, 0.105 if name == "large" else 0.9]
    else:
        q[24] = np.log(18250.0)
        s = np.r_[s, 100.0, 0.046]
        if name == "free":
            s = np.r_[s, 0.46]
    ix, b = chart(name)
    q[ix] = np.log((q[ix] - b[ix, 0]) / (b[ix, 1] - q[ix]))
    return q, s


@njit(cache=True)
def unpack(y, ix, b):
    q = y.copy()
    jac = 0.0
    for j in ix:
        v = np.exp(-abs(y[j]))
        u = (1 if y[j] >= 0 else v) / (1 + v)
        q[j] = b[j, 0] + u * (b[j, 1] - b[j, 0])
        jac += np.log(b[j, 1] - b[j, 0]) - abs(y[j]) - 2 * np.log1p(v)
    return q, jac


@njit(cache=True, parallel=True)
def advance(initial_y, initial_lp, steps, coins, ix, mode, obs, grid, b, xe, we):
    out = np.empty_like(steps)
    vals = np.empty_like(coins)
    accepted = np.zeros(len(initial_y))
    for i in prange(len(initial_y)):
        y = initial_y[i].copy()
        lp = initial_lp[i]
        for j in range(steps.shape[1]):
            z = y + steps[i, j]
            q, jac = unpack(z, ix, b)
            candidate = density(q, mode, obs, grid, b, xe, we) + jac
            if candidate > lp + coins[i, j]:
                y = z
                lp = candidate
                accepted[i] += 1
            out[i, j] = y
            vals[i, j] = lp
    return out, vals, accepted / steps.shape[1]


def draw(name, obs, seed, chains=24, warmup=4000, n=30000, thin=10, order=12):
    a = args(name, obs, order)
    ix, b = chart(name)
    mu, scale = start(name)
    rng = np.random.default_rng(seed)
    x = mu + scale * rng.standard_normal((chains, len(mu))) * (
        0.35 + 1.25 * rng.random((chains, 1))
    )

    def logp(x):
        q, jac = zip(*(unpack(y, ix, b) for y in x))
        return batch(np.array(q), *a) + np.array(jac)

    vals = logp(x)
    for i in range(80):
        bad = ~np.isfinite(vals)
        if not any(bad):
            break
        x[bad] = mu + scale * rng.standard_normal((sum(bad), len(mu))) * 0.8
        vals[bad] = logp(x[bad])
    assert np.all(np.isfinite(vals))
    old = x.copy()
    t = time.monotonic()
    metric = np.diag(scale**2)
    factor = 2.22 / np.sqrt(len(mu))
    warm = []
    samples = []
    logps = []
    hist = []
    assert warmup % 250 == n % 250 == 0 and 250 % thin == 0
    for step in range(0, warmup + n, 250):
        noise = rng.normal(size=(chains, 250, len(mu)))
        jumps = (noise @ np.linalg.cholesky(metric).T) * factor
        if step >= warmup:
            # A fixed, symmetric proposal mixture also visits the nuisance
            # tails where the Gaussian approximation is less accurate.
            bmove = rng.random((chains, 250))
            group = bmove < 0.16
            jumps[group, :16] = 0.0
            jumps[group, 23:] = 0.0
            jumps[group, 16:23] *= 1.9
            group = (bmove >= 0.16) & (bmove < 0.24)
            jumps[group, :13] = 0.0
            jumps[group, 16:23] = 0.0
            jumps[group, :] *= 1.5
        coins = np.log(rng.random((chains, 250)))
        yy, ll, rate = advance(x, vals, jumps, coins, ix, *a)
        x = yy[:, -1].copy()
        vals = ll[:, -1].copy()
        hist.append(
            dict(
                step=step + 250,
                mean=rate.mean(),
                min=rate.min(),
                max=rate.max(),
                jump=factor,
                best=ll.max(),
            )
        )
        if step < warmup:
            warm.append(yy[:, 80::4])
            pooled = np.concatenate(warm[-7:], axis=1).reshape(-1, len(mu))
            frac = 0.40 if step < 500 else (0.08 if step < 1500 else 0.006)
            metric = (1 - frac) * np.cov(pooled.T) + frac * np.diag(scale**2)
            factor *= np.exp(1.45 * (rate.mean() - 0.234))
        else:
            samples.append(yy[:, thin - 1 :: thin, :])
            logps.append(ll[:, thin - 1 :: thin])
        if step % 2000 == 0 or step + 250 == warmup or step + 250 == n + warmup:
            print(
                step + 250,
                np.round(np.percentile(vals, [0, 50, 100]), 1),
                round(rate.mean(), 3),
                round(factor, 3),
                round(time.monotonic() - t, 1),
                flush=True,
            )
    y = np.concatenate(samples, axis=1)
    vals = np.concatenate(logps, axis=1)
    raw = [unpack(z, ix, b) for z in y.reshape(-1, len(mu))]
    q = np.array([z[0] for z in raw]).reshape(y.shape)
    lj = np.array([z[1] for z in raw]).reshape(vals.shape)
    np.testing.assert_allclose(
        batch(q[:, -1, :], *a) + lj[:, -1], vals[:, -1], rtol=1e-11
    )
    return dict(
        q=q, lp=vals - lj, logjac=lj, starts=old, metric=metric, stepscale=factor
    ), hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=list(MODES))
    p.add_argument("--folder", type=Path)
    p.add_argument("--phot", default="prf")
    p.add_argument("--width", default=0.55, type=float)
    p.add_argument("--native", action="store_true")
    p.add_argument(
        "--gaia-only",
        action="store_true",
        help="Use Gaia RV only, retaining TESS and AL.",
    )
    p.add_argument("--seed", type=int, default=63082902)
    p.add_argument("--chains", type=int, default=24)
    p.add_argument("--warmup", type=int, default=4000)
    p.add_argument("--n", type=int, default=30000)
    p.add_argument("--thin", type=int, default=10)
    p.add_argument("--order", type=int, default=12)
    opt = p.parse_args()
    folder = opt.folder or WORK / opt.name
    folder.mkdir(parents=True, exist_ok=False)
    obs, m, s = observations(name=opt.phot, width=opt.width, native=opt.native)
    if opt.gaia_only:
        obs = (*obs[:3], obs[3][obs[3][:, 3] == 0], *obs[4:])
    table(folder / "windows.csv", m)
    kw = {
        key: getattr(opt, key)
        for key in ["seed", "chains", "warmup", "n", "thin", "order"]
    }
    save(
        folder / "model.json",
        dict(
            name=opt.name,
            mode=MODES[opt.name],
            keys=keys(opt.name),
            bounds=limits(opt.name),
            sampler=kw,
            phot=opt.phot,
            width=opt.width,
            native=opt.native,
            gaia_only=opt.gaia_only,
            ndata=[list(y.shape) for y in obs],
            skipped=s,
        ),
    )
    sample, hist = draw(opt.name, obs, **kw)
    table(folder / "acceptance.csv", hist)
    np.savez_compressed(folder / "chains.npz", **sample)
    print(
        dict(zip(keys(opt.name), np.median(sample["q"], axis=(0, 1)).tolist())),
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Final independent Metropolis chains with a frozen mixture proposal.

The pilot supplies proposals only. Timing bins partition its draws, never the
target density. Every independent proposal includes the full reverse/forward
mixture correction, even across bins. Random walks are symmetric.
"""
import argparse
from pathlib import Path
import time

import numpy as np
from numba import njit, prange
from scripts.tic63082902.sample import unpack
from .model import BOUNDS, KEYS, args, density
from .sample import CHAINS, LOGIT, SEED, start

WARM = 5000
THIN = 5


def fit_mixture(pilot):
    q = pilot[:, 500:].reshape(-1, len(KEYS)).copy()
    for j in LOGIT:
        q[:, j] = np.log((q[:, j]-BOUNDS[j, 0])/(BOUNDS[j, 1]-q[:, j]))
    # Split the early and pulse-time modes and their low-density flanks.
    ix = np.digitize(q[:, 1], [-.53, -.38, -.22, -.115, -.011, .04, .08, .125, .18])
    groups = [q[ix == i] for i in np.unique(ix) if sum(ix == i) > 100]
    weights = np.sqrt([len(z) for z in groups])
    weights = np.r_[.92*weights/weights.sum(), .08]
    groups.append(q)
    mu = np.array([z.mean(0) for z in groups])
    cov = np.array([np.cov(z.T) for z in groups])
    scale = start()[1]
    chol = np.linalg.cholesky(cov+.0001*np.diag(scale**2))
    return weights, mu, chol, np.ascontiguousarray(np.linalg.inv(chol))


@njit(cache=True)
def log_proposal(u, d, weights, mu, inv):
    logp = -np.inf
    for k in range(len(weights)):
        v = np.log(weights[k])
        for i in range(d):
            z = 0.
            for j in range(i+1):
                z += inv[k, i, j]*(u[j]-mu[k, j])
            v += np.log(inv[k, i, i])-.5*z*z
        logp = np.logaddexp(logp, v)
    return logp


@njit(cache=True, parallel=True)
def advance(x, vals, steps, sizes, coins, weights, mu, inv, obs, g, xe, we):
    keep = np.empty((len(x), steps.shape[1]//THIN, x.shape[1]))
    rates = np.zeros((len(x), 2))
    for i in prange(len(x)):
        u = x[i].copy()
        lp = vals[i]
        for j in range(steps.shape[1]):
            n = sizes[i, j]
            ratio = 0.
            if n:
                y = u.copy()
                y[:n] = steps[i, j, :n]
                ratio = (log_proposal(u, n, weights, mu, inv)
                         - log_proposal(y, n, weights, mu, inv))
            else:
                y = u + steps[i, j]
            q, jac = unpack(y, LOGIT, BOUNDS)
            trial = density(q, obs, g, xe, we)+jac
            if trial+ratio > lp+coins[i, j]:
                u, lp = y, trial
                rates[i, int(n != 0)] += 1
            if (j+1) % THIN == 0:
                keep[i, j//THIN] = unpack(u, LOGIT, BOUNDS)[0]
        x[i], vals[i] = u, lp
    return keep, rates


def run(pilot, dest, n):
    rng = np.random.default_rng(SEED+1)
    obs = args()
    with np.load(pilot) as src:
        weights, mu, chol, inv = fit_mixture(src["q"])
    x, vals = np.empty((CHAINS, len(KEYS))), np.empty(CHAINS)
    for i in range(CHAINS):
        for _ in range(100):
            j = rng.choice(len(mu), p=weights)
            x[i] = mu[j]+chol[j] @ rng.normal(size=len(KEYS))
            q, jac = unpack(x[i], LOGIT, BOUNDS)
            vals[i] = density(q, *obs)+jac
            if np.isfinite(vals[i]):
                break
    assert np.all(np.isfinite(vals))
    init = x.copy()
    samples, rates = [], []
    start_time = time.monotonic()
    assert n % 500 == 0
    for i in range(0, WARM+n, 500):
        size = CHAINS, 500
        choice = rng.choice(len(mu), size=size, p=weights)
        jumps = (chol[choice] @ rng.normal(size=(*size, len(KEYS), 1)))[..., 0]
        u = rng.random(size)
        d = np.select([u < .16, u < .37, u < .55], [len(KEYS), 11, 3], 0)
        jumps[d > 0] += mu[choice[d > 0]]
        jumps[(u >= .55) & (u < .74)] *= .38
        jumps[(u >= .74) & (u < .88), :11] = 0.
        jumps[(u >= .74) & (u < .88)] *= .58
        jumps[u >= .88, :3] = 0.
        jumps[u >= .88] *= .45
        s, r = advance(x, vals, jumps, d, np.log(rng.random(size)), weights, mu, inv, *obs)
        if i >= WARM:
            samples.append(s)
            rates.append(r.sum(1)/500)
        count = i+500
        if count % 5000 == 0 or count == 500:
            print(count, int(time.monotonic()-start_time), np.round(np.mean(r, 0)/500, 3),
                  np.round(np.percentile(x[:, 1], [10, 50, 90]), 3), flush=True)
        if samples and (count % 20000 == 0 or count == WARM+n):
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, q=np.concatenate(samples, axis=1), accept=rates,
                     starts=init, weights=weights, mu=mu, chol=chol)
            tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pilot", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--steps", type=int, default=65000)
    ar = p.parse_args()
    run(ar.pilot, ar.dest, ar.steps)

"""Adaptive warm-up and independent fixed-proposal chains as in TIC 63082902."""
import argparse
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from scripts.tic63082902.sample import unpack
from .model import BOUNDS, KEYS, PERIOD, R, T, args, density

LOGIT = np.array([4, 11, 12, 13, 21])
SEED = 274625582
CHAINS = 24
WARM = 6000
THIN = 10


def start():
    q = np.array([PERIOD, 0., .00056, .00326, .38, 2.5534, 27.5056, .60, R, 5.302,
                  -10.78, .35, .3, .02, -1.6, -9., -7.5, -2., -4., -4., T, np.log(5500.)])
    b = BOUNDS[LOGIT]
    q[LOGIT] = np.log((q[LOGIT]-b[:, 0])/(b[:, 1]-q[LOGIT]))
    scale = np.array([.003, .04, .006, .006, 1.3, .018, .21, .044, .15, .022, .21,
                      1.3, 1.3, 1., .95, .9, .8, 1., 1., .8, 180., .95])
    return q, scale


@njit(cache=True, parallel=True)
def advance(x, vals, jumps, coins, obs, g, xe, we):
    keep = np.empty((len(x), 25, x.shape[1]))
    rates = np.zeros(len(x))
    for i in prange(len(x)):
        u = x[i].copy()
        lp = vals[i]
        for j in range(250):
            y = u + jumps[i, j]
            q, jac = unpack(y, LOGIT, BOUNDS)
            trial = density(q, obs, g, xe, we) + jac
            if trial > lp + coins[i, j]:
                u, lp = y, trial
                rates[i] += 1
            if (j+1) % THIN == 0:
                keep[i, j//THIN] = u
        x[i] = u
        vals[i] = lp
    return keep, rates/250


def run(path, n):
    assert n % 250 == 0
    rng = np.random.default_rng(SEED)
    a = args()
    mu, scale = start()
    x = np.empty((CHAINS, len(KEYS)))
    vals = np.empty(CHAINS)
    for j in range(CHAINS):
        for _ in range(100):
            z = mu + scale*rng.normal(size=len(mu))*rng.uniform(.45, 1.55)
            if j % 2:
                z[:3] = [40.748415, -.43, .00864] + scale[:3]*rng.normal(size=3)*.45
            q, jac = unpack(z, LOGIT, BOUNDS)
            lp = density(q, *a)+jac
            if np.isfinite(lp):
                x[j], vals[j] = z, lp
                break
        else:
            raise ValueError("No finite start")
    init = x.copy()
    metric = np.diag(scale**2)
    factor = 2.22 / np.sqrt(len(mu))
    warm, samples, rates = [], [], []
    start_time = time.monotonic()
    for step in range(0, WARM+n, 250):
        noise = rng.normal(size=(CHAINS, 250, len(mu)))
        jumps = (noise @ np.linalg.cholesky(metric).T)*factor
        if step >= WARM:
            # Fixed symmetric mixture. Allow jumps along the timing/period
            # correlation as well as smaller within-mode and noise-only steps.
            u = rng.random((CHAINS, 250))
            jumps[u < .18] *= .28
            m = (u >= .18) & (u < .34)
            jumps[m, :14] = 0.
            jumps[m, 20:] = 0.
            jumps[m] *= 1.9
            m = (u >= .34) & (u < .44)
            jumps[m, :11] = 0.
            jumps[m, 14:20] = 0.
            jumps[m] *= 1.6
            m = (u >= .44) & (u < .57)
            jumps[m, 2:] = 0.
            jumps[m, :2] *= 1.8
        save, rate = advance(x, vals, jumps, np.log(rng.random((CHAINS, 250))), *a)
        if step < WARM:
            warm.append(save)
            pooled = np.concatenate(warm[-8:], axis=1).reshape(-1, len(mu))
            frac = .4 if step < 500 else (.08 if step < 1500 else .002)
            metric = (1-frac)*np.cov(pooled.T) + frac*np.diag(scale**2)
            factor *= np.exp(1.45*(rate.mean()-.234))
        else:
            samples.append(save)
            rates.append(rate)
        count = step + 250
        if count % 2000 == 0 or count == 250 or count == WARM+n:
            print(count, round(time.monotonic()-start_time, 1), round(factor, 3),
                  np.round(np.percentile(vals, [0, 50, 100]), 2), round(rate.mean(), 3),
                  np.round(np.percentile(x[:, 1], [10, 50, 90]), 4), flush=True)
        if samples and (count % 10000 == 0 or count == WARM+n):
            q = np.concatenate(samples, axis=1)
            for j in LOGIT:
                q[:, :, j] = BOUNDS[j, 0]+np.ptp(BOUNDS[j])/(1+np.exp(-q[:, :, j]))
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, q=q, accept=rates, starts=init, metric=metric, factor=factor)
            tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=34000)
    ar = p.parse_args()
    run(ar.output, ar.steps)

"""Recheck importance diagnostics independently of ArviZ's pairwise exponentials.

The recorded limits use ordinary likelihood ratios. For a spread larger
than 709 in the ArviZ 0.21 Pareto fit, a reciprocal exponential sum may
overflow internally on negligible grid points. Use a stable softmax to
test the tail shape and direct weighted order statistics for the limits.
"""

import csv
import numpy as np
from scipy.special import softmax
from . import WORK
from .orbit import EARTH
from .paired import aligned, windows, changes
from .inputs import lightcurves


def tail_shape(lw, reff=0.2):
    # Pareto fit to the right tail with the empirical Bayes grid and prior
    # used by ArviZ 0.21. Only the normalization method differs.
    n = len(lw)
    count = int(np.ceil(min(n / 5, 3 * np.sqrt(n / reff))))
    w = np.sort(np.exp(lw - np.max(lw)))
    excess = w[w > w[-count - 1]] - w[-count - 1]
    m = len(excess)
    grid_size = 30 + int(np.sqrt(m))
    bs = (1 - np.sqrt(grid_size / (np.arange(grid_size) + 0.5))) / (
        3 * excess[int(m / 4 + 0.5) - 1]
    ) + 1 / excess[-1]
    shape = np.mean(np.log1p(-np.outer(bs, excess)), axis=1)
    score = m * (np.log(-bs / shape) - shape - 1)
    probs = softmax(score)
    probs[probs < 10 * np.finfo(float).eps] = 0.0
    b = np.average(bs, weights=probs)
    return (np.log1p(-b * excess).sum() + 5) / (m + 10)


def check():
    before, common, *_, missing = windows(aligned())
    lost = lightcurves("prf")[1].index(missing)
    with (WORK / "paired/sensitivity.csv").open() as f:
        results = {(r["model"], r["selection"]): r for r in csv.DictReader(f)}
    for name in ("geometry", "common"):
        with np.load(WORK / name / "chains.npz") as file:
            q = file["q"].reshape(-1, 26)
        with np.load(WORK / name / "physical.npz") as file:
            radius = file["rwd"].ravel()
            depth = file["d_ppm"].ravel() / 1e6
        diff = changes(q, radius * EARTH, depth, before, common, lost)
        order = np.argsort(radius)
        for lw, key in zip(
            diff.T, ("omit_one_eclipse", "matched_front_only", "matched"), strict=True
        ):
            row = results[name, key]
            k = tail_shape(lw)
            np.testing.assert_allclose(k, float(row["pareto_k"]), atol=1.0e-8, rtol=0.0)
            ranks = np.cumsum(softmax(lw[order]))
            step = radius[order[np.searchsorted(ranks, [0.16, 0.50, 0.84, 0.95])]]
            delta = abs(
                step - np.array([float(row[x]) for x in ("r16", "r50", "r84", "r95")])
            ).max()
            assert delta < 0.001
            print(
                f"{name} {key} k={k:.7f} max quantile difference {delta:.6f} Earth radii",
                flush=True,
            )


if __name__ == "__main__":
    check()

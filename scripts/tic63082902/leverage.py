"""Sensitivity of the fixed-radius comparison to omitting foreground windows.

Draw x from the full posterior marginal over the nuisance coordinates. For
any subset S of the data, the marginalized likelihood at r is proportional to
E_x[ L_S(r,x) / integral L_all(r',x) dr' ], with the same proportionality for
all r. Unchanged RV, AL and other r-independent factors cancel exactly. Only
foreground windows are dropped, so all timings still benefit from the eclipse
measurements. We report raw weights via ESS and a Pareto tail diagnostic.
"""

from pathlib import Path
import argparse
import numpy as np
import arviz as az
from numba import njit, prange
from scipy.integrate import simpson, cumulative_trapezoid
from scipy.special import logsumexp
from . import WORK, SECTORS
from .common import read, table, save
from .model import photometric
from .orbit import elements, EARTH
from .predict import stratified
from .summarize import load

CHECK = np.array([0.75, 1.05, 1.30, 1.54])


@njit(cache=True, parallel=True)
def profiles(q, phot, ix, sec, radii, xe, we):
    out = np.empty((len(q), len(radii), len(sec)))
    for i in prange(len(q)):
        row = q[i]
        orbit = elements(row)
        for j in range(len(radii)):
            out[i, j] = photometric(
                row,
                orbit,
                radii[j] * EARTH,
                row[23] * 1e-6,
                0,
                phot,
                ix,
                sec,
                np.empty(0),
                xe,
                we,
            )
    return out


def summarize(w, grid, chains):
    # w is log likelihood relative to the full-data radius integral. The
    # large offsets reflect removal of normalized Gaussian densities.
    at = w[:, -len(CHECK) :]
    z = logsumexp(at, axis=0)
    ratio = z - z[0]
    weights = np.exp(at - z)
    ess = 1 / (weights**2).sum(axis=0)
    m = weights.reshape(chains, -1, len(CHECK)).sum(axis=1) * chains
    error = (m - m[:, 0, None]).std(ddof=1, axis=0) / np.sqrt(chains)
    # K is a weight diagnostic only. MC errors use independent chain batches.
    khat = az.psislw(at.T, reff=0.5)[1]
    logy = logsumexp(w[:, : len(grid)], axis=0)
    y = np.exp(logy - logy.max())
    cdf = cumulative_trapezoid(y, grid, initial=0)
    p95 = np.interp(0.95, cdf / cdf[-1], grid)
    return dict(
        ratio105=np.exp(ratio[1]),
        ratio130=np.exp(ratio[2]),
        ratio154=np.exp(ratio[3]),
        mc_log154=error[3],
        min_ess=ess.min(),
        max_weight=weights.max(),
        max_pareto_k=khat.max(),
        upper95=p95,
    )


def review(name, n, steps):
    d, chains, _, a, meta = load(WORK / name)
    x = stratified(chains, n)
    grid = np.linspace(*d["bounds"][-1], steps + 1)
    terms = profiles(x, *a[1][:3], np.r_[grid, CHECK], *a[-2:])
    total = terms.sum(axis=-1)
    peak = total.max(axis=1)
    area = simpson(np.exp(total[:, : len(grid)] - peak[:, None]), x=grid, axis=1)
    normalized = total - (peak + np.log(area))[:, None]
    primary = np.flatnonzero(~a[1][2])
    assert len(primary) == 8
    sets = [("all", [])]
    for sector in SECTORS:
        sets.append(
            (f"omit_s{sector}", [i for i in primary if meta[i]["sector"] == sector])
        )
    sets.extend((f"omit_k{meta[i]['cycle']}", [i]) for i in primary)
    results = []
    for key, omit in sets:
        w = normalized - terms[:, :, omit].sum(axis=-1)
        s = summarize(w, grid, len(chains))
        results.append(
            dict(
                extraction=name,
                selection=key,
                n_front=8 - len(omit),
                n_back=sum(a[1][2]),
                **s,
            )
        )
    base = read(WORK / "radius/ratios.json")[name]
    compare = np.array([results[0][k] for k in ("ratio105", "ratio130", "ratio154")])
    err = max(abs(np.log(compare / base["ratio_to_075"][1:])))
    delta = abs(results[0]["upper95"] - base["direct_draw_quantiles"][1])
    if n == 8192:
        assert err < 1.0e-5 and delta < 0.015
    leave = results[1:6]
    summary = dict(
        n=n,
        steps=steps,
        full_log_ratio_error=err,
        full_p95_error=delta,
        omit_sector_minmax={
            k: [min(r[k] for r in leave), max(r[k] for r in leave)]
            for k in ("ratio105", "ratio130", "ratio154", "upper95")
        },
        min_ess=min(r["min_ess"] for r in results),
        max_k=max(r["max_pareto_k"] for r in results),
        max_mc_log154=max(r["mc_log154"] for r in results),
    )
    print(name, summary, flush=True)
    return results, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WORK / "leverage")
    p.add_argument("--draws", type=int, default=8192)
    p.add_argument("--steps", type=int, default=56)
    opt = p.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    rows = []
    result = {}
    for name in ("geometry", "pipeline"):
        vals, summary = review(name, opt.draws, opt.steps)
        rows.extend(vals)
        result[name] = summary
    table(opt.out / "omit.csv", rows)
    save(opt.out / "leverage.json", result)


if __name__ == "__main__":
    main()

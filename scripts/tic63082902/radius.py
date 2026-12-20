"""Radius-dependent marginal likelihood and sensitivity to priors.

The geometry likelihood separates. Conditional on all coordinates except
the radius, only the TESS factors depend on R. Recompute those factors at
common radii, normalize each conditional distribution, and average with
respect to the sampled marginal posterior of the other coordinates. With a
uniform radius prior the density ratio is also the marginal likelihood ratio
between two *fixed radii* under the same nuisance priors. This is not a
comparison of independent data sets or of two atmosphere models.
"""

from pathlib import Path
import argparse
import csv
import numpy as np
from scipy.integrate import simpson, cumulative_trapezoid
from scipy.special import logsumexp
from numba import njit, prange
import matplotlib.pyplot as plt
from . import WORK
from .common import save, read, table
from .predict import (
    posterior,
    stratified,
    eval_curve,
    style,
    writefig,
    BLUE,
    PINK,
    INK,
    ORANGE,
    TEAL,
    GREY,
)
from .orbit import elements, EARTH, centers
from .model import photometric, emission
from .summarize import load


@njit(cache=True, parallel=True)
def radial_loglike(q, phot, ix, sec, radii, xe, we):
    result = np.empty((len(q), len(radii)))
    for j in prange(len(q)):
        row = q[j]
        orb = elements(row)
        for index in range(len(radii)):
            val = photometric(
                row,
                orb,
                radii[index] * EARTH,
                row[23] * 1.0e-6,
                0,
                phot,
                ix,
                sec,
                np.empty(0),
                xe,
                we,
            )
            result[j, index] = val.sum()
    return result


def wquant(r, w, probs=(0.16, 0.5, 0.84, 0.95)):
    ix = np.argsort(r)
    v = w[ix] / np.sum(w)
    return np.interp(probs, np.cumsum(v) - v / 2, r[ix])


def prior_checks(name):
    p = posterior(name)
    r = p["rwd"]
    m = (p["m1"] - 0.66) / 0.08
    v = (p["r1"] - 0.67) / 0.07
    s = p["third"] / 0.03
    logs = dict(
        original=r * 0,
        uniform_area=np.log(r),
        small_third=-0.5 * (3**2 - 1) * s * s,
        tight_primary=-1.5 * (m * m + v * v),
        broad_primary=0.5 * (1.0 - (1 / 1.4) ** 2) * (m * m + v * v),
        low_mass_center=-0.5 * ((m + 0.625) ** 2 - m * m),
        high_mass_center=-0.5 * ((m - 0.625) ** 2 - m * m),
        faint_G=-0.5 * ((p["G_fraction"] - 0.008) / 0.003) ** 2,
        illustrative_ld=-0.5
        * (((p["ld1"] - 0.55) / 0.12) ** 2 + ((p["ld2"] - 0.15) / 0.12) ** 2),
    )
    checks = []
    for key, logwt in logs.items():
        wt = np.exp(logwt - logsumexp(logwt))
        quant = wquant(r, wt)
        checks.append(
            dict(
                model=name,
                prior=key,
                weight_ess=1.0 / (wt @ wt),
                max_weight=max(wt),
                p16=quant[0],
                median=quant[1],
                p84=quant[2],
                p95=quant[3],
                above_130=wt[r > 1.30].sum(),
            )
        )
    return checks


def conditional(name, n, steps):
    d, chain, _, a, meta = load(WORK / name)
    assert d["name"] == "geometry"
    q = stratified(chain, n)
    lo, hi = d["bounds"][25]
    radii = np.linspace(lo, hi, steps + 1)
    choices = np.array([0.75, 1.05, 1.30, 1.54])
    L = radial_loglike(q, *a[1][:3], np.r_[radii, choices], *a[-2:])
    likelihood = np.exp(L - L.max(axis=1)[:, None])
    w = simpson(likelihood[:, : len(radii)], x=radii, axis=1)
    w2 = simpson(likelihood[:, : len(radii) : 2], x=radii[::2], axis=1)
    pdf = likelihood / w[:, None]
    y = pdf[:, : len(radii)].mean(axis=0)
    assert abs(simpson(y, x=radii) - 1.0) < 1.0e-6
    cdf = cumulative_trapezoid(y, radii, initial=0)
    md, p95 = np.interp([0.5, 0.95], cdf / cdf[-1], radii)
    at = pdf[:, -len(choices) :]
    by_chain = at.reshape(chain.shape[0], -1, len(choices)).mean(axis=1)
    # Values over the same 16 chains also provide a batch MC error of
    # each log ratio, including covariance with the reference radius.
    mean = at.mean(axis=0)
    mc = np.std(
        by_chain / mean - (by_chain / mean)[:, 0, None], axis=0, ddof=1
    ) / np.sqrt(len(by_chain))
    density = at / at.sum(axis=0)
    ess = 1 / (density * density).sum(axis=0)
    z = at.mean(axis=0) / at.mean(axis=0)[0]
    coarser = at * (w / w2)[:, None]
    approx = coarser.mean(axis=0) / coarser.mean(axis=0)[0]
    b = posterior(name)["rwd"]
    raw = np.quantile(b, [0.5, 0.95])
    diagnostics = dict(
        name=name,
        n=n,
        n_radii=steps + 1,
        control_radii=choices,
        ratio_to_075=z,
        log_ratio_to_075=np.log(z),
        chain_mc_error_log_ratio=mc,
        weight_ess=ess,
        max_log_ratio_discretization=max(abs(np.log(approx / z))),
        coarse_and_fine_max_norm_error=max(abs(w2 / w - 1)),
        direct_draw_quantiles=raw,
        averaged_conditional_quantiles=[md, p95],
        max_quantile_difference=max(abs(raw - [md, p95])),
    )
    print(diagnostics, flush=True)
    return diagnostics, radii, y


def trains():
    t = np.linspace(-2.3, 2.3, 301) / 24
    lines = {}
    for name in ["standard", "geometry", "large"]:
        d, chain, _, a, _ = load(WORK / name)
        y = []
        for row in stratified(chain, 256):
            orb = elements(row)
            r, depth = emission(row, orb, a[0], a[2])[:2]
            y.append(
                eval_curve(
                    row, centers(orb)[0] + t, np.full(len(t), 1 / 144.0), r, depth
                )
                * 1.0e6
            )
        lines[name] = np.quantile(y, [0.16, 0.50, 0.84], axis=0)
    return t * 24, lines


def plot(root, grid, curves, stats):
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.3, 5.05), gridspec_kw={"wspace": 0.24})
    with (WORK / "joint/bins.csv").open() as f:
        rows = [e for e in csv.DictReader(f) if int(e["secondary"]) == 0]
    t, y, e = np.array(
        [[float(r[k]) for r in rows] for k in ["hours", "flux_ppm", "se_ppm"]]
    )
    a.errorbar(
        t,
        y,
        e,
        fmt="o",
        mec="white",
        mew=0.72,
        ms=5.3,
        c=INK,
        ecolor=GREY,
        elinewidth=1.0,
        zorder=6,
    )
    t, lc = trains()
    np.savez_compressed(root / "pulses.npz", hours=t, **lc)
    for key, c, ls, name in [
        ("geometry", BLUE, "-", "Free radius"),
        ("standard", TEAL, "--", "Thick H, DA"),
        ("large", PINK, "-.", "Large-radius prior"),
    ]:
        lo, m, hi = lc[key]
        a.fill_between(t, lo, hi, color=c, alpha=0.115, lw=0)
        a.plot(t, m, lw=1.9, c=c, ls=ls, label=name)
    a.set_xlim(-2.23, 2.23)
    a.set_ylim(-1400, 2900)
    a.legend(ncol=3, loc="upper center", columnspacing=1.0, fontsize=8.6)
    a.grid(axis="y", color="#e3e8ed", lw=0.7)
    a.set_xlabel("Hours from mid-pulse")
    a.set_ylabel("Relative flux  [ppm]")
    a.set_title("a    Joint fit predictions", loc="left")
    for name, c, lab in [
        ("geometry", BLUE, "PRF extraction"),
        ("pipeline", ORANGE, "PDCSAP + QLP"),
    ]:
        level = stats[name]["direct_draw_quantiles"][1]
        b.plot(grid, curves[name], c=c, label=lab)
        b.axvline(level, color=c, lw=1.0, ls=":")
    b.axvspan(1.54 - 0.07, 1.54 + 0.07, color=PINK, lw=0, alpha=0.12)
    b.axvline(1.54, c=PINK, label="Published SED", ls="--")
    t = read(WORK / "thermal/thermal.json")["conditional"]["FUV_TESS"]["radius"]
    b.axvspan(t["p16"], t["p84"], color=TEAL, lw=0, alpha=0.16)
    b.axvline(t["median"], c=TEAL, ls="--", label="FUV + TESS")
    b.set_xlim(0, 1.92)
    b.set_ylim(bottom=0)
    b.set_xlabel(r"WD radius  [$R_{\oplus}$]")
    b.set_ylabel("Density per Earth radius")
    b.set_title("b    Opaque radius under a uniform prior", loc="left")
    b.text(
        0.98,
        0.51,
        "Dotted lines\nmark 95% limits",
        ha="right",
        va="center",
        fontsize=9,
        c=GREY,
        transform=b.transAxes,
        bbox=dict(facecolor="white", alpha=0.9, edgecolor="none"),
    )
    b.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.94,
    )
    b.grid(axis="y", color="#e3e8ed", lw=0.7)
    fig.suptitle(
        "TIC 63082902      /      Radius constraints from the foreground pulse",
        x=0.125,
        y=1.025,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    writefig(fig, root, "radius")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=8192)
    p.add_argument("--steps", type=int, default=112)
    p.add_argument("--out", type=Path, default=WORK / "radius")
    args = p.parse_args()
    assert args.steps % 4 == 0
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    stats = {}
    curves = {}
    priors = []
    for key in ["geometry", "pipeline"]:
        stats[key], grid, curves[key] = conditional(key, args.n, args.steps)
        priors.extend(prior_checks(key))
    table(root / "prior_checks.csv", priors)
    table(
        root / "marginal.csv",
        [
            dict(radius=r, **{k: v[i] for k, v in curves.items()})
            for i, r in enumerate(grid)
        ],
    )
    save(root / "ratios.json", stats)
    plot(root, grid, curves, stats)


if __name__ == "__main__":
    main()

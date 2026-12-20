"""Map flux, stellar-prior and pulse constraints to common observables.

The spectroscopic log gravity is a replacement prior experiment. The primary
radius prior is removed, retaining the mass prior, physical Jacobian and
support. We do not assume that the two APOGEE summaries are independent data.
The signed amplitude check uses the original light curves, noise model and
clock of the forced estimator. The amplitudes are not additional data.
"""

import argparse
import csv
from pathlib import Path
import numpy as np
import arviz as az
from scipy.ndimage import gaussian_filter
from scipy.special import softmax
from scipy.linalg import cho_factor, cho_solve
from numba import njit, prange
import matplotlib.pyplot as plt
from . import WORK
from .common import read, save, table
from .orbit import GSUN, EARTH, elements, light
from .model import cooling, grids
from .predict import (
    bounds,
    posterior,
    noise,
    style,
    writefig,
    BLUE,
    TEAL,
    ORANGE,
    PINK,
    GREY,
    INK,
)
from .signal_check import ephemeris, template
from .inputs import lightcurves
from .radius import wquant
from .spectra import surface_star, absolute

MODELS = (
    "geometry",
    "pipeline",
    "common",
    "common_pipeline",
    "common_flexible",
    "common_track",
)
PROBS = [0.16, 0.50, 0.84, 0.95]


def sensitivity():
    results, ck, raw = [], [], {}
    for name in MODELS:
        p = posterior(name)
        r = p["r1"]
        t = p["rwd"]
        standard = p["r_model"] if "r_model" in p else p["r_model_11000"]
        logg = np.log10(GSUN * p["m1"] / r**2)
        raw[name] = (p["m2"], t)
        # Compare fixed-CK04 primary flux to the measured scale, but do
        # not impose a CK04 likelihood on top of the starHorse priors.
        if name.startswith("common"):
            xp = read(WORK / name / "model.json")["conditioning"]
            for T in [4300, 4400, 4500]:
                f = absolute(surface_star(T)[2], r, p["parallax"])
                need = xp["TESS"] * p["XP_scale"] - p["F_TESS"]
                ck.append(
                    dict(
                        model=name,
                        T=T,
                        ratio=bounds(f / need),
                        required_r1=bounds(r * np.sqrt(need / f)),
                        photospheric_nuv=bounds(
                            absolute(surface_star(T)[1], r, p["parallax"])
                        ),
                        remaining_nuv=bounds(
                            p["missing_NUV"]
                            - absolute(surface_star(T)[1], r, p["parallax"])
                        ),
                    )
                )
        quantities = dict(
            M1=p["m1"],
            R1=r,
            logg1=logg,
            M2=p["m2"],
            R2=t,
            track=standard,
            ratio=t / standard,
            peak=p["peak"],
            depth=p["d_ppm"],
        )
        for sigma in [None, 0.02, 0.06, 0.10]:
            # Replace N(R; .67, .07) dR by N(log10 g; 4.6, s)
            # * 2 dR / (ln(10) R) at fixed primary mass.
            if sigma:
                lw = (
                    0.5 * ((r - 0.67) / 0.07) ** 2
                    - 0.5 * ((logg - 4.6) / sigma) ** 2
                    + np.log(2 / np.log(10.0) / r)
                )
                # ArviZ uses reciprocal sums of exp of log ratios for
                # the tail fit. Overflow gives a zero in those sums.
                with np.errstate(over="ignore"):
                    smoothed, khat = az.psislw(lw, reff=0.1)
                w = softmax(lw)
                diff = abs(
                    wquant(t, w, PROBS) - wquant(t, np.exp(smoothed), PROBS)
                ).max()
            else:
                w = np.ones(len(r)) / len(r)
                khat = 0.0
                diff = 0.0
            row = dict(
                model=name,
                prior=f"logg_{sigma:.2f}" if sigma else "radius",
                weight_ess=1 / (w @ w),
                max_weight=w.max(),
                pareto_k=khat,
                max_smoothing_delta_R2=diff,
            )
            for key, col in quantities.items():
                row.update(
                    {
                        key + "_" + k: v
                        for k, v in zip(
                            ("p16", "median", "p84", "p95"), wquant(col, w, PROBS)
                        )
                    }
                )
            results.append(row)
    return results, ck, raw


def weights(extraction, box):
    """Collapse the signed-template amplitude estimation to one linear form."""
    q = ephemeris()
    (phot, ix, sec), _, _ = lightcurves(extraction)
    w = np.zeros(len(phot))
    norm = 0.0
    for i in np.flatnonzero(~sec):
        cut = slice(ix[i], ix[i + 1])
        t, y, dy, ex, x = phot[cut].T
        B = np.column_stack(
            (np.vander(x, 3, increasing=True), template(q, t, ex, False, box))
        )
        Z = cho_solve(cho_factor(noise(q, t, dy)), B).T
        C = np.linalg.inv(Z @ B)
        w[cut] = C[-1] @ Z / C[-1, -1]
        norm += 1 / C[-1, -1]
    w /= norm
    result = 1e6 * (w @ phot[:, 1])
    error = 1e6 / np.sqrt(norm)
    with (WORK / "signal/signals.csv").open() as fi:
        row = next(
            x
            for x in csv.DictReader(fi)
            if x["extraction"] == extraction
            and x["kind"] == "primary"
            and x["OU"] == "True"
            and float(x["box_hours"]) == box
            and x["degree"] == "2"
            and float(x["width"]) == 0.55
            and x["native"] == "False"
        )
        np.testing.assert_allclose(
            [result, error], [float(row[k]) for k in ("amp", "se")], rtol=1e-9
        )
    keep = w != 0
    return phot[keep][:, [0, 3]], w[keep], result, error


@njit(cache=True, parallel=True)
def apply(q, t, weight, radius, depth):
    output = np.empty((len(q), weight.shape[1]))
    for i in prange(len(q)):
        orb = elements(q[i])
        u = 2 * np.sqrt(q[i, 13]) * q[i, 14]
        v = np.sqrt(q[i, 13]) - u
        scale = 1 / (1 + q[i, 15]) - depth[i]
        pred = np.array(
            [
                light(
                    a, b, orb, q[i, 7], radius[i] * EARTH, u, v, depth[i], scale, False
                )
                for a, b in t
            ]
        )
        output[i] = 1e6 * (pred @ weight)
    return output


def amplitudes(n):
    rows = []
    for phot in ["prf", "pipeline"]:
        # Pipeline uses its own recorded available event set.
        boxes = [0.0, 2.0] if phot == "prf" else [0.0]
        estimates = [weights(phot, b) for b in boxes]
        matrix = np.column_stack([a[1] for a in estimates])
        ts = estimates[0][0]
        if len(boxes) > 1:
            np.testing.assert_array_equal(ts, estimates[1][0])
        models = (
            ["no_pulse", "geometry", "standard", "large", "common", "common_track"]
            if phot == "prf"
            else ["pipeline", "common_pipeline"]
        )
        for name in models:
            with np.load(WORK / name / "chains.npz") as z:
                chain = z["q"]
            # Same stratification for the sampled and derived quantities.
            i = (
                (np.arange(n // len(chain)) + 0.5) * chain.shape[1] / (n // len(chain))
            ).astype(int)
            q = np.ascontiguousarray(chain[:, i].reshape(n, -1))
            with np.load(WORK / name / "physical.npz") as f:
                d = f["d_ppm"][:, i].ravel() * 1.0e-6
                r = f["rwd"][:, i].ravel()
            choices = [(name, r)]
            if name == "no_pulse":
                choices = [
                    (f"clock_only_R{x:.2f}", np.full(n, x)) for x in [0.75, 1.05, 1.54]
                ]
            for key, radius in choices:
                a = apply(q, ts, matrix, radius, d)
                for j, b in enumerate(boxes):
                    _, _, y, err = estimates[j]
                    est = bounds(a[:, j])
                    # Error from data only. This difference is descriptive:
                    # the physical fits share the foreground exposures.
                    rows.append(
                        dict(
                            phot=phot,
                            model=key,
                            estimator="box2h" if b else "signed",
                            observed=y,
                            formal_error=err,
                            **est,
                            excess_over_median=y - est["median"],
                        )
                    )
    return rows


def outline(ax, x, y, col):
    # Pad the finite radius boundary with empty cells for a closed
    # contour. Contours are only a smoothed display of the draws.
    a = np.arange(0.70, 1.40, 0.008)
    b = np.arange(-0.10, 2.11, 0.018)
    n, _, _ = np.histogram2d(x, y, bins=(a, b))
    h = gaussian_filter(n.T, (1.2, 1.0), mode="constant")
    h[(b[1:] + b[:-1]) / 2 < 0.05] = 0
    s = np.sort(h.ravel())[::-1]
    z = s[np.searchsorted(np.cumsum(s) / s.sum(), [0.95, 0.68])]
    coords = ((a[1:] + a[:-1]) / 2, (b[1:] + b[:-1]) / 2, h)
    ax.contourf(*coords, levels=[*z, h.max() + 1], colors=[col + "14", col + "34"])
    ax.contour(*coords, levels=z, colors=col, linewidths=[0.9, 1.35])


def display(root, raw, rows):
    style()
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(12.4, 5.5),
        gridspec_kw={"wspace": 0.40, "width_ratios": [1.13, 1]},
    )
    x = np.linspace(0.78, 1.296, 201)
    y = np.array([cooling(m, 11000.0, grids()) / EARTH for m in x])
    a.plot(x, y, lw=1.8, c=INK, label="Thick H, 11 000 K")
    for name, col, label in [
        ("geometry", BLUE, "TESS + RV + AL"),
        ("common", TEAL, "With XP + FUV"),
        ("common_pipeline", ORANGE, "With XP + FUV, pipeline"),
    ]:
        outline(a, *raw[name], col)
        a.plot([], [], lw=2, c=col, label=label)
    a.errorbar(1.08, 1.54, xerr=0.06, yerr=0.07, fmt="D", c=PINK, ms=5.6, capsize=3)
    a.text(1.08, 1.662, "Motherway et al. (SED)", ha="center", fontsize=10, c=PINK)
    a.set_xlim(0.78, 1.30)
    a.set_ylim(0, 1.8)
    a.set_xlabel(r"WD mass  [$M_\odot$]")
    a.set_ylabel(r"WD radius  [$R_\oplus$]")
    a.set_title("a    Mass and radius", loc="left")
    a.legend(
        loc="upper left",
        fontsize=8.7,
        bbox_to_anchor=(-0.017, 0.95),
        labelspacing=0.43,
        handlelength=1.5,
    )
    a.grid(axis="y", c="#e8edf2", lw=0.7)
    series = [
        ("common", "radius", "PRF", TEAL),
        ("common_pipeline", "radius", "Pipeline", ORANGE),
        ("common_flexible", "radius", "12% XP scale", TEAL),
        ("common", "logg_0.10", r"$\sigma_{\log g}=0.10$", BLUE),
        ("common", "logg_0.06", r"$\sigma_{\log g}=0.06$", BLUE),
        ("common", "logg_0.02", r"$\sigma_{\log g}=0.02$", BLUE),
        ("common_pipeline", "logg_0.02", "Pipeline, 0.02", ORANGE),
    ]
    b.axvline(1, c=INK, ls="--", lw=1.15)
    b.axhline(2.5, c=GREY, ls=":", lw=1)
    for i, (name, prior, lab, col) in enumerate(series):
        row = next(r for r in rows if (name, prior) == (r["model"], r["prior"]))
        v = row["ratio_median"]
        b.errorbar(
            v,
            i,
            xerr=[[v - row["ratio_p16"]], [row["ratio_p84"] - v]],
            fmt="o",
            c=col,
            ms=6,
            capsize=3,
        )
        b.text(1.852, i, "%.2f" % v, va="center", ha="right", color=col, fontsize=10)
    b.set_xticks(np.arange(1.0, 1.81, 0.2))
    b.set_yticks(np.arange(len(series)), [v[2] for v in series])
    b.set_ylim(len(series) - 0.25, -0.75)
    b.set_xlim(0.92, 1.89)
    b.grid(axis="x", color="#e3e8ed", lw=0.7)
    b.tick_params(axis="y", length=0, pad=7)
    b.set_title("b    With XP and FUV", loc="left")
    b.set_xlabel(r"$R_\mathrm{WD}$ / thick-H radius at fitted $M_2$, $T_2$")
    fig.text(
        0.068,
        0.995,
        "TIC 63082902     /     Sensitivity to the primary and the flux scale",
        size=13,
        weight="bold",
    )
    writefig(fig, root, "mass_radius")


def main():
    opts = argparse.ArgumentParser()
    opts.add_argument("--out", type=Path, default=WORK / "closure")
    opts.add_argument("--n", type=int, default=2048)
    args = opts.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    assert args.n % 16 == 0 and args.n <= 48000
    rows, ck, raw = sensitivity()
    table(args.out / "priors.csv", rows)
    save(args.out / "primary_flux.json", ck)
    display(args.out, raw, rows)
    print(
        "lowest ESS",
        min(r["weight_ess"] for r in rows),
        "max k",
        max(r["pareto_k"] for r in rows),
        flush=True,
    )
    values = amplitudes(args.n)
    table(args.out / "amplitudes.csv", values)
    print("signed comparisons", len(values))


if __name__ == "__main__":
    main()

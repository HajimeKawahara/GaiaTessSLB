"""Compare the reductions on an identical set of native TESS frames.

The unmodified pipeline windows are a subset of the selected PRF frames.
Match individual exposures before binning. Use the pipeline times, sampling
and exposure widths for both reductions in the matched comparisons. Keep
the original flux normalizations and noise calibrations. No radius ratio
uses the two reductions as independent data.
"""

from pathlib import Path
import argparse
import csv
import arviz as az
import numpy as np
from numba import njit, prange
from scipy.special import softmax
from scipy.linalg import cho_factor, cho_solve
from . import WORK, SECTORS
from .common import DATA, ROCK, read, save, table
from .inputs import series, bin10, lightcurves
from .orbit import elements, EARTH, _EX, _WE
from .model import photometric
from .radius import wquant
from .signal_check import template, ephemeris, solve
from .predict import style, writefig, noise, BLUE, TEAL, ORANGE, GREY

# The difference is in flux or in the reduction, never in the clock.
NAMES = ("prf", "pipeline", "sap_all")


def aligned():
    """Matched native time series over the entire five sectors for controls."""
    groups = {}
    for meta in read(DATA / "sectors.json"):
        sector = meta["sector"]
        if sector not in SECTORS:
            continue
        with np.load(DATA / f"s{sector}.npz") as d:
            a, b, c = [series(d, name) for name in NAMES]
        np.testing.assert_array_equal(b[0], c[0])
        i = np.searchsorted(a[0], b[0] - 1 / 86400)
        i = np.minimum(i, a[0].size - 1)
        delta = (a[0][i] - b[0]) * 86400
        ok = abs(delta) < 1
        assert len(np.unique(i[ok])) == ok.sum()
        groups[sector] = (
            b[0][ok],
            meta["cadence"],
            delta[ok],
            [(a[1][i[ok]], a[2][i[ok]]), (b[1][ok], b[2][ok]), (c[1][ok], c[2][ok])],
        )
    return groups


def block(group, center):
    t, cad, offset, data = group
    dt = t - center
    use = abs(dt) < 0.55
    core = dt[abs(dt) < 0.14]
    if (
        use.sum() < 30
        or np.any(abs(t[use] - ROCK) < 0.25)
        or len(core) < 0.6 * 0.28 / cad
        or np.diff(core).max(initial=0) > max(0.04, 2.5 * cad)
        or min(np.sum(use & (dt < -0.25)), np.sum(use & (dt > 0.25))) < 10
    ):
        return None
    result = []
    for y, e in data:
        tt, yy, dy, ex = bin10(t[use], y[use], e[use], cad)
        result.append(np.column_stack((tt, yy, dy, ex, tt - center)))
    return result, use.sum(), abs(offset[use]).max()


def windows(groups):
    before, meta0, _ = lightcurves("prf")
    pipeline, meta, _ = lightcurves("pipeline")
    sap = lightcurves("sap_all")[0]
    old = {(v["sector"], v["cycle"], v["kind"]): v for v in meta0}
    blocks = []
    audit = []
    for j, event in enumerate(meta):
        match = old.pop((event["sector"], event["cycle"], event["kind"]))
        result, native, offset = block(groups[event["sector"]], event["center"])
        sl = slice(*pipeline[1][j : j + 2])
        assert native == event["native"]
        # This equality guarantees that no selected pipeline frame is lost.
        np.testing.assert_array_equal(result[1], pipeline[0][sl])
        np.testing.assert_array_equal(result[2], sap[0][sl])
        audit.append({**event, "prf_native": match["native"], "clock_max_s": offset})
        blocks.append(result)
    assert len(old) == 1 and (71, -2, "secondary") in old
    missing = next(iter(old.values()))
    common = (np.vstack([p[0] for p in blocks]), *pipeline[1:])
    assert len(common[0]) == len(pipeline[0])
    return before, common, meta, blocks, audit, missing


@njit(cache=True, parallel=True)
def changes(q, r, d, old, new, lost):
    """Per draw log likelihood changes, with all other terms cancelling."""
    out = np.empty((len(q), 3))
    for i in prange(len(q)):
        row = q[i]
        orb = elements(row)
        a = photometric(
            row, orb, r[i], d[i], 0, old[0], old[1], old[2], np.empty(0), _EX, _WE
        )
        b = photometric(
            row, orb, r[i], d[i], 0, new[0], new[1], new[2], np.empty(0), _EX, _WE
        )
        delta_front = b[~new[2]].sum() - a[~old[2]].sum()
        out[i, 0] = -a[lost]
        out[i, 1] = delta_front
        out[i, 2] = b.sum() - a.sum()
    return out


def compare(name, before, common, thin):
    """Importance reweight the old PRF posterior under a different mask.

    No new flux is added. In particular, each PRF light curve uses its own
    originally estimated first-difference errors including in the restricted
    likelihood. The covariance and integrated baseline are reevaluated.
    """
    with np.load(WORK / name / "chains.npz") as file:
        q = np.ascontiguousarray(file["q"][:, ::thin, :])
    with np.load(WORK / name / "physical.npz") as file:
        r, d = [file[key][:, ::thin].ravel() for key in ("rwd", "d_ppm")]
    assert q.shape[0] == 16
    rows = []
    if name in ("geometry", "common"):
        meta = lightcurves("prf")[1]
        lost = next(
            i
            for i, x in enumerate(meta)
            if (x["sector"], x["cycle"], x["kind"]) == (71, -2, "secondary")
        )
        x = q.reshape(-1, q.shape[-1])
        diff = changes(x, r * EARTH, d * 1.0e-6, before, common, lost)
        # Cross-check the complete photometric likelihood changes by direct summation.
        for i in np.linspace(0, len(r) - 1, 8, dtype=int):

            def loglike(bundle):
                return photometric(
                    x[i],
                    elements(x[i]),
                    r[i] * EARTH,
                    d[i] * 1.0e-6,
                    0,
                    *bundle,
                    np.empty(0),
                    _EX,
                    _WE,
                )

            u, v = loglike(before), loglike(common)
            np.testing.assert_allclose(
                diff[i],
                [
                    -u[lost],
                    v[~common[2]].sum() - u[~before[2]].sum(),
                    v.sum() - u.sum(),
                ],
                rtol=1.0e-9,
                atol=1.0e-8,
            )
        cases = [
            ("original", np.zeros(len(r))),
            *zip(("omit_one_eclipse", "matched_front_only", "matched"), diff.T),
        ]
    else:
        cases = [("matched", np.zeros(len(r)))]
    curves = {}
    for label, lw in cases:
        weights = softmax(lw)
        if np.ptp(lw) > 0:
            smoothed, k = az.psislw(lw, reff=0.2)
            ps = np.exp(smoothed)
        else:
            ps = weights
            k = 0.0
        rd = wquant(r, weights)
        dd = wquant(d, weights)
        # Between-chain batch errors on the reported statistic.
        chain = np.arange(len(r)) // q.shape[1]
        jacks = []
        for i in range(q.shape[0]):
            keep = chain != i
            jacks.append(wquant(r[keep], weights[keep]))
        err = np.std(jacks, axis=0) * np.sqrt(q.shape[0] - 1)
        rows.append(
            dict(
                model=name,
                selection=label,
                n=len(r),
                weight_ess=1 / np.sum(weights**2),
                max_weight=weights.max(),
                pareto_k=k,
                ps_delta=np.max(abs(wquant(r, ps) - rd)),
                r16=rd[0],
                r50=rd[1],
                r84=rd[2],
                r95=rd[3],
                mc_r50=err[1],
                mc_r95=err[3],
                depth16=dd[0],
                depth50=dd[1],
                depth84=dd[2],
            )
        )
        if label in ("original", "matched"):
            curves[label] = (r, weights)
    return rows, curves


def projection(q, cols, back, shift=0.0, reference=1, box=0.0):
    """Apply identical GLS time and amplitude weights to three extractions."""
    t, y, dy, ex, x = cols[reference].T
    A = template(q, t - shift, ex, back, box)
    M = np.column_stack((np.ones(len(t)), x, x * x, A))
    P = cho_solve(cho_factor(noise(q, t, dy)), M).T
    V = np.linalg.inv(P @ M)
    w = V[-1] @ P
    np.testing.assert_allclose(w @ M, [0, 0, 0, 1], atol=1.0e-9)
    flux = np.stack([c[:, 1] for c in cols])
    amplitudes = 1.0e6 * (flux @ w)
    np.testing.assert_allclose(
        amplitudes[0] - amplitudes[1], (flux[0] - flux[1]) @ w * 1.0e6, atol=1.0e-8
    )
    error = V[-1, -1] ** 0.5 * 1.0e6
    if shift == 0.0:
        np.testing.assert_allclose(
            [amplitudes[reference], error],
            solve(q, cols[reference], back, box=box),
            rtol=1.0e-10,
            atol=1.0e-7,
        )
    return amplitudes, error


def combine(rows):
    a = np.array([v[0] for v in rows])
    e = np.array([v[1] for v in rows])
    wt = 1 / e**2
    mean = wt @ a / wt.sum()
    return dict(
        n=len(rows),
        **dict(zip(NAMES, mean)),
        difference=mean[0] - mean[1],
        reference_se=1 / np.sqrt(wt.sum()),
    )


def tests(groups, meta, blocks):
    q = ephemeris()
    estimates = []
    individual = []
    for back in (False, True):
        kind = "secondary" if back else "primary"
        for ref in (1, 0):
            for box in (0.0, 2.0):
                rows = []
                for event, cols in zip(meta, blocks, strict=True):
                    if event["kind"] == kind:
                        a, err = projection(q, cols, back, reference=ref, box=box)
                        rows.append((a, err))
                        if ref == 1 and box == 0:
                            individual.append(
                                dict(
                                    kind=kind,
                                    sector=event["sector"],
                                    cycle=event["cycle"],
                                    **dict(zip(NAMES, a)),
                                    difference=a[0] - a[1],
                                    reference_se=err,
                                )
                            )
                estimates.append(
                    dict(kind=kind, weights=NAMES[ref], box_h=box, **combine(rows))
                )
    with (WORK / "signal/signals.csv").open() as f:
        check = [
            x
            for x in csv.DictReader(f)
            if x["extraction"] == "pipeline"
            and x["native"] == "False"
            and x["OU"] == "True"
            and x["degree"] == "2"
            and float(x["width"]) == 0.55
            and float(x["shift"]) == 0
            and float(x["box_hours"]) == 0
        ]
    assert len(check) == 2
    for x in check:
        row = next(
            a
            for a in estimates
            if a["kind"] == x["kind"] and a["weights"] == "pipeline" and not a["box_h"]
        )
        np.testing.assert_allclose(
            [row["pipeline"], row["reference_se"]],
            [float(x["amp"]), float(x["se"])],
            atol=1.0e-7,
        )
    # Pair across the same sectors at each shift. Normalize by the common
    # reference error to account for incomplete windows at shifted phases.
    shifted = []
    for shift in np.r_[
        -np.arange(0.85, 4.251, 0.05)[::-1], np.arange(0.85, 4.251, 0.05)
    ]:
        rows = []
        for event in meta:
            if event["kind"] != "primary":
                continue
            selected = block(groups[event["sector"]], event["center"] + shift)
            if selected is not None:
                rows.append(projection(q, selected[0], False, shift=shift))
        if len(rows) >= 5:
            shifted.append(dict(days=shift, **combine(rows)))
    target = estimates[0]
    events = [row for row in individual if row["kind"] == "primary"]
    sectors = np.array([row["sector"] for row in events])
    diff = np.array([row["difference"] for row in events])
    wt = np.array([row["reference_se"] for row in events]) ** -2
    np.testing.assert_allclose(np.average(diff, weights=wt), target["difference"])
    leave = [np.average(diff[sectors != s], weights=wt[sectors != s]) for s in SECTORS]
    values = {
        k: np.array([r[k] / r["reference_se"] for r in shifted])
        * target["reference_se"]
        for k in (*NAMES, "difference")
    }
    summary = dict(
        count=len(shifted),
        all_eight=sum(x["n"] == 8 for x in shifted),
        windows={str(n): sum(v["n"] == n for v in shifted) for n in range(5, 9)},
        difference_by_omitted_sector=dict(zip(map(str, SECTORS), leave)),
        difference_jackknife_se=np.std(leave) * np.sqrt(len(leave) - 1),
        scaling="Off-phase amplitudes divided by their pipeline errors and multiplied by the on-phase pipeline error. The shifts overlap.",
        prf_pipeline_r=np.corrcoef(values["prf"], values["pipeline"])[0, 1],
        rms_scatter={k: v.std(ddof=1) for k, v in values.items()},
        signed_median={k: np.median(v) for k, v in values.items()},
        n_ge_abs_difference=np.sum(
            abs(values["difference"]) >= abs(target["difference"])
        ),
        observed=target,
    )
    return estimates, individual, shifted, summary


def panel(out, curves, stats, shifts):
    import matplotlib.pyplot as plt

    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"wspace": 0.32})
    norm = stats["observed"]["reference_se"]
    x = [row["days"] for row in shifts]
    y = [row["difference"] * norm / row["reference_se"] for row in shifts]
    a.axhline(0, c=GREY, ls=":", lw=0.9)
    a.scatter(x, y, color=GREY, s=13, alpha=0.7, label="Shifted controls")
    target = stats["observed"]["difference"]
    a.scatter(0, target, c=ORANGE, s=53, marker="D", label="Predicted clock")
    a.annotate(
        f"{target:+.0f} ppm",
        (0, target),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        color=ORANGE,
        fontweight="bold",
    )
    a.set(
        xlabel="Shift from foreground passage  [days]",
        ylabel="Scaled PRF − pipeline amplitude  [ppm]",
        xlim=(-4.6, 4.6),
    )
    a.set_title("a    Same frames and GLS weights", loc="left")
    a.set_ylim(np.min(y) - 90, max(max(y), target) + 330)
    a.legend(
        loc="upper left", ncol=2, fontsize=8.3, handletextpad=0.4, columnspacing=0.7
    )
    radius = np.linspace(0.05, 1.65, 450)
    b.axhline(0.95, color=GREY, ls=":", lw=0.9)
    for name, key, label, c, ls in [
        ("geometry", "original", "PRF, all", TEAL, "--"),
        ("geometry", "matched", "PRF, shared", BLUE, "-"),
        ("pipeline", "matched", "Pipeline, shared", ORANGE, "-"),
    ]:
        r, w = curves[name][key]
        ix = np.argsort(r)
        prob = np.interp(radius, r[ix], np.cumsum(w[ix]))
        p95 = wquant(r, w)[-1]
        b.plot(radius, prob, c=c, ls=ls, label=label + f"   {p95:.3f}")
        b.scatter(p95, 0.95, ec=c, fc="white", s=34, zorder=4)
    b.set(
        xlim=(0, 1.65),
        ylim=(0, 1.05),
        xlabel=r"Opaque radius  [$R_\oplus$]",
        ylabel="Cumulative probability",
    )
    b.set_title("b    One-sided limits at 95%", loc="left")
    b.legend(loc="lower right", fontsize=9)
    writefig(fig, out, "paired")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "paired")
    parser.add_argument("--thin", type=int, default=1)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    groups = aligned()
    before, common, meta, blocks, audit, missing = windows(groups)
    estimates, individual, shifted, stats = tests(groups, meta, blocks)
    table(out / "matched_windows.csv", audit)
    table(out / "estimates.csv", estimates)
    table(out / "individual.csv", individual)
    table(out / "controls.csv", shifted)
    print(stats, flush=True)
    rows = []
    curves = {}
    for key in ("geometry", "pipeline", "common", "common_pipeline"):
        values, curves[key] = compare(key, before, common, args.thin)
        print(key, values[-1], flush=True)
        rows.extend(values)
    table(out / "sensitivity.csv", rows)
    covered = sum(row["native"] for row in audit)
    old_n = sum(row["prf_native"] for row in audit) + missing["native"]
    assert covered == 5107 and old_n == 5596 and len(common[0]) == 2760
    if args.thin == 1:
        assert max(x["pareto_k"] for x in rows) < 0.7
        assert min(x["weight_ess"] for x in rows) > 1000
    summary = dict(
        original_frames=old_n,
        common_frames=covered,
        bin_count=len(common[0]),
        unmatched_foreground=sum(
            x["prf_native"] - x["native"] for x in audit if x["kind"] == "primary"
        ),
        omitted_window=missing,
        max_offset_s=max(x["clock_max_s"] for x in audit),
        reductions="All native pipeline samples within the 18 windows matched to PRF before binning. Pipeline timestamps used for both.",
        amplitudes="Same projection across each row, with test in ppm. Only the reference column has the stated standard error.",
        radius="Same physical priors and original noise calibration. Exact photometric log likelihood ratio on the chosen samples, then self-normalized importance sampling. Monte Carlo errors are chain jackknife estimates.",
        controls=stats,
    )
    save(out / "checks.json", summary)
    panel(out, curves, stats, shifted)


if __name__ == "__main__":
    main()

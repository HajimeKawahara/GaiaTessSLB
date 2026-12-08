"""Reproducible targeted secondary check for SLC6 / TIC 382044802.

Uses cached native light curves, not harmonic-filtered search series. Positive
depth means dimming. The phase/duration search and empirical noise diagnostics
do not constitute a calibrated detection significance or physical binary fit.
Run: OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/slc6-mpl .venv-nuts/bin/python
     inspect_secondary_tic382044802.py
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.common.archive import ROOT
from scripts.followup.inspect_secondary import box, fit
from scripts.common.pulse_search import prepare_spoc, robust_sigma, write_csv
from scripts.search.rank_candidates import ORDERS

SID = "4763604543604790272"
BASE = ROOT / "results/compact_pilot_20261207"
DEST = BASE / "tic382044802/secondary"
BIN = 1 / 144
SEED = 382044802
GROUPS = [("S1-13", 1, 13), ("S27-39", 27, 39),
          ("S61-69", 61, 69), ("S87-96", 87, 96)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def conjunction_phase(e, omega_deg, inclination_deg=90.0):
    """Primary spectroscopic omega: primary far at u=pi/2 (lens in front)."""
    e, omega_deg, inclination_deg = np.broadcast_arrays(e, omega_deg, inclination_deg)
    w = np.deg2rad(omega_deg)
    si2 = np.sin(np.deg2rad(inclination_deg)) ** 2
    means = []
    for u0 in [np.pi / 2, 3 * np.pi / 2]:
        initial = u0 - w
        nu = initial.copy()

        def derivative(v):
            u = v + w
            return (e * np.sin(v) / (1 + e * np.cos(v)) *
                    (1 - si2 * np.sin(u) ** 2) - si2 * np.sin(u) * np.cos(u))

        for _ in range(8):
            deriv = (derivative(nu + 1e-5) - derivative(nu - 1e-5)) / 2e-5
            step = derivative(nu) / deriv
            nu = initial + np.clip(nu - initial - np.clip(step, -.1, .1), -.3, .3)
        E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2),
                          np.sqrt(1 + e) * np.cos(nu / 2))
        means.append(E - e * np.sin(E))
    return (means[1] - means[0]) % (2 * np.pi) / (2 * np.pi)


def gaia_prediction(period):
    row = next(r for r in csv.DictReader((BASE / "gaia_parameters.csv").open())
               if r["source_id"] == SID)
    keys = ["eccentricity", "arg_periastron", "inclination"]
    mean = np.array([float(row[k]) for k in keys])
    error = np.array([float(row[k + "_error"]) for k in keys])
    order = ORDERS[row["solution_type"]]
    corr = np.eye(len(order))
    values = np.fromstring(row["correlations"].strip("()"), sep=",")
    assert len(values) == len(order) * (len(order) - 1) // 2
    k = 0
    for j in range(1, len(order)):
        for i in range(j):
            corr[i, j] = corr[j, i] = values[k]
            k += 1
    ids = [order.index(k) for k in keys]
    covariance = corr[np.ix_(ids, ids)] * np.outer(error, error)
    draws = np.random.default_rng(SEED).multivariate_normal(mean, covariance, 100000)
    valid = (draws[:, 0] >= 0) & (draws[:, 0] < 1) & (draws[:, 2] > 0) & (draws[:, 2] < 180)
    q = conjunction_phase(*draws[valid].T)
    nominal = float(conjunction_phase(*mean))
    quantiles = [.0015, .025, .16, .5, .84, .975, .9985]
    result = {
        "solution_type": row["solution_type"],
        "eccentricity": mean[0], "eccentricity_error": error[0],
        "primary_omega_deg": mean[1], "primary_omega_error_deg": error[1],
        "inclination_deg": mean[2], "inclination_error_deg": error[2],
        "nominal_secondary_phase": nominal,
        "nominal_offset_from_half_period_days": (nominal - .5) * period,
        "approximate_phase_quantiles": {str(p): float(np.quantile(q, p)) for p in quantiles},
        "approximate_offset_quantiles_days": {str(p): float(np.quantile((q - .5) * period, p)) for p in quantiles},
        "gaussian_draws": len(draws), "physical_draws": int(valid.sum()),
        "marginal_covariance_order": keys, "marginal_covariance": covariance.tolist(),
        "limitations": "Truncated catalogue Gaussian draws in e, omega, i are only a phase guide, especially at low eccentricity. No transit-geometry conditioning or joint fit; primary photometric ephemeris fixed. No independent likelihood multiplication of catalogue and epoch data.",
    }
    return result


def load():
    summary_path = BASE / "tic382044802/candidate_summary.json"
    summary = json.loads(summary_path.read_text())
    data, manifest = [], []
    for path in sorted((BASE / "sectors").glob(SID + "_*.json")):
        item = json.loads(path.read_text())
        if not item.get("complete"):
            continue
        row = item["sector"]
        raw = ROOT / row["path"]
        checksum = digest(raw)
        assert checksum == row["sha256"], raw
        d, meta = prepare_spoc(row, bin_days=BIN)
        data.append(dict(sector=int(row["sector"]), provenance=row["provenance"],
                         data=d, exposure=max(BIN, float(meta["cadence_days"]))))
        manifest.append(dict(path=row["path"], sha256=checksum, sector=row["sector"],
                             provenance=row["provenance"], points=len(d["time"]),
                             native_exposure_days=meta["cadence_days"],
                             analysis_bin_days=BIN, flux_column=meta["flux_column"],
                             crowdsap=meta.get("crowdsap")))
    return summary, data, manifest


def evaluate(data, period, epoch, offset, duration, column="flux", window=1.5,
             order=2, provenance=None, profiles=False):
    rows, points = [], []
    for r in data:
        if provenance is None and r["provenance"] not in ["SPOC", "TESS-SPOC"]:
            continue
        if provenance is not None and r["provenance"] != provenance:
            continue
        t = r["data"]["time"]
        y = r["data"].get(column)
        if y is None:
            continue
        base = epoch + .5 * period + offset
        low = int(np.ceil((t.min() - base) / period))
        high = int(np.floor((t.max() - base) / period))
        for cycle in range(low, high + 1):
            center = base + cycle * period
            f = fit(t, y, center, duration, r["exposure"], window=window, order=order)
            if f is None:
                continue
            row = dict(sector=r["sector"], provenance=r["provenance"], cycle=cycle,
                       center_btjd=center, duration_days=duration, column=column,
                       depth_ppm=f["depth_ppm"], error_ppm=f["error_ppm"],
                       noise_ppm=f["noise_ppm"], inside_bins=f["inside_bins"])
            rows.append(row)
            if profiles:
                points.extend(dict(sector=r["sector"], cycle=cycle,
                                   offset_days=float(dt), residual_ppm=float(flux),
                                   noise_ppm=f["noise_ppm"], column=column)
                              for dt, flux in zip(f["time"] - center, f["residual_ppm"]))
    return (rows, points) if profiles else rows


def combine(rows, bootstrap=False):
    if not rows:
        return dict(epochs=0)
    depths = np.array([r["depth_ppm"] for r in rows])
    weights = np.array([1 / r["error_ppm"] ** 2 for r in rows])
    mean = np.average(depths, weights=weights)
    error = 1 / np.sqrt(weights.sum())
    sectors = np.array([r["sector"] for r in rows])
    result = dict(depth_ppm=float(mean), formal_error_ppm=float(error),
                  formal_snr=float(mean / error), epochs=len(rows),
                  unique_cycles=len({r["cycle"] for r in rows}),
                  sectors=len(np.unique(sectors)), positive_depths=int((depths > 0).sum()),
                  reduced_chi2=float(np.sum(weights * (depths - mean) ** 2) / (len(rows) - 1)) if len(rows) > 1 else None,
                  max_epoch_weight_fraction=float(weights.max() / weights.sum()))
    if bootstrap:
        # Resample sectors, keeping multiple conjunctions in each sector together.
        groups = np.unique(sectors)
        numer = np.array([np.sum((weights * depths)[sectors == s]) for s in groups])
        denom = np.array([np.sum(weights[sectors == s]) for s in groups])
        ix = np.random.default_rng(SEED).integers(0, len(groups), (10000, len(groups)))
        samples = numer[ix].sum(axis=1) / denom[ix].sum(axis=1)
        jackknife = (numer.sum() - numer) / (denom.sum() - denom)
        result.update(sector_bootstrap_std_ppm=float(samples.std(ddof=1)),
                      sector_bootstrap_p16_p50_p84_ppm=np.quantile(samples, [.16, .5, .84]).tolist(),
                      leave_one_sector_out_depth_range_ppm=[float(jackknife.min()), float(jackknife.max())])
    return result


def bin_profiles(points, step=1 / 48):
    output = []
    for lo in np.arange(-.65, .65 - step / 2, step):
        selected = [r for r in points if lo <= r["offset_days"] < lo + step]
        if not selected:
            continue
        # Uncertainty from the dispersion of sector contributions within a bin.
        groups = sorted({r["sector"] for r in selected})
        numer, denom = [], []
        for group in groups:
            a = [r for r in selected if r["sector"] == group]
            w = np.array([1 / r["noise_ppm"] ** 2 for r in a])
            y = np.array([r["residual_ppm"] for r in a])
            numer.append(float(w @ y)); denom.append(float(w.sum()))
        numer, denom = np.array(numer), np.array(denom)
        mean = numer.sum() / denom.sum()
        robust_se = (np.sqrt(len(groups) / (len(groups) - 1) * np.sum((numer - mean * denom) ** 2)) /
                     denom.sum()) if len(groups) > 1 else np.nan
        output.append(dict(offset_days=lo + step / 2, mean_ppm=mean,
                           sector_scatter_sem_ppm=robust_se, sectors=len(groups), points=len(selected)))
    return output


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    s, data, manifest = load()
    period, epoch = s["period_days_search_grid"], s["center_btjd"]
    duration = s["duration_days_search_template"]
    prior = gaia_prediction(period)
    nominal_offset = prior["nominal_offset_from_half_period_days"]
    print("Loaded", len(data), "sectors; nominal offset", nominal_offset, flush=True)
    durations = [.12, duration, .30]
    scan = []
    for width in durations:
        for offset in np.linspace(-.6, .6, 121):
            for col in ["flux", "sap"]:
                rows = evaluate(data, period, epoch, float(offset), width, col)
                scan.append(dict(column=col, offset_days=float(offset), duration_days=width,
                                 phase=.5 + float(offset) / period, **combine(rows)))
        print("Scanned duration", width, flush=True)
    write_csv(DEST / "secondary_scan.csv", scan)
    fixed = [r for r in scan if r["column"] == "flux" and r["duration_days"] == duration and r["epochs"] >= 25]
    best = max(fixed, key=lambda r: r["formal_snr"])
    best_offset = best["offset_days"]
    print("Best fixed-duration scan", best, flush=True)
    evaluations, epoch_rows, profile_rows = [], [], []
    for label, offset in [("half_period", 0.), ("gaia_nominal", nominal_offset), ("photometric_scan", best_offset)]:
        for col in ["flux", "sap"]:
            rows, points = evaluate(data, period, epoch, offset, duration, col, profiles=True)
            evaluations.append(dict(label=label, column=col, offset_days=offset,
                                    phase=.5 + offset / period, **combine(rows, bootstrap=True)))
            epoch_rows.extend(dict(label=label, **r) for r in rows)
            if label == "photometric_scan":
                profile_rows.extend(points)
    write_csv(DEST / "secondary_epoch_fits.csv", epoch_rows)
    write_csv(DEST / "secondary_profiles.csv", profile_rows)
    controls = []
    # Avoid primary and secondary windows, with independent local baseline refits.
    for offset in np.r_[np.arange(-8., -1.99, .2), np.arange(2., 8.01, .2)]:
        for col in ["flux", "sap"]:
            controls.append(dict(column=col, offset_days=float(offset),
                                 **combine(evaluate(data, period, epoch, float(offset), duration, col))))
    write_csv(DEST / "secondary_offphase_controls.csv", controls)
    calibration = {}
    for col in ["flux", "sap"]:
        chosen = [r for r in controls if r["column"] == col and r["epochs"] >= 25]
        snr = np.array([r["formal_snr"] for r in chosen])
        depth = np.array([r["depth_ppm"] for r in chosen])
        calibration[col] = dict(control_phases=len(chosen), median_depth_ppm=float(np.median(depth)),
                                depth_robust_scatter_ppm=robust_sigma(depth),
                                formal_snr_robust_scatter=robust_sigma(snr),
                                snr_min_max=[float(snr.min()), float(snr.max())],
                                note="Neighboring controls are correlated; these are empirical noise scales, not independent trials or a global false-alarm probability.")
    checks, subsets = [], []
    for label, offset in [("half_period", 0.), ("photometric_scan", best_offset)]:
        for col in ["flux", "sap"]:
            for window in [1., 1.5, 2.5]:
                for order in [1, 2, 3]:
                    rows = evaluate(data, period, epoch, offset, duration, col, window, order)
                    checks.append(dict(label=label, column=col, window_days=window, baseline_order=order,
                                       **combine(rows, bootstrap=True)))
            rows = evaluate(data, period, epoch, offset, duration, col)
            for group, lower, upper in GROUPS:
                subsets.append(dict(label=label, column=col, subset=group,
                                    **combine([r for r in rows if lower <= r["sector"] <= upper], bootstrap=True)))
    write_csv(DEST / "secondary_baseline_checks.csv", checks)
    write_csv(DEST / "secondary_time_subsets.csv", subsets)
    qlp = {col: combine(evaluate(data, period, epoch, best_offset, duration, col, provenance="QLP"))
           for col in ["flux", "sap"]}
    best_widths = [max([r for r in scan if r["column"] == col and r["duration_days"] == width and r["epochs"] >= 25],
                       key=lambda r: r["formal_snr"]) for col in ["flux", "sap"] for width in durations]
    # Check whether a missing late secondary could be a common ephemeris drift.
    timing, group_folds = [], []
    for group, lower, upper in GROUPS:
        selected_data = [r for r in data if lower <= r["sector"] <= upper]
        for label, base_offset in [("primary", -.5 * period), ("secondary", best_offset)]:
            rows, points = evaluate(selected_data, period, epoch, base_offset, duration, profiles=True)
            fixed_result = combine(rows, bootstrap=True)
            local_scan = []
            for delta in np.linspace(-.15, .15, 31):
                trial = combine(evaluate(selected_data, period, epoch, base_offset + delta, duration))
                if trial["epochs"] >= 4:
                    local_scan.append(dict(offset_from_fixed_center_days=float(delta), **trial))
            optimum = (min if label == "primary" else max)(local_scan, key=lambda r: r["formal_snr"])
            timing.append(dict(subset=group, event=label, fixed=fixed_result, scan_optimum=optimum,
                               note="Primary is positive flux (negative depth). Subset scan is exploratory and does not update the ephemeris."))
            group_folds.extend(dict(subset=group, event=label, **r) for r in bin_profiles(points))
    write_csv(DEST / "primary_secondary_season_folds.csv", group_folds)
    early_rows = [r for r in epoch_rows if r["label"] == "photometric_scan" and
                  r["column"] == "flux" and r["sector"] <= 69]
    late_rows = [r for r in epoch_rows if r["label"] == "photometric_scan" and
                 r["column"] == "flux" and r["sector"] >= 87]
    early, late = combine(early_rows, bootstrap=True), combine(late_rows, bootstrap=True)
    early_late = dict(through_S69=early, S87_to_S96=late,
                     depth_difference_ppm=early["depth_ppm"] - late["depth_ppm"],
                     difference_error_with_formal_floor_ppm=float(np.hypot(
                         max(early["formal_error_ppm"], early["sector_bootstrap_std_ppm"]),
                         max(late["formal_error_ppm"], late["sector_bootstrap_std_ppm"]))),
                     note="Split inspected after viewing epoch depths; exploratory temporal consistency diagnostic, not a calibrated variability test.")
    result = dict(target="SLC6 / TIC 382044802", source_id=SID,
                  period_days=period, primary_epoch_btjd=epoch, duration_days=duration,
                  photometric_ephemeris="Fixed saved primary search ephemeris; no use of secondary to tune period.",
                  gaia_relative_phase=prior, best_fixed_duration_scan=best,
                  best_by_duration_and_product=best_widths, evaluations=evaluations,
                  offphase_calibration=calibration, baseline_checks=checks, time_subsets=subsets,
                  primary_secondary_timing_checks=timing, early_late_comparison=early_late,
                  assessment="A roughly 100-ppm dip is present in the combined photometry near phase 0.5, within the approximate Gaia phase guide. It survives baseline and product checks, but is absent in the five covered S87-96 conjunctions while the primary remains visible. Treat as a secondary-eclipse candidate with unresolved temporal consistency and source localization, not a confirmed WD occultation.",
                  qlp_separate_check=qlp, inputs=manifest,
                  code_sha256={p: digest(ROOT / p) for p in ["scripts/followup/inspect_secondary_tic382044802.py", "scripts/followup/inspect_secondary.py", "scripts/common/pulse_search.py"]},
                  limitations=["Exploratory phase/duration search; formal S/N is not a calibrated detection significance.",
                               "Sector bootstrap does not model systematics shared across sectors.",
                               "SAP and PDCSAP are reductions of the same exposures, not independent detections.",
                               "Native QUALITY=0 photometry binned to 10 minutes; per-event additive polynomial baseline and empirical white-noise errors.",
                               "All in-event samples retained; rejection beyond 5 times the robust sigma (1.4826 times MAD) applied only outside the template.",
                               "No secondary difference-image localization or blend rejection; no physical WD joint fit.",
                               "Small binary light-travel corrections and primary ephemeris uncertainty not propagated.",
                               "Two QLP sectors are a separate diagnostic and excluded from PDCSAP/SAP combined measurements."])
    (DEST / "secondary_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for col, color, title in [("flux", "C0", "PDCSAP"), ("sap", "C1", "SAP")]:
        points = [r for r in profile_rows if r["column"] == col]
        bins = bin_profiles(points)
        write_csv(DEST / (col + "_secondary_fold.csv"), bins)
        ax = axs[0, 0] if col == "flux" else axs[0, 1]
        ax.scatter([r["offset_days"] for r in points], [r["residual_ppm"] for r in points], s=1, alpha=.05, color=".4", rasterized=True)
        ax.errorbar([r["offset_days"] for r in bins], [r["mean_ppm"] for r in bins],
                    yerr=[r["sector_scatter_sem_ppm"] for r in bins], fmt="o", ms=3, color=color)
        ev = next(r for r in evaluations if r["label"] == "photometric_scan" and r["column"] == col)
        xx = np.linspace(-.65, .65, 700)
        ax.plot(xx, -ev["depth_ppm"] * box(xx, 0., duration, BIN), color="C3", lw=1.5)
        ax.axvline(-best_offset, color=".5", ls=":", label="Phase 0.5")
        ax.axvline(nominal_offset - best_offset, color="C2", ls="--", label="Gaia nominal")
        ax.axhline(0, color=".5", lw=.6)
        ax.set(xlim=(-.65, .65), ylim=(-260, 200), xlabel="Time from selected dip center (days)",
               ylabel="Relative flux (ppm)", title=f"{title}: {ev['depth_ppm']:.0f} ppm, {ev['epochs']} covered events")
        ax.legend(fontsize=8)
        selected = [r for r in scan if r["column"] == col and r["duration_days"] == duration and r["epochs"] >= 25]
        axs[1, 0].plot([r["offset_days"] for r in selected], [r["depth_ppm"] for r in selected], color=color, label=title)
        selected = [r for r in epoch_rows if r["label"] == "photometric_scan" and r["column"] == col]
        axs[1, 1].errorbar([r["center_btjd"] for r in selected], [r["depth_ppm"] for r in selected],
                         yerr=[r["error_ppm"] for r in selected], fmt="o", ms=3, color=color, alpha=.65, label=title)
    ax = axs[1, 0]
    band = prior["approximate_offset_quantiles_days"]
    ax.axvspan(band["0.025"], band["0.975"], color="C2", alpha=.10, label="Approx. Gaia 95% guide")
    ax.axvline(nominal_offset, color="C2", ls="--")
    ax.axvline(0, color=".5", ls=":")
    ax.axhline(0, color=".5", lw=.6)
    ax.set(xlabel="Offset from half period (days)", ylabel="Positive dimming depth (ppm)", title="Fixed 5.03-hour template scan")
    ax.legend(fontsize=8)
    axs[1, 1].axhline(0, color=".5", lw=.7)
    axs[1, 1].set(xlabel="BTJD (TDB)", ylabel="Positive dimming depth (ppm)", title="All events selected by coverage")
    axs[1, 1].legend(fontsize=8)
    fig.suptitle(f"SLC6 / TIC 382044802: secondary check, P = {period:.8f} d\n"
                 "Local polynomial baselines; formal errors and phase search are exploratory", fontsize=12)
    fig.savefig(DEST / "secondary_diagnostics.png", dpi=180)
    fig.savefig(DEST / "secondary_diagnostics.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(4, 2, figsize=(11, 11), layout="constrained")
    for i, (group, _, _) in enumerate(GROUPS):
        for j, label in enumerate(["primary", "secondary"]):
            ax = axes[i, j]
            rows = [r for r in group_folds if r["subset"] == group and r["event"] == label]
            measurement = next(r["fixed"] for r in timing if r["subset"] == group and r["event"] == label)
            ax.errorbar([r["offset_days"] for r in rows], [r["mean_ppm"] for r in rows],
                        yerr=[r["sector_scatter_sem_ppm"] for r in rows], fmt="o", ms=3,
                        color="C0" if j == 0 else "C3")
            ax.axhline(0, color=".6", lw=.7)
            ax.axvspan(-duration / 2, duration / 2, color=".5", alpha=.08)
            error = max(measurement["formal_error_ppm"], measurement["sector_bootstrap_std_ppm"])
            amplitude = (-1 if j == 0 else 1) * measurement["depth_ppm"]
            ax.set(xlim=(-.4, .4), ylim=(-250, 550) if j == 0 else (-300, 250),
                   xlabel="Time from fixed event center (days)", ylabel="PDCSAP (ppm)",
                   title=f"{group}: {label}, {amplitude:.0f} +/- {error:.0f} ppm ({measurement['epochs']} events)")
    fig.suptitle("SLC6: primary and secondary in four observing groups\n"
                 "The late primary persists; the late secondary is not recovered. Depth errors use a formal-error floor.", fontsize=12)
    fig.savefig(DEST / "primary_secondary_seasons.png", dpi=160)
    fig.savefig(DEST / "primary_secondary_seasons.pdf")
    plt.close(fig)
    report = ["SLC6 / TIC 382044802: targeted secondary check", "", result["assessment"], "",
              f"Fixed primary search period = {period:.9f} d; epoch = {epoch:.8f} BTJD(TDB).",
              f"Nominal Gaia secondary phase = {prior['nominal_secondary_phase']:.7f}.",
              f"Selected 5.03-hour template center: phase {best['phase']:.7f}; +{best_offset:.3f} d from half-period.",
              "The template width is assumed, not a physical duration measurement.", ""]
    for ev in evaluations:
        report.append(f"{ev['label']} / {ev['column']}: depth {ev['depth_ppm']:.1f} ppm; formal error {ev['formal_error_ppm']:.1f} ppm; sector-bootstrap error {ev['sector_bootstrap_std_ppm']:.1f} ppm; {ev['epochs']} events.")
    report.extend(["", f"Through S69: {early['depth_ppm']:.1f} ppm; S87-96: {late['depth_ppm']:.1f} +/- {late['formal_error_ppm']:.1f} ppm (formal error, {late['epochs']} events).",
                   "Primary remains detectable in S87-96; a +/-0.15 d local secondary scan does not recover it.", "",
                   "Limitations:", *result["limitations"], "",
                   "Reproduce: OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/slc6-mpl .venv-nuts/bin/python inspect_secondary_tic382044802.py"])
    (DEST / "secondary_assessment.txt").write_text("\n".join(report) + "\n")
    print(json.dumps(dict(gaia_relative_phase=prior, evaluations=evaluations,
                          offphase_calibration=calibration, time_subsets=subsets), indent=2), flush=True)


if __name__ == "__main__":
    main()

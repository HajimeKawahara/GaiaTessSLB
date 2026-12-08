"""Compare fixed fiducial predictions with held-out SAP orbital phases."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .inputs import ROOT, InputBundle
from .core import (Prediction, Projection, combine_statistics, load_blocks, rv_shape)

HERE = Path(__file__).resolve().parent

CONFIGS = {
    "sap_constant": ("sap", 0, False),
    "sap_linear": ("sap", 1, False),
    "sap_quadratic": ("sap", 2, False),
    "sap_linear_auxiliary": ("sap", 1, True),
    "sap_quadratic_auxiliary": ("sap", 2, True),
    "pdc_linear": ("pdc", 1, False),
}
SEASONS = [(1, 13), (27, 39), (61, 69), (87, 96)]
PHASE_EDGES = np.linspace(0, 1, 41)


def phase_bin(block, value, error, prediction):
    phase = ((block["time"]-prediction.t0)/prediction.period) % 1
    index = np.digitize(phase, PHASE_EDGES)-1
    if np.asarray(value).ndim == 1:
        value = value[:, None]
    output = np.full((40, value.shape[1]), np.nan)
    for k in range(40):
        use = index == k
        if np.any(use):
            output[k] = np.average(value[use], weights=1/error[use]**2, axis=0)
    return output


def fold_records(records):
    def finite_mean(x, axis=0):
        x = np.asarray(x)
        count = np.sum(np.isfinite(x), axis=axis)
        return np.divide(np.nansum(x, axis=axis), count,
                         out=np.full(np.shape(count), np.nan, dtype=float), where=count > 0)
    y = np.array([r["fold_data"] for r in records])
    predicted = np.array([r["fold_prediction"] for r in records])
    data = finite_mean(y)
    ensemble = finite_mean(predicted)
    residual_by_sector = y-finite_mean(predicted, axis=2)
    n = np.sum(np.isfinite(y), axis=0)
    ss = np.nansum((residual_by_sector-finite_mean(residual_by_sector))**2, axis=0)
    error = np.sqrt(np.divide(ss, n*(n-1), out=np.full(40, np.nan), where=n > 1))
    return dict(phase=(PHASE_EDGES[:-1]+PHASE_EDGES[1:])/2, data=data,
                error=error, sectors=n, prediction=np.mean(ensemble, axis=1),
                lower=np.quantile(ensemble, .16, axis=1), upper=np.quantile(ensemble, .84, axis=1),
                blackbody=finite_mean([r["fold_blackbody"] for r in records]),
                alpha_low=finite_mean([r["fold_alpha_low"] for r in records]),
                alpha_high=finite_mean([r["fold_alpha_high"] for r in records]),
                residual_dilution=finite_mean([r["fold_residual_dilution"] for r in records]))


def save_fold(path, fold):
    keys = list(fold)
    with path.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        writer.writerows(zip(*(fold[k] for k in keys)))


def draw_overlay(ax, fold, label):
    ax.errorbar(fold["phase"], fold["data"], fold["error"], fmt="o", ms=3,
                color="black", lw=.8, label="Held-out data; sector residual SEM")
    ax.fill_between(fold["phase"], fold["lower"], fold["upper"], color="C1", alpha=.25,
                    label="Conditional posterior 16--84%")
    ax.plot(fold["phase"], fold["prediction"], color="C1", label="Fixed beaming + ellipsoidal prediction")
    ax.axhline(0, color=".7", lw=.5)
    ax.set(xlim=(0, 1), ylabel="Projected flux [ppm]", title=label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/compact_pilot_20261207/tic382044802/phasecheck_20261208")
    parser.add_argument("--snapshot", type=Path, help="Optional physical snapshot inputs directory; defaults to pinned repository files.")
    parser.add_argument("--input-manifest", type=Path, help="Alternative pinned repository inputs, including a completed secondary fit.")
    args = parser.parse_args()
    out = args.outdir.resolve()
    inputs = InputBundle(args.snapshot, args.input_manifest)
    manifest = inputs.verify()
    out.mkdir(parents=True, exist_ok=False)
    prediction = Prediction(args.draws, inputs=inputs)
    blocks, audit = load_blocks(manifest, prediction)
    ab, ae = prediction.reference_amplitudes
    records = {name: [] for name in CONFIGS}
    amplitudes = dict(beam_ppm=float(ab), ellip_ppm=float(ae))
    for j, block in enumerate(blocks):
        time = block["time"]
        curves = prediction.curves(time, block["exposure"])
        beam, ellip = curves["beam"], curves["ellip"]
        meanbeam, meanellip = beam.mean(axis=1), ellip.mean(axis=1)
        phi = 2*np.pi*(time-prediction.t0)/prediction.period
        for name, (column, order, auxiliary) in CONFIGS.items():
            dilution = block["crowdsap"] if column == "sap" else 1.
            projector = Projection(block, column, order, auxiliary)
            y = projector.whiten(block["values"][column])
            projected = projector.whiten((beam+ellip)*dilution)
            model = projected.mean(axis=1)
            design = dilution*np.column_stack([meanbeam/ab, meanellip/ae, np.cos(phi), np.sin(2*phi)])
            X = projector.whiten(design)
            normal, rhs = X.T@X, X.T@y
            normal_raw = (design/projector.error[:, None]).T@(design/projector.error[:, None])
            # This transfer matrix quantifies fitting an unprojected template to detrended data.
            naive_transfer = np.linalg.solve(normal_raw, (design/projector.error[:, None]).T@X)
            rec = dict(sector=block["sector"], normal=normal, rhs=rhs,
                       null_white_chi2=float(y@y), fixed_white_chi2=float((y-model)@(y-model)),
                       delta_white_chi2=float(2*y@model-model@model),
                       naive_transfer=naive_transfer,
                       fold_data=phase_bin(block, y*projector.error, projector.error, prediction)[:, 0],
                       fold_prediction=phase_bin(block, projected*projector.error[:, None], projector.error, prediction))
            for key in ["blackbody", "residual_dilution"]:
                value = projector.flux(curves[key].mean(axis=1)*dilution)
                rec["fold_"+key] = phase_bin(block, value, projector.error, prediction)[:, 0]
            for key, alpha in [("alpha_low", 1.2), ("alpha_high", 1.6)]:
                value = projector.flux((meanbeam+meanellip*alpha/1.3)*dilution)
                rec["fold_"+key] = phase_bin(block, value, projector.error, prediction)[:, 0]
            if name == "sap_linear":
                # Cached only for count-level injection diagnostics; no free amplitude enters the overlay.
                rec.update(projector=projector, X=X)
            records[name].append(rec)
        if (j+1) % 5 == 0:
            print(f"Predicted and projected {j+1}/{len(blocks)} sectors", flush=True)

    analyses = {}
    for name, rows in records.items():
        analysis = combine_statistics(rows)
        analysis.update(fixed_reference_amplitudes_ppm=[float(ab), float(ae)],
                        delta_white_chi2=sum(r["delta_white_chi2"] for r in rows),
                        sectors_with_smaller_fixed_residual=sum(r["delta_white_chi2"] > 0 for r in rows),
                        naive_transfer_median=np.median([r["naive_transfer"] for r in rows], axis=0).tolist(),
                        metric_scope="White chi-square improvement is descriptive only; not a calibrated likelihood-ratio significance.")
        analysis["seasons"] = {}
        analysis["leave_one_season_out"] = {}
        for low, high in SEASONS:
            key = f"S{low}-{high}"
            analysis["seasons"][key] = combine_statistics([r for r in rows if low <= r["sector"] <= high])
            analysis["leave_one_season_out"][key] = combine_statistics([r for r in rows if not low <= r["sector"] <= high])
        analyses[name] = analysis
        save_fold(out / f"{name}_fold.csv", fold_records(rows))

    injection_checks = []
    for db, de in [(420., 0.), (0., 50.), (420., 50.), (-420., 50.)]:
        def inject(t, crowd):
            shape_b = -rv_shape(t, prediction.full_median, prediction.tref)
            shape_e = -np.cos(4*np.pi*(t-prediction.t0)/prediction.period)
            return crowd*(db*shape_b+de*shape_e)
        injected, _ = load_blocks(manifest, prediction, inject=inject)
        deltas = []
        for original, new, record in zip(blocks, injected, records["sap_linear"]):
            np.testing.assert_array_equal(new["time"], original["time"])
            np.testing.assert_array_equal(new["native_count"], original["native_count"])
            dy = record["projector"].whiten(new["values"]["sap"]-original["values"]["sap"])
            deltas.append(dict(normal=record["normal"], rhs=record["X"].T@dy))
        recovered = combine_statistics(deltas, bootstrap=0)["coefficients_ppm"]
        injection_checks.append(dict(injected_beam_ppm=db, injected_ellip_ppm=de,
                                     recovered_coefficients_ppm=recovered,
                                     max_absolute_coefficient_error_ppm=float(np.max(abs(np.array(recovered)-[db, de, 0., 0.])))))
    assert max(r["max_absolute_coefficient_error_ppm"] for r in injection_checks) < .5

    main_fold = fold_records(records["sap_linear"])
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1, 1.5, .8]})
    phase = np.linspace(0, 1, 401)
    theory = prediction.curves(prediction.t0+prediction.period*phase)
    total = theory["beam"]+theory["ellip"]
    axes[0].plot(phase, total.mean(axis=1), color="C1", label="Fixed intrinsic B + E")
    axes[0].fill_between(phase, *np.quantile(total, [.16, .84], axis=1), color="C1", alpha=.25)
    axes[0].plot(phase, theory["beam"].mean(axis=1), color="C0", ls="--", lw=.9, label="Beaming")
    axes[0].plot(phase, theory["ellip"].mean(axis=1), color="C2", ls=":", lw=1.2, label="Ellipsoidal")
    axes[0].set(ylabel="Intrinsic flux [ppm]", title="Frozen fiducial posterior prediction")
    axes[0].legend(fontsize=8, ncol=3)
    draw_overlay(axes[1], main_fold, "SAP: data and prediction receive the same per-sector linear projection")
    axes[1].legend(fontsize=8)
    axes[2].errorbar(main_fold["phase"], main_fold["data"]-main_fold["prediction"], main_fold["error"], fmt="o", ms=3, color="black")
    axes[2].axhline(0, color="C1")
    axes[2].set(ylabel="Residual [ppm]", xlabel="Orbital phase (primary pulse = 0)", xlim=(0, 1))
    fig.savefig(out / "fixed_prediction_overlay.png", dpi=180)
    fig.savefig(out / "fixed_prediction_overlay.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True, constrained_layout=True)
    for ax, (low, high) in zip(axes.ravel(), SEASONS):
        fold = fold_records([r for r in records["sap_linear"] if low <= r["sector"] <= high])
        draw_overlay(ax, fold, f"S{low}-{high}")
        ax.set_xlabel("Orbital phase")
    fig.savefig(out / "season_checks.png", dpi=180)
    fig.savefig(out / "season_checks.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), sharex=True, constrained_layout=True)
    labels = list(CONFIGS)
    for j, ax in enumerate(axes):
        a = [analyses[k]["coefficients_ppm"][j] for k in labels]
        e = [analyses[k]["sector_bootstrap_std_ppm"][j] for k in labels]
        ax.errorbar(np.arange(len(labels)), a, e, fmt="o", color="black")
        ax.axhline([ab, ae][j], color="C1", label="Fixed intrinsic prediction")
        ax.axhline(0, lw=.5, color=".6")
        ax.set_ylabel(["Beaming [ppm]", "Ellipsoidal [ppm]"][j])
    axes[0].legend(fontsize=8)
    axes[-1].set_xticks(np.arange(len(labels)), [k.replace("_", "\n") for k in labels], fontsize=8)
    fig.savefig(out / "diagnostic_amplitudes.png", dpi=180)
    plt.close(fig)

    with (out / "mask_audit.csv").open("w") as stream:
        fields = [k for k in audit[0] if k != "normalization"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(audit)
    summary = dict(target="SLB6 / TIC 382044802", method="Frozen-posterior held-out-phase prediction check; no refit of orbital parameters.",
                   prediction=prediction.summary, reference_amplitudes=amplitudes,
                   photometry=dict(sectors=len(blocks), points=sum(len(b["time"]) for b in blocks),
                                   exposure_days=sum(r["exposure_days"] for r in audit),
                                   fiducial_native_overlap=0, selection_audit=audit),
                   selection="Common quality-zero finite SAP/PDCSAP/background/centroid cadences; all frozen fiducial +/-1 d windows excluded before binning, plus every primary +/-1 d and secondary +/-0.4 d; exposure overlap guarded; no flux clipping.",
                   diagnostics_coefficient_order=["beaming", "ellipsoidal (-cos2)", "cos1", "sin2"],
                   diagnostics=analyses, count_level_injection_checks=injection_checks,
                   injection_scope="Added SAP counts using frozen original normalization before masking/binning/projection. Does not validate pixel extraction, PDC, or astrophysical systematic assumptions.",
                   limitations=["SAP and PDCSAP share the same observations; this is a held-out-phase check, not an independent mission.",
                                "Main figure projects both data and fixed predictions using the same operator; no fitted orbital component is removed or restored.",
                                "Ellipsoidal curve uses the leading circular equilibrium-tide harmonic; eccentricity is retained in beaming.",
                                "Theory bands condition on CK04 logg/metallicity/extinction and alpha=1.3; sensitivity folds use blackbody, alpha=1.2/1.6 and residual third light separately.",
                                "CROWDSAP is applied once to SAP predictions; its uncertainty is not calibrated here.",
                                "No CBV retrieval or pixel-level extraction is included. Available background and centroid regressors are sensitivity cases.",
                                "Sector bootstrap assumes independent sectors; stellar variability and shared systematic errors remain uncalibrated.",
                                "Free-amplitude diagnostics are separate and never used to tune the fixed prediction or its display."],
                   versions={k:importlib.metadata.version(k) for k in ["numpy", "scipy", "astropy", "matplotlib"]},
                   code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")},
                   input_manifest_sha256=inputs.fingerprint(),
                   input_manifest=manifest)
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    np.savez_compressed(out / "diagnostic_sufficient_statistics.npz",
                        **{f"{name}_{key}":np.array([r[key] for r in rows]) for name, rows in records.items() for key in ["normal", "rhs", "sector", "delta_white_chi2"]})
    print(json.dumps(dict(output=str(out), points=summary["photometry"]["points"], prediction=amplitudes,
                         diagnostics={k:{f:v[f] for f in ["coefficients_ppm", "sector_bootstrap_std_ppm"]} for k,v in analyses.items()},
                         injections=injection_checks), indent=2), flush=True)


if __name__ == "__main__":
    main()

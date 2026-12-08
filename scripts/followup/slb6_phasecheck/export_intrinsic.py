"""Export the intrinsic phase curve and its comparison with the same SAP data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import Prediction, Projection, load_blocks
from .inputs import InputBundle
from .run import PHASE_EDGES, phase_bin, save_fold


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--products", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.products / "summary.json").read_text())
    inputs = InputBundle(manifest=args.input_manifest)
    manifest = inputs.verify()
    assert inputs.fingerprint() == summary["input_manifest_sha256"]
    for name, expected in summary["code_sha256"].items():
        assert sha(Path(__file__).with_name(name)) == expected, name
    prediction = Prediction(summary["prediction"]["draws"], inputs=inputs)
    np.testing.assert_allclose(prediction.reference_amplitudes,
                               [summary["reference_amplitudes"][key]
                                for key in ["beam_ppm", "ellip_ppm"]], rtol=1e-12)
    blocks, _ = load_blocks(manifest, prediction)
    observed, intrinsic, projected = [], [], []
    for block in blocks:
        curves = prediction.curves(block["time"], block["exposure"])
        total = curves["beam"] + curves["ellip"]
        projection = Projection(block)
        def fold(value):
            return phase_bin(block, value, projection.error, prediction)
        observed.append(fold(projection.flux(block["values"]["sap"]))[:, 0])
        intrinsic.append(fold(total))
        projected.append(fold(projection.flux(total * block["crowdsap"])))
    observed, intrinsic, projected = map(np.asarray, [observed, intrinsic, projected])
    count = np.sum(np.isfinite(observed), axis=0)
    def mean_sectors(value):
        denominator = count if value.ndim == 2 else count[:, None]
        return np.divide(np.nansum(value, axis=0), denominator,
                         out=np.full(value.shape[1:], np.nan), where=denominator > 0)
    folded = mean_sectors(intrinsic)
    residuals = observed - intrinsic.mean(axis=2)
    scatter = np.nansum((residuals - mean_sectors(residuals))**2, axis=0)
    error = np.sqrt(np.divide(scatter, count * (count - 1),
                             out=np.full(count.shape, np.nan), where=count > 1))
    old = np.genfromtxt(args.products / "sap_linear_fold.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(count, old["sectors"])
    np.testing.assert_allclose(mean_sectors(observed), old["data"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(mean_sectors(projected).mean(axis=1), old["prediction"],
                               atol=1e-10, rtol=0)
    args.outdir.mkdir(parents=True, exist_ok=False)
    save_fold(args.outdir / "intrinsic_fold.csv", dict(
        phase=(PHASE_EDGES[:-1]+PHASE_EDGES[1:])/2,
        prediction=folded.mean(axis=1), lower=np.quantile(folded, .16, axis=1),
        upper=np.quantile(folded, .84, axis=1), error=error, sectors=count))
    phase = np.linspace(0, 1, 1001)
    curves = prediction.curves(prediction.t0 + prediction.period * phase)
    total = curves["beam"] + curves["ellip"]
    save_fold(args.outdir / "intrinsic_curve.csv", dict(
        phase=phase, prediction=total.mean(axis=1),
        lower=np.quantile(total, .16, axis=1), upper=np.quantile(total, .84, axis=1),
        beaming=curves["beam"].mean(axis=1), ellipsoidal=curves["ellip"].mean(axis=1)))
    np.testing.assert_allclose(total.mean(axis=1),
                               curves["beam"].mean(axis=1) + curves["ellip"].mean(axis=1),
                               atol=1e-10, rtol=0)
    receipt = dict(
        input_manifest_sha256=inputs.fingerprint(),
        source_sha256=sha(Path(__file__)),
        summary_sha256=sha(args.products / "summary.json"),
        draws=summary["prediction"]["draws"],
        curve="Intrinsic total, beaming and ellipsoidal means on a dense phase grid; no CROWDSAP, trend removal or residual third-light factor.",
        residual="The same detrended SAP data minus the intrinsic model, evaluated at the actual times and exposure lengths, using the same phase-bin weights and equal-sector averaging. Errors are SEMs of the sector residual means.",
        checks=dict(pinned_inputs_and_model_verified=True,
                    existing_data_prediction_and_sector_counts_reproduced=True,
                    components_sum_to_total=True,
                    no_refitting=True),
        products_sha256={p.name: sha(p) for p in sorted(args.outdir.glob("*.csv"))})
    (args.outdir / "provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

"""Summarize Table 1 noise parameters from the adopted SLB5/SLB6 draws.

Run ``python paper_materials/tabulate_noise_parameters.py --check-manuscript`` to regenerate
the JSON/CSV summaries and verify the corresponding LaTeX rows. This only
reads the saved posterior products in this GaiaTessSLB checkout.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = {
    "SLB5": "results/full_sample/candidate_272090787/epoch_refit_20261208/full_DA",
    "SLB6": "results/runs/slb6_secondary_DA_v4_20261208",
}
CONFIG = [
    ("log_rv_jitter", r"RV jitter, $\sigma_{\rm RV}$ (km\,s$^{-1}$)", 1., 3, "km/s"),
    ("log_phot_jitter", r"Photometric jitter, $\sigma_{\rm phot}$ (ppm)", 1e6, 0, "ppm"),
    ("log_red_amp", r"PDCSAP correlated amplitude, $A_{\rm phot}$ (ppm)", 1e6, 0, "ppm"),
    ("log_red_tau", r"PDCSAP correlation time, $\tau_{\rm phot}$ (d)", 1., 2, "d"),
    ("log_astrom_white", r"AL white jitter, $\sigma_{\rm AL,w}$ ($\mu$as)", 1e3, 1, "microarcsec"),
    ("log_astrom_transit", r"AL transit jitter, $\sigma_{\rm AL,tr}$ ($\mu$as)", 1e3, 1, "microarcsec"),
    ("log_qlp_red_amp", r"QLP correlated amplitude, $A_{\rm QLP}$ (ppm)", 1e6, 0, "ppm"),
    ("log_qlp_red_tau", r"QLP correlation time, $\tau_{\rm QLP}$ (d)", 1., 2, "d"),
    ("log_qlp_error_scale", r"QLP error scale, $s_{\rm err,QLP}$", 1., 3, "dimensionless"),
    ("log_qlp_signal_scale", r"QLP signal scale, $s_{\rm sig,QLP}$", 1., 3, "dimensionless"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def format_value(summary, decimals):
    if summary is None:
        return r"$\ldots$"
    median, minus, plus = (f"{summary[k]:.{decimals}f}" for k in ("median", "minus", "plus"))
    uncertainty = r"\pm" + plus if minus == plus else "^{+" + plus + "}_{-" + minus + "}"
    return "$" + median + uncertainty + "$"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=ROOT.parent)
    parser.add_argument("--outdir", type=Path, default=ROOT / "generated/tables")
    parser.add_argument("--manuscript", type=Path,
                        default=ROOT.parent.parent / "doc_SLB6/sample701.tex")
    parser.add_argument("--check-manuscript", action="store_true")
    args = parser.parse_args()
    adopted_path = ROOT / "tables/joint_system_parameters.json"
    adopted = json.loads(adopted_path.read_text())
    summaries, inputs, shapes = {}, {}, {}
    for target, run in RUNS.items():
        directory = args.analysis_root / run
        samples = directory / "nuts_gpu_samples.npz"
        analysis_path = directory / "analysis.json"
        analysis = json.loads(analysis_path.read_text())
        digest = sha(samples)
        assert digest == analysis["samples_sha256"] == adopted["input_sha256"][str(Path(run)/samples.name)]
        definition = directory / "fit_definition.json"
        inputs[target] = {str(Path(run)/p.name): sha(p) for p in (samples, analysis_path, definition)}
        summaries[target] = {}
        with np.load(samples) as archive:
            shapes[target] = list(archive["period"].shape)
            for key, _, factor, _, _ in CONFIG:
                if key not in archive:
                    assert target == "SLB6" and key.startswith("log_qlp_")
                    summaries[target][key] = None
                    continue
                raw = archive[key].ravel()
                stored = analysis["posterior"][key]
                np.testing.assert_allclose(np.quantile(raw, [.16, .5, .84]),
                                           [stored["q16"], stored["median"], stored["q84"]], rtol=0, atol=1e-12)
                values = factor * np.exp(raw)
                assert np.isfinite(values).all() and (values > 0).all()
                low, median, high = map(float, np.quantile(values, [.16, .5, .84]))
                summaries[target][key] = dict(p16=low, median=median, p84=high,
                                              minus=median-low, plus=high-median)
    rows, latex_rows = [], []
    for key, label, factor, decimals, unit in CONFIG:
        cells = [format_value(summaries[target][key], decimals) for target in RUNS]
        line = " & ".join(r"\fitadd{" + text + "}" for text in [label, *cells]) + r" \\"
        latex_rows.append(line)
        rows.append(dict(parameter=key, label_tex=label, unit=unit, exp_scale=factor,
                         slb5=summaries["SLB5"][key], slb6=summaries["SLB6"][key],
                         slb5_tex=cells[0], slb6_tex=cells[1], latex=line))
    if args.check_manuscript:
        text = args.manuscript.read_text().replace(r"\fitadd", "")
        for row in latex_rows:
            assert text.count(row.replace(r"\fitadd", "")) == 1, row
    args.outdir.mkdir(parents=True, exist_ok=True)
    receipt = dict(table="Table 1, noise and calibration parameters", columns=list(RUNS),
                   transformation="Exponentiate each natural-log posterior draw, convert units, then compute the 16th, 50th and 84th percentiles.",
                   input_sha256=inputs, adopted_table_provenance_sha256=sha(adopted_path),
                   source_sha256=sha(Path(__file__)), posterior_shapes=shapes, rows=rows,
                   definitions={
                       "white_noise": "Additional standard deviations added in quadrature to the measurement errors; log_astrom_* use mas before conversion to microarcsec.",
                       "photometric_covariance": "A^2 exp(-abs(t-t')/tau), separately for PDCSAP and QLP; amplitudes use relative flux before conversion to ppm.",
                       "astrometric_transit": "Standard deviation of a common offset shared by CCD measurements within a Gaia field-of-view transit.",
                       "qlp_error_scale": "Multiplier of QLP photometric error estimates, applied before adding the common photometric white jitter in quadrature.",
                       "qlp_signal_scale": "Multiplier of the QLP model flux deviation from unity.",
                       "inclination": "The two signs of cos(i) are summed over with equal prior weights; the existing absolute inclination offset is retained.",
                   },
                   checks=dict(sample_hashes_match_adopted_table=True, log_quantiles_match_saved_analysis=True,
                               noise_rows=10, numeric_cells=16, unused_qlp_cells=4,
                               manuscript_rows_checked=args.check_manuscript),
                   scope="No refitting. Linear photometric baseline and astrometric nuisance coefficients are marginalized and omitted.")
    (args.outdir/"joint_noise_parameters.json").write_text(json.dumps(receipt, indent=2)+"\n")
    fields = ["parameter", "label_tex", "unit", "slb5_tex", "slb6_tex"]
    with (args.outdir/"joint_noise_parameters.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)
    print("\n".join(latex_rows))


if __name__ == "__main__":
    main()

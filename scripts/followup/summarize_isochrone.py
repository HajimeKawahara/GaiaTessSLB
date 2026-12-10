"""Validate the SLB5/6 isochrone runs and display age-prior sensitivity."""
import argparse
import json
from pathlib import Path

import numpy as np

CASES = ("slb6_catalogue", "slb6_joint", "slb6_floors", "slb5_feros", "slb5_logage_v2")


def reweight(age, logweight):
    weights = np.exp(logweight - np.max(logweight))
    weights /= weights.sum()
    order = np.argsort(age)
    cumulative = np.cumsum(weights[order]) - .5 * weights[order]
    q = np.interp([.16, .5, .84], cumulative, age[order])
    return {"p16": float(q[0]), "median": float(q[1]), "p84": float(q[2]),
            "weight_ess": float(1 / np.sum(weights**2)),
            "note": "Weight ESS is not a chain-autocorrelation-adjusted MCMC ESS."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    reports, draws = {}, {}
    for name in CASES:
        directory = args.runs / name
        report = json.loads((directory / "age_summary.json").read_text())
        with np.load(directory / "samples.npz") as saved:
            samples = {k: saved[k].ravel() for k in saved.files}
        for key in report["posterior"]:
            assert np.all(np.isfinite(samples[key])), (name, key)
            expected = [report["posterior"][key][q] for q in ("p025", "p16", "median", "p84", "p975")]
            np.testing.assert_allclose(np.percentile(samples[key], [2.5, 16, 50, 84, 97.5]), expected)
        diag = report["sampling"]
        reports[name] = {"age_Gyr": report["posterior"]["age"],
                         "mass_Msun": report["posterior"]["mass"], "sampling": diag,
                         "mode_flag": report["mode_check"]["flag"],
                         "checks_pass": (diag["divergences"] == 0 and diag["max_rhat"] < 1.01
                                         and diag["min_ess_bulk"] > 400
                                         and diag["min_ess_tail"] > 400
                                         and diag["tree_depth_limit_hits"] == 0
                                         and min(diag["bfmi"]) > .3
                                         and not report["mode_check"]["flag"])}
        residuals = {key: float((np.median(samples[key]) - val) / err)
                     for key, (val, err) in report["configuration"]["observations"].items()}
        reports[name]["median_prediction_residual_sigma"] = residuals
        draws[name] = samples

    # An independent calculation of the same log-age prior target: the
    # prior-density ratio relative to the linear-age run is exactly 1/age.
    age = draws["slb5_feros"]["age"]
    sensitivity = {"slb5_logage_prior_from_linear_draws": reweight(age, -np.log(age))}
    for name in ("slb6_floors", "slb5_feros"):
        report = json.loads((args.runs / name / "age_summary.json").read_text())
        obs = report["configuration"]["observations"]
        ak = report["configuration"]["raw_extinction"]["ak"]
        k, error = obs["kmag"]
        pred = draws[name]["kmag"]
        logratio = -.5 * (((pred - k - ak) / error)**2 - ((pred - k) / error)**2)
        sensitivity[name + "_zero_extinction"] = reweight(draws[name]["age"], logratio)
    comparison = {
        "cases": reports, "sensitivity": sensitivity,
        "supplied_diagram_Gyr": [2.05, 2.43, 2.82],
        "scope": "Independent single-star MIST fits. Supplied diagram interval is not assumed to be a known posterior quantile. SLB5 age is strongly prior-dependent.",
        "all_primary_checks_pass": all(reports[n]["checks_pass"] for n in CASES[:4]),
        "all_checks_pass": all(v["checks_pass"] for v in reports.values()),
    }
    (args.runs / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, case, label, color in zip(axes, ("slb6_floors", "slb5_feros"),
                                     ("TIC 382044802 (SLB6)", "TIC 272090787 (SLB5)"),
                                     ("#D55E00", "#0072B2")):
        x = np.sort(draws[case]["age"])
        ax.plot(x, (np.arange(len(x)) + .5) / len(x), color=color, label="Uniform age prior")
        q = reports[case]["age_Gyr"]
        ax.axvspan(q["p16"], q["p84"], color=color, alpha=.13, label="16--84% interval")
        ax.set(title=label, xlabel="Isochrone age (Gyr)", ylabel="Cumulative posterior probability",
               ylim=(0, 1), xlim=(0, 5 if case.startswith("slb6") else 13.8))
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].axvline(2.43, color=".35", ls="--", label="Supplied diagram: 2.43 Gyr")
    x = np.sort(draws["slb5_logage_v2"]["age"])
    axes[1].plot(x, (np.arange(len(x)) + .5) / len(x), color=".35", ls="--", label="Uniform log-age prior")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right", frameon=False)
    fig.savefig(args.runs / "age_posteriors.png", dpi=180)
    fig.savefig(args.runs / "age_posteriors.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(json.dumps({"checks_pass": comparison["all_checks_pass"], "sensitivity": sensitivity}, indent=2))


if __name__ == "__main__":
    main()

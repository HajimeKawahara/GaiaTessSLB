"""Fit independent stellar measurements with the pinned kemasuda/jaxstar MIST model.

Example (install the jaxstar commit recorded in the input JSON first)::

    JAX_PLATFORMS=cpu python -m scripts.followup.isochrone_age \
        --input inputs.json --grid mistgrid_iso.npz --out results/new_run

Observations use K, dex, apparent dereddened Ks magnitudes, and mas. Extinction
and any parallax correction must be documented in the input JSON; this runner
does not infer them or reuse joint-fit stellar mass/temperature priors.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quantiles(values):
    q = np.percentile(values, [2.5, 16, 50, 84, 97.5])
    return dict(zip(("p025", "p16", "median", "p84", "p975"), map(float, q)))


def plot_fit(model, samples, config, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = {k: np.asarray(v).ravel() for k, v in samples.items()}
    obs = config["observations"]
    age = np.percentile(s["age"], [16, 50, 84])
    feh = float(np.median(s["feh_init"]))
    fig, (hr, posterior) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    take = np.random.default_rng(42).choice(len(s["age"]), min(2000, len(s["age"])), replace=False)
    hr.scatter(s["teff"][take], s["kmag_abs"][take], s=4, alpha=.12,
               color="slategray", rasterized=True, label="Posterior draws")
    for a, color in zip(age, ("#0072B2", "#7B3294", "#D55E00")):
        pred = model({"logage": np.log10(a * 1e9), "feh_init": feh,
                      "eep": np.linspace(202, 550, 1800)}, keys=("teff", "kmag_abs"))
        x, y = np.asarray(pred["teff"]), np.asarray(pred["kmag_abs"])
        good = np.isfinite(x) & np.isfinite(y)
        hr.plot(np.where(good, x, np.nan), np.where(good, y, np.nan),
                color=color, lw=1.5, label=f"{a:.2f} Gyr")
    t, et = obs["teff"]
    k, ek = obs["kmag"]
    parallax, eparallax = obs["parallax"]
    mk = k + 5 * np.log10(parallax) - 10
    emk = np.hypot(ek, 5 / np.log(10) * eparallax / parallax)
    hr.errorbar(t, mk, xerr=et, yerr=emk, fmt="o", mfc="white", mec="black",
                color="black", capsize=3, label=r"Observed ($1\sigma$)")
    hr.set(xlim=(t + 5 * et, t - 5 * et), ylim=(mk + .45, mk - .45),
           xlabel=r"$T_{\rm eff}$ (K)", ylabel=r"$M_{K_s}$ (mag)")
    hr.legend(fontsize=8, title=f"MIST v1.2; initial [Fe/H] = {feh:+.3f}", title_fontsize=8)
    posterior.hist(s["age"], bins=60, density=True, histtype="stepfilled", alpha=.35,
                   color="#0072B2")
    posterior.axvspan(age[0], age[2], color="#0072B2", alpha=.12, label="16--84% interval")
    posterior.axvline(age[1], color="#0072B2", label=f"Median {age[1]:.2f} Gyr")
    reference = config.get("reference_age_Gyr")
    if reference:
        posterior.axvline(reference[1], color="#D55E00", ls="--", label="Supplied SLB6 figure")
    posterior.set(xlabel="Isochrone age (Gyr)", ylabel="Posterior density", xlim=(0, 13.8))
    posterior.legend(fontsize=8)
    fig.suptitle(config["label"])
    fig.savefig(output / "isochrone.png", dpi=180)
    fig.savefig(output / "isochrone.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--tree-depth", type=int, default=10)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.out}")
    config = json.loads(args.input.read_text())

    import jax
    import numpyro
    jax.config.update("jax_enable_x64", True)
    numpyro.set_host_device_count(4)
    import arviz as az
    az.Numba.disable_numba()  # Avoid writes to the shared environment's JIT cache.
    from jaxstar.mistfit import MistModel, MistFit, plot_missed_modes

    model = MistModel.from_isochrones(path=args.grid)
    fit = MistFit(model=model, observations=config["observations"])
    options = dict(linear_age=True, flat_age_marginal=False, logamin=8.,
                   logamax=10.14, fmin=-1., fmax=.5, eepmin=202., eepmax=600.,
                   massmin=.1, massmax=2.5, dist_scale=1.35)
    options.update(config.get("model_kwargs", {}))
    print("Input:", json.dumps(config["observations"]), flush=True)
    result = fit.run_nuts(jax.random.PRNGKey(args.seed), num_chains=4,
                          num_warmup=args.warmup, num_samples=args.samples,
                          target_accept_prob=.95, max_tree_depth=args.tree_depth, dense_mass=True,
                          progress_bar=False, model_kwargs=options,
                          extra_fields=("energy", "potential_energy", "accept_prob", "num_steps"),
                          output_keys=("kmag_abs",), init_kwargs={"feh_step": .1})
    print("Sampling finished", flush=True)
    fit.save_result(result, args.out)
    samples = {k: np.asarray(v) for k, v in result.get_samples(group_by_chain=True).items()}
    extras = {k: np.asarray(v) for k, v in result.get_extra_fields(group_by_chain=True).items()}
    np.savez_compressed(args.out / "samples.npz", **samples)
    names = ["age", "feh_init", "eep", "distance", "mass", "radius", "teff", "feh", "kmag_abs"]
    idata = fit.to_inference_data(result)
    diagnostics = az.summary(idata, var_names=names, round_to="none")
    diagnostics.to_csv(args.out / "diagnostics.csv")
    mode_check = fit.check_missed_modes(result, feh_step=.1)
    figure = plot_missed_modes(mode_check)
    figure.savefig(args.out / "mode_check.png", dpi=150)
    report = {
        "configuration": config, "model_kwargs": options,
        "sampling": {"seed": args.seed, "chains": 4, "warmup": args.warmup, "samples": args.samples,
                     "divergences": int(np.sum(extras["diverging"])),
                     "max_rhat": float(diagnostics.r_hat.max()),
                     "min_ess_bulk": float(diagnostics.ess_bulk.min()),
                     "min_ess_tail": float(diagnostics.ess_tail.min()),
                     "max_tree_depth": args.tree_depth,
                     "tree_depth_limit_hits": int(np.sum(extras["num_steps"] >= 2**args.tree_depth - 1)),
                     "bfmi": np.asarray(az.bfmi(idata)).tolist()},
        "posterior": {k: quantiles(samples[k]) for k in names},
        "mode_check": {"flag": bool(mode_check["flag"]), "regions": mode_check["regions"],
                       "scope": "Native log-age/EEP scan maximized over FeH at fixed distance; not a proof of global convergence."},
        "hashes": {"input": sha256(args.input), "grid": sha256(args.grid), "script": sha256(__file__)},
        "versions": {k: importlib.metadata.version(k) for k in ("jaxstar", "jax", "numpyro", "numpy", "arviz")},
        "limitations": "Conditional single-star MIST age; stellar model systematics and prior binary mass transfer are not marginalized.",
    }
    # Diagnostic regions contain NumPy scalar/array values.
    def encode(value):
        return value.tolist() if hasattr(value, "tolist") else str(value)
    (args.out / "age_summary.json").write_text(json.dumps(report, indent=2, default=encode) + "\n")
    plot_fit(model, samples, config, args.out)
    import matplotlib.pyplot as plt
    az.plot_trace(idata, var_names=["age", "feh_init", "mass", "distance"])
    plt.gcf().tight_layout()
    plt.gcf().savefig(args.out / "trace.png", dpi=140, bbox_inches="tight")
    plt.close("all")
    print(json.dumps({"posterior": report["posterior"]["age"], "sampling": report["sampling"],
                      "mode_flag": report["mode_check"]["flag"]}), flush=True)


if __name__ == "__main__":
    main()

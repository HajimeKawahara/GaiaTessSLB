"""Publication figure for SLC6: primary components, epoch AL astrometry and RV.

Uses the completed posterior without refitting. The primary dip is the WD
transit during the lensing event; no secondary observations enter this figure.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.fitting.analyze_slc6 import nuisance, table
from joint_slb.fit import ou_whiten
from joint_slb import jax_model as core
from joint_slb.model import RSUN_AU
from slc6.data import ROOT, OUT, load_data, sha
from slc6.likelihood import KEYS, Likelihood
from slc6.model import derived, positions, primary_curve, radial_velocity, photocentre_al
from slc6.run import source_hashes, save_json


def primary_components(time, p, exposure=1/144, oversample=15):
    """Split the fitted, exposure-integrated primary signal exactly."""
    t = jnp.asarray(time)
    ex = jnp.broadcast_to(jnp.asarray(exposure), t.shape)
    q, w = core.quadrature(oversample)
    d = derived(p)
    a, b = positions(t[..., None] + ex[..., None]*(q-.5), p, d)
    rel = a-b
    impact = core._sqrt_zero(jnp.sum(rel[..., :2]**2, axis=-1))/(p["r1"]*RSUN_AU)
    re = core._sqrt_zero(core._LENS_COEFF*p["m2"]*jnp.abs(rel[..., 2]))/p["r1"]
    sq = jnp.sqrt(p["q1"])
    u1, u2 = 2*sq*p["q2"], sq*(1-2*p["q2"])
    dilution = (1+d["f_tess"])*(1+p["third_light"])
    pulse = 2*core.blocked_flux(impact, re, u1, u2, 40)
    dip = -core.blocked_flux(impact, d["rwd_solar"]/p["r1"], u1, u2, 40)
    return tuple(jnp.sum(w*jnp.where(rel[..., 2] > 0, signal, 0.)/dilution, axis=-1)
                 for signal in (pulse, dip))


def corrected_photometry(data, like, p, center):
    physical = np.asarray(jax.jit(lambda q:primary_curve(
        like.phot["time"], q, like.phot["exposure"], like.oversample))(p))
    rows = []
    for i, event in enumerate(data["phot"]):
        t = event["time"]
        m = physical[i, :len(t)]
        x = t-event["center"]
        basis = np.column_stack([np.ones(len(t)), x, x*x])
        matrix = np.column_stack([1+event["flux"]-m, .02*m[:, None]*basis])
        white, _ = ou_whiten(t, event["error"]**2+np.exp(2*p["log_phot_jitter"]),
                            np.exp(p["log_red_amp"]), np.exp(p["log_red_tau"]), matrix)
        X = white[:, 1:]
        coef = .02*np.linalg.solve(np.eye(3)+X.T@X, X.T@white[:, 0])
        baseline = 1+basis@coef
        corrected = ((1+event["flux"])/baseline-1)*1e6
        error = np.sqrt(event["error"]**2+np.exp(2*p["log_phot_jitter"]))/baseline*1e6
        offset = (t-center+.5*p["period"]) % p["period"]-.5*p["period"]
        for j in range(len(t)):
            rows.append(dict(sector=event["sector"], cycle=event["cycle"], time_btjd=t[j],
                             offset_days=offset[j], flux_ppm=corrected[j], error_ppm=error[j],
                             model_ppm=(m[j]-1)*1e6, residual_ppm=corrected[j]-(m[j]-1)*1e6))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="nuts_gpu_primary_epochs_final")
    args = parser.parse_args()
    prefix = OUT/args.prefix
    dest = OUT/(args.prefix+"_analysis")
    run = json.loads(Path(str(prefix)+"_summary.json").read_text())
    report = json.loads((dest/"analysis.json").read_text())
    if run["status"] != "complete" or not report["diagnostics"]["passes_scoped_sampling_thresholds"]:
        raise RuntimeError("A completed posterior passing the scoped diagnostics is required")
    if not set(source_hashes()).issubset(run["source_sha256"]):
        raise RuntimeError("The sampled source manifest is incomplete")
    for name, digest in run["source_sha256"].items():
        if sha(ROOT/name) != digest:
            raise RuntimeError("Sampled source has changed: "+name)
    if sha(str(prefix)+"_samples.npz") != report["samples_sha256"]:
        raise RuntimeError("Posterior samples have changed")
    data = load_data(write=False)
    if data["manifest"] != json.loads((OUT/"input_manifest.json").read_text()):
        raise RuntimeError("Fitted inputs have changed")
    like = Likelihood(data, run["configuration"]["oversample"])
    p = report["representative_draw"]["parameters"]
    center = report["representative_draw"]["primary_epoch_near_reference_btjd"]
    with np.load(str(prefix)+"_samples.npz") as archive:
        samples = {k:archive[k].ravel().copy() for k in KEYS}
    with np.load(dest/"derived_samples.npz") as archive:
        derived_draws = {k:archive[k].copy() for k in archive.files}
    rng = np.random.default_rng(382044806)
    selected = np.sort(rng.choice(len(samples["m2"]), size=512, replace=False))
    subset = {k:jnp.asarray(v[selected]) for k, v in samples.items()}
    subset["cosi"] = jnp.asarray(derived_draws["cosi_signed"][selected])
    grid = np.linspace(-.36, .36, 901)
    phase_grid = np.linspace(0, 1, 601)
    pulse, dip = map(np.asarray, jax.jit(lambda q:primary_components(center+grid, q))(p))
    total = np.asarray(primary_curve(center+grid, p, 1/144, like.oversample))-1
    add_error = float(np.max(np.abs(pulse+dip-total))*1e6)
    np.testing.assert_allclose(pulse+dip, total, atol=2e-12, rtol=0)
    if np.min(pulse) < -1e-12 or np.max(dip) > 1e-12:
        raise RuntimeError("Incorrect primary-component signs")
    # Batched evaluation keeps the posterior ribbons small in GPU memory.
    photo_fn = jax.jit(jax.vmap(lambda q:primary_curve(center+jnp.asarray(grid), q, 1/144, 15)))
    rv_fn = jax.jit(jax.vmap(lambda q:radial_velocity(center+jnp.asarray(phase_grid)*p["period"], q)))
    pc, rc = [], []
    for start in range(0, len(selected), 32):
        batch = {k:v[start:start+32] for k, v in subset.items()}
        pc.append(np.asarray(photo_fn(batch)))
        rc.append(np.asarray(rv_fn(batch)))
    quantiles = [.025, .16, .5, .84, .975]
    phot_bands = np.quantile((np.concatenate(pc)-1)*1e6, quantiles, axis=0)
    rv_bands = np.quantile(np.concatenate(rc), quantiles, axis=0)
    points = corrected_photometry(data, like, p, center)
    table(dest/"joint_fit_primary_points.csv", points)
    x = np.array([r["offset_days"] for r in points])
    y = np.array([r["flux_ppm"] for r in points])
    residual = np.array([r["residual_ppm"] for r in points])
    errors = np.array([r["error_ppm"] for r in points])
    bins = []
    for lo, hi in zip(np.arange(-.36, .361, 20/1440)[:-1], np.arange(-.36, .361, 20/1440)[1:]):
        mask = (x >= lo) & (x < hi)
        if not mask.any():
            continue
        w = 1/errors[mask]**2
        bins.append(dict(offset_days=float(np.average(x[mask], weights=w)),
                         flux_ppm=float(np.average(y[mask], weights=w)),
                         residual_ppm=float(np.average(residual[mask], weights=w)),
                         points=int(mask.sum())))
    table(dest/"joint_fit_primary_bins.csv", bins)
    # Display the actual along-scan observations after one fixed nuisance fit.
    # Model intervals subtract that same fit, so they include nuisance uncertainty.
    ast = data["ast"]
    theta = np.deg2rad(ast["theta_deg"])
    st, ct, dt = np.sin(theta), np.cos(theta), ast["years_from_ref"]
    design = np.column_stack([100*st, 100*ct, 100*dt*st, 100*dt*ct,
                              ast["nu_eff_sigma"]*ast["colour_factor"], .02*ast["parallax_factor"]])
    coef, _ = nuisance(like, {**p, "cosi":abs(p["cosi"])}, np.sign(p["cosi"]))
    reference_nuisance = (dt*(like.pm_origin[0]*st+like.pm_origin[1]*ct)
                          +(p["parallax"]+like.bias_mean)*ast["parallax_factor"]+design@np.asarray(coef))
    orbit_draws = np.asarray(jax.jit(jax.vmap(lambda q:photocentre_al(
        jnp.asarray(ast["time"]), jnp.asarray(theta), q)))(subset))
    d = {k:v[selected, None] for k, v in derived_draws.items()}
    adjusted_models = (orbit_draws+d["east_offset_mas"]*st+d["north_offset_mas"]*ct
                       +dt*(d["pmra_masyr"]*st+d["pmdec_masyr"]*ct)
                       +(samples["parallax"][selected, None]+d["parallax_bias_mas"])*ast["parallax_factor"]
                       +d["delta_nu_eff"]*ast["colour_factor"]-reference_nuisance)
    orbit = np.asarray(photocentre_al(jnp.asarray(ast["time"]), jnp.asarray(theta), p))
    astrows, ast_bands = [], []
    for i in range(len(ast["transit_ids"])):
        mask = ast["transit_index"] == i
        w = 1/(ast["error"][mask]**2+np.exp(2*p["log_astrom_white"]))
        yy = np.average((ast["al"]-reference_nuisance)[mask], weights=w)
        mm = np.average(orbit[mask], weights=w)
        astrows.append(dict(time_btjd=float(np.average(ast["time"][mask], weights=w)),
                            observed_orbital_al_mas=float(yy), model_orbital_al_mas=float(mm),
                            residual_mas=float(yy-mm),
                            error_mas=float(np.sqrt(1/w.sum()+np.exp(2*p["log_astrom_transit"])))))
        ast_bands.append(np.quantile(np.average(adjusted_models[:, mask], weights=w, axis=1), quantiles))
    saved = list(csv.DictReader((dest/"epoch_astrometry_fit.csv").open()))
    for actual, expected in zip(astrows, saved, strict=True):
        for key in actual:
            np.testing.assert_allclose(actual[key], float(expected[key]), atol=1e-9, rtol=0)
    ast_bands = np.array(ast_bands).T
    rv = data["rv"]
    phase = ((rv["time"]-center)/p["period"]) % 1
    rvmodel = np.asarray(radial_velocity(rv["time"], p))
    rverror = np.sqrt(rv["error"]**2+np.exp(2*p["log_rv_jitter"]))
    plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                         "savefig.dpi":180, "figure.facecolor":"white", "pdf.fonttype":42})
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.6), sharex="col", layout="constrained",
                             gridspec_kw={"height_ratios":[2, 1]})
    dark, teal, cyan, gray = "#0f172a", "#075985", "#0891b2", "#64748b"
    ax = axes[0, 0]
    ax.scatter(x, y, s=2.5, color=gray, alpha=.08, rasterized=True)
    ax.fill_between(grid, phot_bands[0], phot_bands[4], color=cyan, alpha=.15)
    ax.fill_between(grid, phot_bands[1], phot_bands[3], color=cyan, alpha=.35)
    ax.plot(grid, total*1e6, color=teal, lw=1.8, label="Combined model")
    ax.plot(grid, pulse*1e6, color="#d97706", lw=.85, label="Pulse (lensing)")
    ax.plot(grid, dip*1e6, color="#be185d", lw=.85, label="Dip (WD transit)")
    ax.scatter([r["offset_days"] for r in bins], [r["flux_ppm"] for r in bins], s=16, color=dark, zorder=5)
    ax.set(xlim=(-.36, .36), ylim=(-450, 750), ylabel="TESS flux (ppm)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axes[1, 0]
    ax.scatter(x, residual, s=2.5, color=gray, alpha=.08, rasterized=True)
    ax.scatter([r["offset_days"] for r in bins], [r["residual_ppm"] for r in bins], s=16, color=dark, zorder=5)
    ax.set(ylim=(-450, 450), xlabel="Days from fitted conjunction", ylabel="Residual (ppm)")
    at = np.array([r["time_btjd"] for r in astrows])
    ay = np.array([r["observed_orbital_al_mas"] for r in astrows])
    am = np.array([r["model_orbital_al_mas"] for r in astrows])
    ae = np.array([r["error_mas"] for r in astrows])
    ax = axes[0, 1]
    ax.errorbar(at, ay, yerr=ae, fmt=".", color=dark, ms=4, lw=.8, label="Gaia transits")
    ax.vlines(at, ast_bands[0], ast_bands[4], color=cyan, alpha=.25, lw=4)
    ax.vlines(at, ast_bands[1], ast_bands[3], color=cyan, alpha=.55, lw=3)
    ax.scatter(at, am, s=23, color=teal, marker="_", linewidths=1.4, zorder=4, label="Projected model")
    ax.set(ylabel="Along-scan orbit (mas)", ylim=(-.62, .7))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax = axes[1, 1]
    ax.errorbar(at, ay-am, yerr=ae, fmt=".", color=dark, ms=4, lw=.8)
    ax.set(xlabel="BTJD (TDB)", ylabel="Residual (mas)")
    ax = axes[0, 2]
    ax.fill_between(phase_grid, rv_bands[0], rv_bands[4], color=cyan, alpha=.15)
    ax.fill_between(phase_grid, rv_bands[1], rv_bands[3], color=cyan, alpha=.35)
    ax.plot(phase_grid, np.asarray(radial_velocity(center+phase_grid*p["period"], p)), color=teal, lw=1.8)
    ax.errorbar(phase, rv["velocity"], yerr=rverror, fmt=".", color=dark, ms=5, lw=.9)
    ax.set(xlim=(-.02, 1.02), ylabel="RV (km/s)")
    ax = axes[1, 2]
    ax.errorbar(phase, rv["velocity"]-rvmodel, yerr=rverror, fmt=".", color=dark, ms=5, lw=.9)
    ax.set(xlabel="Orbital phase", ylabel="Residual (km/s)")
    for ax in axes[1]:
        ax.axhline(0, color=cyan, lw=1)
    if any(ax.get_title() for ax in axes.flat) or fig._suptitle is not None:
        raise RuntimeError("Publication figure must have no titles")
    for suffix in ("png", "pdf"):
        fig.savefig(dest/("joint_fit_pulsedip."+suffix), bbox_inches="tight")
    plt.close(fig)
    table(dest/"joint_fit_pulsedip_components.csv", [dict(offset_days=t, pulse_ppm=a*1e6,
        dip_ppm=b*1e6, combined_ppm=c*1e6) for t, a, b, c in zip(grid, pulse, dip, total)])
    np.savez_compressed(dest/"joint_fit_model_bands.npz", quantiles=quantiles, primary_offset_days=grid,
                        primary_ppm=phot_bands, rv_phase=phase_grid, rv_kms=rv_bands,
                        astrometry_time_btjd=at, astrometry_al_mas=ast_bands, posterior_indices=selected)
    receipt = dict(target="TIC 382044802 / SLC6", samples_sha256=report["samples_sha256"],
        analysis_sha256=sha(dest/"analysis.json"), plot_source_sha256=sha(__file__),
        representative_draw=report["representative_draw"], posterior_band_draws=len(selected),
        intervals="Pointwise equal-tailed 68% and 95% model intervals; no observation noise added.",
        primary="10-minute exposure-integrated lensing pulse and negative WD transit. Both thin curves sum to the thick representative-draw curve. Secondary excluded.",
        baseline="Conditional-mean multiplicative quadratic per event, under fitted OU covariance. No GP realization subtracted. Twenty-minute display bins; all 10-minute fitted points retained in CSV.",
        astrometry="77 inverse-white-variance transit means of 681 AF CCDs. Subtract one fixed conditional-mean position/proper-motion/parallax/colour model. Predictions use each observation's scan angle; no interpolation between scans. Intervals include conditional nuisance and inclination-sign draws. Error bars include fitted white and transit noise.",
        rv="31 epoch RVs; error bars include fitted RV jitter.",
        panel_titles=False, pulse_peak_ppm=float(pulse.max()*1e6), dip_minimum_ppm=float(dip.min()*1e6),
        sum_check_max_error_ppm=add_error, astrometry_reproduction_tolerance_mas=1e-9,
        reproduce="python plot_slc6_pulsedip.py --prefix "+args.prefix)
    save_json(dest/"joint_fit_pulsedip.json", receipt)
    shutil.copy2(__file__, dest/"plot_source.py")
    print(json.dumps({k:receipt[k] for k in ["pulse_peak_ppm", "dip_minimum_ppm", "sum_check_max_error_ppm"]}, indent=2))


if __name__ == "__main__":
    main()

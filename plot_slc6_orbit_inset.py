"""Replot the saved SLC6 fit with connected AL predictions and a sky-orbit inset.

No refitting and no change to the original pulse/dip data or posterior bands.
The inset is a photocentre model in angular sky coordinates, not 2D Gaia data.
"""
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

from slc6.data import ROOT, OUT, load_data, sha
from slc6.model import derived, positions, photocentre_al, radial_velocity

DEST = OUT/"nuts_gpu_primary_epochs_final_analysis"
STEM = "joint_fit_orbit_inset"


def read_table(name):
    rows = list(csv.DictReader((DEST/name).open()))
    return {k:np.array([float(row[k]) for row in rows]) for k in rows[0]}


def sky_photocentre(time, p):
    """East, North in mas; the fit's positions are North, East, away in AU."""
    d = derived(p)
    a, b = positions(jnp.asarray(time), p, d)
    photo = ((1-d["beta_g"])*a+d["beta_g"]*b)*p["parallax"]
    return photo[..., jnp.array([1, 0])]


def main():
    original = json.loads((DEST/"joint_fit_pulsedip.json").read_text())
    analysis = json.loads((DEST/"analysis.json").read_text())
    run = json.loads((OUT/"nuts_gpu_primary_epochs_final_summary.json").read_text())
    index = json.loads((OUT/"preferred_fit.json").read_text())
    for name, digest in index["products_sha256"].items():
        # Rendered figures are not inputs here; PDF timestamps can change when
        # the unchanged saved analysis is regenerated on another machine.
        if Path(name).suffix.lower() in [".pdf", ".png"]:
            continue
        if sha(ROOT/name) != digest:
            raise RuntimeError("Original fit artifact changed: "+name)
    for name, digest in run["source_sha256"].items():
        if sha(ROOT/name) != digest:
            raise RuntimeError("Sampled implementation changed: "+name)
    if not analysis["diagnostics"]["passes_scoped_sampling_thresholds"]:
        raise RuntimeError("Final sampling diagnostics did not pass")
    data = load_data(write=False)
    if data["manifest"] != json.loads((OUT/"input_manifest.json").read_text()):
        raise RuntimeError("The fitted input selection or hashes changed")
    p = original["representative_draw"]["parameters"]
    center = original["representative_draw"]["primary_epoch_near_reference_btjd"]
    points = read_table("joint_fit_primary_points.csv")
    bins = read_table("joint_fit_primary_bins.csv")
    components = read_table("joint_fit_pulsedip_components.csv")
    ast = read_table("epoch_astrometry_fit.csv")
    rv = read_table("epoch_rv_fit.csv")
    with np.load(DEST/"joint_fit_model_bands.npz") as archive:
        bands = {k:archive[k].copy() for k in archive.files}
    np.testing.assert_allclose(components["pulse_ppm"]+components["dip_ppm"],
                               components["combined_ppm"], atol=2e-6, rtol=0)
    np.testing.assert_array_equal(bands["astrometry_time_btjd"], ast["time_btjd"])
    orbit_phase = np.linspace(0, 1, 1201)
    sky = np.asarray(jax.jit(lambda t:sky_photocentre(t, p))(center+orbit_phase*p["period"]))
    np.testing.assert_allclose(sky[0], sky[-1], atol=1e-10, rtol=0)
    # Independently reproject the plotted East/North coordinates to every CCD AL.
    theta = np.deg2rad(data["ast"]["theta_deg"])
    ccd_sky = np.asarray(sky_photocentre(data["ast"]["time"], p))
    projected = ccd_sky[:, 0]*np.sin(theta)+ccd_sky[:, 1]*np.cos(theta)
    al = np.asarray(photocentre_al(data["ast"]["time"], jnp.asarray(theta), p))
    projection_error = float(np.max(np.abs(projected-al)))
    np.testing.assert_allclose(projected, al, atol=1e-12, rtol=0)
    for i in range(len(ast["time_btjd"])):
        selected = data["ast"]["transit_index"] == i
        w = 1/(data["ast"]["error"][selected]**2+np.exp(2*p["log_astrom_white"]))
        np.testing.assert_allclose(np.average(projected[selected], weights=w),
                                   ast["model_orbital_al_mas"][i], atol=1e-10, rtol=0)
    dark, teal, cyan, gray = "#0f172a", "#075985", "#0891b2", "#64748b"
    plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                         "savefig.dpi":180, "figure.facecolor":"white", "pdf.fonttype":42})
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.6), sharex="col", layout="constrained",
                             gridspec_kw={"height_ratios":[2, 1]})
    grid = components["offset_days"]
    ax = axes[0, 0]
    ax.scatter(points["offset_days"], points["flux_ppm"], s=2.5, color=gray, alpha=.08, rasterized=True)
    fb = bands["primary_ppm"]
    ax.fill_between(bands["primary_offset_days"], fb[0], fb[4], color=cyan, alpha=.15)
    ax.fill_between(bands["primary_offset_days"], fb[1], fb[3], color=cyan, alpha=.35)
    ax.plot(grid, components["combined_ppm"], color=teal, lw=1.8, label="Combined model")
    ax.plot(grid, components["pulse_ppm"], color="#d97706", lw=.85, label="Pulse (lensing)")
    ax.plot(grid, components["dip_ppm"], color="#be185d", lw=.85, label="Dip (WD transit)")
    ax.scatter(bins["offset_days"], bins["flux_ppm"], s=16, color=dark, zorder=5)
    ax.set(xlim=(-.36, .36), ylim=(-450, 750), ylabel="TESS flux (ppm)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axes[1, 0]
    ax.scatter(points["offset_days"], points["residual_ppm"], s=2.5, color=gray, alpha=.08, rasterized=True)
    ax.scatter(bins["offset_days"], bins["residual_ppm"], s=16, color=dark, zorder=5)
    ax.set(ylim=(-450, 450), xlabel="Days from fitted conjunction", ylabel="Residual (ppm)")
    at, ay, am, ae = (ast[k] for k in ["time_btjd", "observed_orbital_al_mas", "model_orbital_al_mas", "error_mas"])
    order = np.argsort(at, kind="stable")
    ax = axes[0, 1]
    ax.errorbar(at, ay, yerr=ae, fmt=".", color=dark, ms=4, lw=.8, label="Gaia transits")
    ab = bands["astrometry_al_mas"]
    ax.vlines(at, ab[0], ab[4], color=cyan, alpha=.25, lw=4)
    ax.vlines(at, ab[1], ab[3], color=cyan, alpha=.55, lw=3)
    ax.plot(at[order], am[order], color=teal, lw=.6, marker="_", ms=4,
            markeredgewidth=1.1, zorder=4, label="Projected model")
    ax.set(ylabel="Along-scan orbit (mas)", ylim=(-.50, 1.02))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    inset = ax.inset_axes([.10, .70, .29, .27])
    inset.plot(sky[:, 0], sky[:, 1], color=teal, lw=.65)
    inset.plot(0, 0, marker="+", color=".35", ms=4, markeredgewidth=.65)
    inset.set(xlim=(.34, -.34), ylim=(-.34, .34),
              xticks=[-.3, 0, .3], yticks=[-.3, 0, .3])
    inset.set_aspect("equal", adjustable="box")
    inset.tick_params(axis="both", labelsize=6.5, length=2, pad=1)
    inset.set_xlabel(r"$\Delta\alpha^\ast$ (mas)", fontsize=7, labelpad=1)
    inset.set_ylabel(r"$\Delta\delta$ (mas)", fontsize=7, labelpad=1)
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.45)
    ax = axes[1, 1]
    ax.errorbar(at, ast["residual_mas"], yerr=ae, fmt=".", color=dark, ms=4, lw=.8)
    ax.set(xlabel="BTJD (TDB)", ylabel="Residual (mas)")
    ax = axes[0, 2]
    ph, rb = bands["rv_phase"], bands["rv_kms"]
    ax.fill_between(ph, rb[0], rb[4], color=cyan, alpha=.15)
    ax.fill_between(ph, rb[1], rb[3], color=cyan, alpha=.35)
    ax.plot(ph, np.asarray(radial_velocity(center+ph*p["period"], p)), color=teal, lw=1.8)
    rve = np.sqrt(rv["error_kms"]**2+np.exp(2*p["log_rv_jitter"]))
    ax.errorbar(rv["phase"], rv["velocity_kms"], yerr=rve, fmt=".", color=dark, ms=5, lw=.9)
    ax.set(xlim=(-.02, 1.02), ylabel="RV (km/s)")
    ax = axes[1, 2]
    ax.errorbar(rv["phase"], rv["residual_kms"], yerr=rve, fmt=".", color=dark, ms=5, lw=.9)
    ax.set(xlabel="Orbital phase", ylabel="Residual (km/s)")
    for ax in axes[1]:
        ax.axhline(0, color=cyan, lw=1)
    assert not any(ax.get_title() for ax in [*axes.flat, inset]) and fig._suptitle is None
    assert inset.get_aspect() == 1.0 and inset.xaxis_inverted()
    for ext in ["pdf", "png"]:
        fig.savefig(DEST/(STEM+"."+ext), bbox_inches="tight")
    plt.close(fig)
    np.savetxt(DEST/(STEM+"_sky.csv"), np.column_stack([orbit_phase, sky]), delimiter=",",
               header="phase_from_primary,photocentre_east_mas,photocentre_north_mas", comments="")
    inputs = ["analysis.json", "joint_fit_pulsedip.json", "joint_fit_primary_points.csv",
              "joint_fit_primary_bins.csv", "joint_fit_pulsedip_components.csv",
              "epoch_astrometry_fit.csv", "epoch_rv_fit.csv", "joint_fit_model_bands.npz"]
    receipt = dict(target="TIC 382044802 / SLC6", representative_draw=original["representative_draw"],
        samples_sha256=analysis["samples_sha256"], source_sha256=sha(__file__),
        input_sha256={str((DEST/f).relative_to(ROOT)):sha(DEST/f) for f in inputs},
        changes=["AL predictions connected in chronological order with a thin line as a visual guide; each point uses its own scan angle, so the connector is not a continuous sky trajectory.",
                 "Inset: the same draw's luminous-photocentre orbit, East left and North up, equal mas scales; plus symbol at the barycentre. No fictitious 2D astrometric observations are shown."],
        unchanged="Original primary pulse/dip/total components, posterior bands, data, residuals and sampling source hashes. No refit.",
        checks=dict(closure_max_error_mas=float(np.max(np.abs(sky[0]-sky[-1]))),
                    sky_to_al_max_error_mas=projection_error, transit_model_agreement_mas=1e-10,
                    equal_sky_scales=True, no_titles=True, chronological_model_connection=True),
        geometry=dict(inclination_deg=float(np.degrees(np.arccos(p["cosi"]))),
                      photocentre_semimajor_mas=float(derived(p)["photocenter_mas"]),
                      projected_minor_to_major_approx=abs(p["cosi"])),
        gaia_projection_reference="https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_astrobin/ssec_cu4nss_astrobin_models.html",
        reproduce="JAX_PLATFORMS=cpu .venv-nuts/bin/python plot_slc6_orbit_inset.py")
    (DEST/(STEM+".json")).write_text(json.dumps(receipt, indent=2)+"\n")
    shutil.copy2(__file__, DEST/(STEM+"_source.py"))
    print(json.dumps({"geometry":receipt["geometry"], "checks":receipt["checks"]}, indent=2))


if __name__ == "__main__":
    main()

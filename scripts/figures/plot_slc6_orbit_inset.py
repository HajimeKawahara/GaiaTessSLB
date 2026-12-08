"""Replot the saved SLB6 fit with one-dimensional data in a sky-orbit inset.

No refitting and no change to the original pulse/dip data or posterior bands.
Short AC segments mark the AL measurement loci; their lengths are illustrative.
AL error bars and residuals are anchored to the model's unmeasured AC position.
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
from matplotlib.collections import LineCollection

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


def sky_constraints(ast, data, p, ccd_sky):
    """Preserve each transit's AL residual/error, without inventing AC data.

    For the weighted scan vector v and mean model position r, choose the
    closest point c = r + residual*v/(v.v) on the measurement locus. Every
    c + s*AC is equally allowed by this AL measurement. The small within-
    transit changes of scan direction and orbital position are retained.
    """
    a = data["ast"]
    theta = np.deg2rad(a["theta_deg"])
    vectors = np.column_stack([np.sin(theta), np.cos(theta)])
    rows = []
    for i, time in enumerate(ast["time_btjd"]):
        selected = a["transit_index"] == i
        w = 1/(a["error"][selected]**2+np.exp(2*p["log_astrom_white"]))
        v = np.average(vectors[selected], weights=w, axis=0)
        model = np.average(ccd_sky[selected], weights=w, axis=0)
        norm = np.linalg.norm(v)
        assert norm > .99, "The CCD scan directions within a transit disagree"
        al_direction = v/norm
        residual, error = ast["residual_mas"][i], ast["error_mas"][i]
        center = model+residual*v/norm**2
        error_vector = error*v/norm**2
        np.testing.assert_allclose(residual, ast["observed_orbital_al_mas"][i]-ast["model_orbital_al_mas"][i], atol=1e-12, rtol=0)
        rows.append([time, *model, *v, *center, *al_direction,
                     residual, error, *error_vector])
    values = np.asarray(rows)
    model, v, center = values[:, 1:3], values[:, 3:5], values[:, 5:7]
    al_direction, error_vector = values[:, 7:9], values[:, 11:13]
    ac_direction = np.column_stack([-al_direction[:, 1], al_direction[:, 0]])
    recovered_residual = np.sum((center-model)*v, axis=1)
    recovered_error = np.sum(error_vector*v, axis=1)
    ac_offset = np.sum((center-model)*ac_direction, axis=1)
    np.testing.assert_allclose(recovered_residual, ast["residual_mas"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(recovered_error, ast["error_mas"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(ac_offset, 0, atol=1e-12, rtol=0)
    header = ("time_btjd,model_east_mas,model_north_mas,weighted_scan_east,weighted_scan_north,"
              "locus_anchor_east_mas,locus_anchor_north_mas,al_unit_east,al_unit_north,"
              "al_residual_mas,al_error_mas,error_vector_east_mas,error_vector_north_mas")
    np.savetxt(DEST/(STEM+"_sky_constraints.csv"), values, delimiter=",", header=header, comments="")
    checks = dict(sky_constraint_transits=len(rows),
                  sky_constraint_residual_error_mas=float(np.max(np.abs(recovered_residual-ast["residual_mas"]))),
                  sky_constraint_sigma_error_mas=float(np.max(np.abs(recovered_error-ast["error_mas"]))),
                  unmeasured_ac_offset_mas=float(np.max(np.abs(ac_offset))))
    return model, center, ac_direction, error_vector, checks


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
    model_sky, observed_locus, ac_direction, error_vector, constraint_checks = sky_constraints(ast, data, p, ccd_sky)
    dark, teal, cyan, gray = "#0f172a", "#075985", "#0891b2", "#64748b"
    plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                         "savefig.dpi":180, "figure.facecolor":"white", "pdf.fonttype":42})
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharex="col", layout="constrained",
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
    ax = axes[0, 1]
    ax.errorbar(at, ay, yerr=ae, fmt=".", color=dark, ms=4, lw=.8, label="Gaia transits")
    ab = bands["astrometry_al_mas"]
    ax.vlines(at, ab[0], ab[4], color=cyan, alpha=.25, lw=4)
    ax.vlines(at, ab[1], ab[3], color=cyan, alpha=.55, lw=3)
    prediction, = ax.plot(at, am, color=teal, ls="none", marker="_", ms=4,
                          markeredgewidth=1.1, zorder=4, label="Model at Gaia epochs")
    assert prediction.get_linestyle() == "None"
    ax.set(ylabel="Orbital AL displacement (mas)", ylim=(-.50, 1.50))
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    inset = ax.inset_axes([.05, .55, .58, .43])
    # Torres (2007), Fig. 2: AC measurement loci joined to the corresponding
    # model positions by AL residuals. Add uncapped AL +/-1 sigma bars.
    # The arbitrary AC tick length does not imply an AC uncertainty.
    half_tick_mas = .018
    locus_segments = np.stack([observed_locus-half_tick_mas*ac_direction,
                               observed_locus+half_tick_mas*ac_direction], axis=1)
    sigma_segments = np.stack([observed_locus-error_vector, observed_locus+error_vector], axis=1)
    residual_segments = np.stack([model_sky, observed_locus], axis=1)
    inset.add_collection(LineCollection(residual_segments, colors=gray, linewidths=.45,
                                        linestyles="dotted", alpha=.55, zorder=1))
    inset.add_collection(LineCollection(sigma_segments, colors="#9ca3af", linewidths=.55,
                                        alpha=.8, zorder=2))
    inset.add_collection(LineCollection(locus_segments, colors=dark, linewidths=.65,
                                        alpha=.8, zorder=3))
    inset.plot(sky[:, 0], sky[:, 1], color=teal, lw=.95, zorder=4)
    inset.scatter(model_sky[:, 0], model_sky[:, 1], s=2.2, color=teal, zorder=5)
    inset.plot(0, 0, marker="+", color=".35", ms=4, markeredgewidth=.75, zorder=6)
    sky_limit = max(.4, np.ceil(np.max(np.abs(np.concatenate([locus_segments, sigma_segments])))*1.05/.05)*.05)
    inset.set(xlim=(sky_limit, -sky_limit), ylim=(-sky_limit, sky_limit),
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
    receipt = dict(target="TIC 382044802 / SLB6", representative_draw=original["representative_draw"],
        samples_sha256=analysis["samples_sha256"], source_sha256=sha(__file__),
        input_sha256={str((DEST/f).relative_to(ROOT)):sha(DEST/f) for f in inputs},
        changes=["Remove the connector between AL predictions; model marks remain at the actual Gaia epochs and scan angles.",
                 "Enlarge the equal-scale East/North sky-orbit inset and show all 77 one-dimensional transit constraints, AL errors and residuals."],
        unchanged="Original primary pulse/dip/total components, posterior bands, data, residuals and sampling source hashes. No refit.",
        checks=dict(closure_max_error_mas=float(np.max(np.abs(sky[0]-sky[-1]))),
                    sky_to_al_max_error_mas=projection_error, transit_model_agreement_mas=1e-10,
                    equal_sky_scales=True, no_titles=True, chronological_model_connection=False,
                    **constraint_checks),
        sky_measurements=dict(representation="Short black segments are AC loci of AL measurements, not independent 2D positions. Dotted links are AL O-C residuals; gray bars span +/-1 sigma in AL. The unmeasured AC coordinate is anchored to the model.",
                              construction="With normalized CCD weights, weighted model position r and scan vector v, the locus anchor is r + (observed_AL-model_AL)*v/(v.v); sigma vector is error_AL*v/(v.v).",
                              locus_half_length_mas=half_tick_mas,
                              locus_length_meaning="Illustrative only; the AL likelihood does not constrain position along the AC locus.",
                              uncertainty="Same transit errors as the main AL panel, including white and same-transit jitter; conditional on the representative nuisance subtraction.",
                              omitted_transits=0,
                              references=[dict(paper="Torres 2007, AJ 134, 1916, Figure 2 (HR 6046)", url="https://arxiv.org/pdf/0708.2220#page=3"),
                                          dict(paper="Brandt et al. 2021, htof, Figure 1", url="https://arxiv.org/pdf/2109.06761#page=3")]),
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

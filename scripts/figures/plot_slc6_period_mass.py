"""Add SLB6 to the frozen WD--MS period/mass comparison, without changing it.

The prior figure's selected catalogue and five literature SLBs are preserved.
TIC 382044802 uses the completed primary + epoch RV + epoch astrometry fit.
"""
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from astropy.coordinates import SkyCoord
import astropy.units as u

import scripts.figures.plot_wdms_period_mass as old

ROOT = old.ROOT
BASE = ROOT/"results/compact_pilot_20261207/tic382044802"
OUT = BASE/"period_mass_comparison"
FIT = BASE/"joint_primary_epochs"
NAME = "TIC 382044802"
BLUE = "#1d6690"


def target_point():
    report = old.read_json(FIT/"nuts_gpu_primary_epochs_final_analysis/analysis.json")
    path = FIT/"nuts_gpu_primary_epochs_final_samples.npz"
    assert old.digest(path) == report["samples_sha256"]
    summary = {r["parameter"]:r for r in report["parameters"]}
    derived = {r["parameter"]:r for r in report["derived"]}
    with np.load(path) as archive:
        values = {k:archive[k].ravel() for k in ["period", "m1", "m2", "h", "k"]}
    for k in ["period", "m1", "m2"]:
        q = np.quantile(values[k], [.16, .5, .84])
        np.testing.assert_allclose(q, [summary[k][v] for v in ["p16", "median", "p84"]], atol=1e-12, rtol=0)
    eccentricity = np.hypot(values["h"], values["k"])
    np.testing.assert_allclose(np.median(eccentricity), derived["e"]["median"], atol=1e-12, rtol=0)
    pq = np.quantile(values["period"]*(1-eccentricity)**1.5, [.16, .5, .84])
    row = dict(name=NAME, catalogue_index=None, **{"class":"This work"},
        mwd_msun=summary["m2"]["median"], mms_msun=summary["m1"]["median"],
        period_days=summary["period"]["median"], eccentricity=float(np.median(eccentricity)),
        periastron_equivalent_period_days=float(pq[1]),
        mwd_error_minus=summary["m2"]["median"]-summary["m2"]["p16"],
        mwd_error_plus=summary["m2"]["p84"]-summary["m2"]["median"],
        period_error_minus=summary["period"]["median"]-summary["period"]["p16"],
        period_error_plus=summary["period"]["p84"]-summary["period"]["median"],
        ra_deg=79.35052258836168, dec_deg=-56.552819376998016,
        references="results/compact_pilot_20261207/tic382044802/joint_primary_epochs/nuts_gpu_primary_epochs_final_analysis/analysis.json",
        origin="simultaneous primary + Gaia epoch RV + epoch AL NUTS posterior",
        notes="SLB6; median and 16--84% intervals; conditional CO/thick-H WD model and primary-star priors. Secondary and SED excluded.")
    return row, pq.tolist()


def highlight(ax, point):
    target = point["class"] == "This work"
    edge = old.RED if point["name"] == NAME else BLUE if target else "#202020"
    marker = "p" if point["name"] == "KOI 3278" else "*"
    size = 325 if target else 140 if marker == "p" else 200
    m, p = point["mwd_msun"], point["period_days"]
    color = old.CMAP(old.NORM(point["mms_msun"]))
    lower = point["periastron_equivalent_period_days"]
    if lower is not None:
        ax.plot([m, m], [lower, p], color=".35", lw=.7, alpha=.55, zorder=4)
        ax.scatter(m, lower, marker=marker, s=size, facecolor=color, edgecolor=edge, alpha=.25, lw=.8, zorder=4)
    ax.errorbar(m, p, xerr=[[point["mwd_error_minus"]], [point["mwd_error_plus"]]],
                yerr=[[point["period_error_minus"]], [point["period_error_plus"]]],
                fmt="none", ecolor=edge, elinewidth=1.25, capsize=3, capthick=1, zorder=5)
    ax.scatter(m, p, marker=marker, s=size*1.4, facecolor="white", edgecolor="white", zorder=6)
    ax.scatter(m, p, marker=marker, s=size, facecolor=color, edgecolor=edge,
               linewidths=2 if target else 1.25, zorder=7)


def draw(points, zoom=False):
    fig = plt.figure(figsize=(10.6, 7.1))
    ax = fig.add_axes([.09, .12, .68, .80])
    ax.set_yscale("log")
    ax.set_xlim((.45, 1.17) if zoom else old.XLIM)
    ax.set_ylim((12, 1600) if zoom else old.YLIM)
    ax.set_xlabel(r"Compact object mass ($M_\odot$)", fontsize=15)
    ax.set_ylabel("Orbital period (days)", fontsize=15)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=11)
    ax.grid(axis="y", which="major", color="#eeeeee", linewidth=.6, zorder=0)
    mass = np.linspace(.06, 1.399, 1500)
    if not zoom:
        ax.fill_between(mass, old.rappaport_period(mass)/2.4, old.rappaport_period(mass)*2.4,
                        color="#d8d8d8", alpha=.55, zorder=0)
        ax.plot(mass, old.rappaport_period(mass), color="#333333", lw=1.6, zorder=1)
        ax.plot(mass, old.lin_period(mass), color="#666666", lw=1.5, ls="--", zorder=1)
        for ratio in [2, .5]:
            ax.plot(mass, old.lensing_boundary(mass, ratio), color="#929292", lw=1.1, ls=":", zorder=1)
        ax.text(.99, .20, "Eclipse dominant", color="#777777", fontsize=9, rotation=-31, rotation_mode="anchor")
        ax.text(.88, 7, "Lensing dominant", color="#777777", fontsize=9, rotation=-31, rotation_mode="anchor")
    old.plot_population(ax, points, zoom=zoom)
    lookup = {r["name"]:r for r in points}
    for row in points:
        if row["class"] in ["Self-lensing WD + MS", "This work"]:
            highlight(ax, row)
    labels = {
        "KIC 3835482":("SLB1", (.91, 1500)),
        "KIC 6233093":("SLB2", (.74, 2700)),
        "KIC 12254688":("SLB3", (.76, 260)),
        "KIC 8145411":("SLB4", (.38, 320)),
        "KOI 3278":("KOI-3278", (.41, 43)),
        old.TARGET_NAME:("TIC 272090787\n(SLB5)", (.79, 80)),
        NAME:("TIC 382044802\n(SLB6; this work)", (.94, 48)),
    }
    if zoom:
        labels.update({"KIC 3835482":("SLB1", (.76, 900)),
                       "KIC 6233093":("SLB2", (.49, 1300)),
                       "KIC 12254688":("SLB3", (.74, 330)),
                       "KIC 8145411":("SLB4", (.48, 300)),
                       "KOI 3278":("KOI-3278", (.46, 65)),
                       old.TARGET_NAME:("TIC 272090787\n(SLB5)", (.73, 90)),
                       NAME:("TIC 382044802\n(SLB6; this work)", (.93, 43))})
    elif "IK Peg" in lookup:
        old.label(ax, lookup["IK Peg"], "IK Peg", (1.16, 33))
    for name, (text, xy) in labels.items():
        old.label(ax, lookup[name], text, xy,
                  color=old.RED if name == NAME else BLUE if name == old.TARGET_NAME else "#242424")
    handles = [
        Line2D([], [], marker=".", ls="none", color="#678b86", ms=6, label="Astrometric WD + MS"),
        Line2D([], [], marker="o", ls="none", mfc="#829c8b", mec="#444444", ms=5, label="Other WD + MS"),
        Line2D([], [], marker="^", ls="none", mfc="#829c8b", mec="#444444", ms=6, label="EL CVn / pre-WD"),
        Line2D([], [], marker="*", ls="none", mfc="#829c8b", mec="#202020", ms=11, label="Known SLBs"),
        Line2D([], [], marker="p", ls="none", mfc="#829c8b", mec="#202020", ms=7, label="KOI-3278 (SLB0)"),
        Line2D([], [], marker="*", ls="none", mfc="#829c8b", mec=BLUE, mew=1.6, ms=12, label="TIC 272090787 (SLB5)"),
        Line2D([], [], marker="*", ls="none", mfc="#829c8b", mec=old.RED, mew=1.6, ms=12, label="TIC 382044802 (SLB6)"),
    ]
    if not zoom:
        handles += [Line2D([], [], color="#333333", label="Rappaport et al. 1995"),
                    Line2D([], [], color="#666666", ls="--", label="Lin et al. 2011")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.025, 1.01), frameon=False,
              fontsize=9, handlelength=2, borderaxespad=0, labelspacing=.65)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=old.NORM, cmap=old.CMAP),
                      cax=fig.add_axes([.815, .17, .022, .32]), extend="max")
    cb.set_label(r"Stellar companion mass ($M_\odot$)", fontsize=11, labelpad=8)
    cb.ax.tick_params(labelsize=10)
    assert not ax.get_title() and fig._suptitle is None
    stem = "period_mass_slb_zoom" if zoom else "period_mass_updated"
    for ext in ["pdf", "png"]:
        fig.savefig(OUT/(stem+"."+ext), dpi=220, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "axes.linewidth":.8})
    previous = old.read_json(old.DEFAULT_OUT/"provenance.json")
    for p, h in previous["input_sha256"].items():
        assert old.digest(ROOT/p) == h, p
    path = old.DEFAULT_OUT/"plotted_systems.csv"
    rows = list(csv.DictReader(path.open()))
    numeric = ["mwd_msun", "mms_msun", "period_days", "eccentricity", "periastron_equivalent_period_days",
               "mwd_error_minus", "mwd_error_plus", "period_error_minus", "period_error_plus", "ra_deg", "dec_deg"]
    points = []
    for row in rows:
        r = dict(row)
        for k in numeric:
            r[k] = float(r[k]) if r[k] else None
        r["catalogue_index"] = int(r["catalogue_index"]) if r["catalogue_index"] else None
        points.append(r)
    assert len(points) == previous["plotted_rows_including_target"] == 3452
    legacy_target, _ = old.target_point()
    saved_target = next(r for r in points if r["name"] == old.TARGET_NAME)
    for k in numeric:
        np.testing.assert_allclose(saved_target[k], legacy_target[k], atol=1e-12, rtol=0)
    target, pq = target_point()
    catalogue = old.read_json(old.CACHE/"post_mt_systems.json")
    coordinate = SkyCoord(target["ra_deg"]*u.deg, target["dec_deg"]*u.deg)
    duplicates = []
    for i, r in enumerate(catalogue):
        name = str(r.get("System Name", ""))
        named = any(key in name for key in ["382044802", "4763604543604790272"])
        ra, dec = r.get("RA"), r.get("Dec")
        separation = (coordinate.separation(SkyCoord(float(ra)*u.deg, float(dec)*u.deg)).arcsec
                      if ra is not None and dec is not None else None)
        if named or separation is not None and separation < 3:
            duplicates.append(dict(index=i, name=name, separation_arcsec=separation))
    if duplicates:
        raise RuntimeError("Resolve target duplicates before adding SLB6: "+str(duplicates))
    points.append(target)
    assert len(points) == 3453 and len({r["name"] for r in points}) == 3453
    assert sum(r["class"] == "Self-lensing WD + MS" for r in points) == 5
    for filename, selected in [("plotted_systems.csv", points), ("slb_comparison.csv", [r for r in points if r["class"] in ["This work", "Self-lensing WD + MS"]])]:
        with (OUT/filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(points[0]), lineterminator="\n")
            writer.writeheader(); writer.writerows(selected)
    draw(points)
    draw(points, zoom=True)
    paths = [path, old.DEFAULT_OUT/"provenance.json", ROOT/"scripts/figures/plot_wdms_period_mass.py",
             FIT/"nuts_gpu_primary_epochs_final_samples.npz", FIT/"nuts_gpu_primary_epochs_final_analysis/analysis.json"]
    receipt = dict(target=target, target_periastron_period_q16_q50_q84_days=pq,
        previous_figure_provenance=str((old.DEFAULT_OUT/"provenance.json").relative_to(ROOT)),
        catalogue=previous["catalogue"], original_selection=previous["selection_notes"],
        reference_curves=previous["reference_curves"],
        plotted_rows=len(points), plotted_classes=dict(Counter(r["class"] for r in points)),
        source_sha256=old.digest(Path(__file__)), input_sha256={str(p.relative_to(ROOT)):old.digest(p) for p in paths},
        validation=dict(original_3452_rows_preserved=True, legacy_target_unchanged=True,
                        target_percentiles_match_final_posterior=True, target_catalogue_matches_within_3arcsec=duplicates,
                        unique_names=True, five_literature_slbs_preserved=True, no_titles=True),
        styling="Same background sample, axis ranges, colour scale and reference curves as old_figures/period_mass_updated.pdf. The x axis is labelled Compact object mass and the colour bar Stellar companion mass. TIC 272090787 has a blue outline; TIC 382044802 (SLB6) has a red outline. The zoom axes expand to include SLB6.",
        companion_identity="SLB6 is the adopted self-lensing-binary designation; it does not establish that the companion is a WD. Its plotted mass is conditional on the WD cooling grid used in the current fit. WD-specific reference curves retain that interpretation.",
        intervals="Target mass and period errors are posterior 16--84% intervals; colour uses median primary mass. Conditional on the adopted WD grid and stellar priors.",
        reproduce=".venv-nuts/bin/python plot_slc6_period_mass.py")
    (OUT/"provenance.json").write_text(json.dumps(receipt, indent=2)+"\n")
    shutil.copy2(__file__, OUT/"plot_source.py")
    print(json.dumps({"target":target, "validation":receipt["validation"], "plotted_rows":len(points)}, indent=2))


if __name__ == "__main__":
    main()

"""Render the frozen period--mass comparison with all five Yamaguchi+2024 systems.

Run ``python paper_materials/plot_period_mass.py`` from the analysis checkout. No binary refitting or
live catalogue queries are performed. The original 3456-row table is retained
as an input; four lower-limit systems are added, and J1314+3818 is highlighted
without duplicating it. Styling and reference curves follow the retained
GaiaTessSLB scripts/figures/plot_slc6_period_mass.py and plot_wdms_period_mass.py.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
from astropy.constants import G, M_sun, R_sun, c

ROOT = Path(__file__).resolve().parent
BLUE, RED = "#1d6690", "#bd2c2c"
CMAP, NORM = plt.get_cmap("viridis"), Normalize(0, 2.5, clip=True)
XLIM, YLIM = (0.06, 1.62), (0.04, 4000.0)
NUMERIC = ("mwd_msun", "mms_msun", "period_days", "eccentricity",
           "periastron_equivalent_period_days", "mwd_error_minus",
           "mwd_error_plus", "period_error_minus", "period_error_plus",
           "ra_deg", "dec_deg")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_points(path):
    with path.open() as stream:
        points = list(csv.DictReader(stream))
    for row in points:
        for key in NUMERIC:
            row[key] = float(row[key]) if row[key] else None
        row["catalogue_index"] = int(row["catalogue_index"]) if row["catalogue_index"] else None
    return points


def add_candidates(points, literature):
    original = [dict(row) for row in points]
    lookup = {row["name"]: row for row in points}
    assert len(points) == len(lookup) == 3456
    assert len(literature["systems"]) == 5
    assert sum(row["mass_constraint"] == "lower_limit" for row in literature["systems"]) == 4
    for entry in literature["systems"]:
        name = entry["name"]
        if name in lookup:
            assert name == "J1314+3818"
            for key in ("period_days", "eccentricity", "mwd_msun", "mms_msun"):
                assert lookup[name][key] == entry[key], (name, key)
            continue
        assert entry["mass_constraint"] == "lower_limit"
        point = dict.fromkeys(points[0])
        point.update(name=name, **{"class": "Spectroscopic WD + MS"},
                     period_days=entry["period_days"], eccentricity=entry["eccentricity"],
                     mwd_msun=entry["mwd_msun"], mms_msun=entry["mms_msun"],
                     mwd_error_minus=entry["mwd_sigma_msun"],
                     mwd_error_plus=entry["mwd_sigma_msun"],
                     period_error_minus=entry["period_sigma_days"],
                     period_error_plus=entry["period_sigma_days"],
                     references=literature["doi"], origin="Yamaguchi et al. 2024, Tables 3--5",
                     notes="WD candidate; RV mass lower limit at sin(i)=1, not a measured mass.")
        point["periastron_equivalent_period_days"] = entry["period_days"] * (1-entry["eccentricity"])**1.5
        points.append(point)
    assert points[:len(original)] == original
    assert len(points) == len({row["name"] for row in points}) == 3460
    return points


def reference_curves(ax):
    mass = np.linspace(.06, 1.399, 1500)
    rappaport = 1.3e5 * mass**6.25 / (1 + 4 * mass**4)**1.5
    lin = 4.6e6 * mass**9 / (1 + 25 * mass**3.5 + 29 * mass**6)**1.5
    ax.fill_between(mass, rappaport/2.4, rappaport*2.4, color="#d8d8d8", alpha=.55, zorder=0)
    ax.plot(mass, rappaport, color="#333333", lw=1.6, zorder=1)
    ax.plot(mass, lin, color="#666666", lw=1.5, ls="--", zorder=1)
    rwd = .01125 * np.sqrt((mass/1.454)**(-2/3) - (mass/1.454)**(2/3)) * R_sun.value
    for ratio in (2, .5):
        separation = ratio * c.value**2 * rwd**2 / (8 * G.value * mass * M_sun.value)
        period = 2*np.pi*np.sqrt(separation**3 / (G.value*(1+mass)*M_sun.value))/86400
        ax.plot(mass, period, color="#929292", lw=1.1, ls=":", zorder=1)
    ax.text(.92, .058, "Eclipse dominant", color="#777777", fontsize=9, ha="center", va="center")
    ax.text(1.35, 4, "Lensing dominant", color="#777777", fontsize=9, ha="center", va="center")


def population(ax, points, candidates):
    background = [p for p in points if p["name"] not in candidates]
    ast = [p for p in background if p["class"] == "Astrometric WD + MS"]
    other = [p for p in background if p["class"] not in ("Astrometric WD + MS", "Self-lensing WD + MS", "This work")]
    elcvn = [p for p in other if p["class"] == "EL CVn" or "EL CVn" in p["notes"]]
    wdms = [p for p in other if p not in elcvn]
    for group, marker, size, alpha, edge in (
        (ast, ".", 13, .23, "none"), (elcvn, "^", 35, .85, "#444444"),
        (wdms, "o", 25, .75, "#444444"),
    ):
        ax.scatter([p["mwd_msun"] for p in group], [p["period_days"] for p in group],
                   c=[p["mms_msun"] for p in group], cmap=CMAP, norm=NORM,
                   marker=marker, s=size, alpha=alpha, edgecolors=edge,
                   linewidths=.35, zorder=2, rasterized=True)


def highlight_slb(ax, point):
    target = point["class"] == "This work"
    edge = RED if point["name"] == "TIC 382044802" else BLUE if target else "#202020"
    marker = "p" if point["name"] == "KOI 3278" else "*"
    size = 325 if target else 140 if marker == "p" else 200
    mass, period = point["mwd_msun"], point["period_days"]
    color = CMAP(NORM(point["mms_msun"]))
    ax.errorbar(mass, period, xerr=[[point["mwd_error_minus"]], [point["mwd_error_plus"]]],
                yerr=[[point["period_error_minus"]], [point["period_error_plus"]]],
                fmt="none", ecolor=edge, elinewidth=1.25, capsize=3, capthick=1, zorder=5)
    ax.scatter(mass, period, marker=marker, s=size*1.4, facecolor="white", edgecolor="white", zorder=6)
    ax.scatter(mass, period, marker=marker, s=size, facecolor=color, edgecolor=edge,
               linewidths=2 if target else 1.25, zorder=7)


def highlight_candidates(ax, candidates):
    arrows = 0
    for point in candidates.values():
        mass, period, sigma = point["mwd_msun"], point["period_days"], point["mwd_sigma_msun"]
        ax.errorbar(mass, period, xerr=sigma, fmt="none", ecolor="#444444",
                    elinewidth=.6, capsize=2, capthick=.6, alpha=.85, zorder=2)
        ax.scatter(mass, period, marker="D", s=35, facecolor=CMAP(NORM(point["mms_msun"])),
                   edgecolor="#444444", linewidths=.35, alpha=.85, zorder=3)
        if point["mass_constraint"] == "lower_limit":
            end = mass + sigma + .09
            assert end < XLIM[1]
            ax.annotate("", xy=(end, period), xytext=(mass+sigma+.008, period),
                        arrowprops=dict(arrowstyle="->", lw=.7, color="#444444", alpha=.85), zorder=2)
            arrows += 1
    assert arrows == 4


def draw(points, candidates, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": .8})
    fig = plt.figure(figsize=(10.6, 7.1))
    ax = fig.add_axes([.09, .12, .68, .80])
    ax.set(yscale="log", xlim=XLIM, ylim=YLIM)
    ax.set_xlabel(r"White dwarf mass ($M_\odot$)", fontsize=15)
    ax.set_ylabel("Orbital period (days)", fontsize=15)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=11)
    ax.grid(axis="y", which="major", color="#eeeeee", linewidth=.6, zorder=0)
    reference_curves(ax)
    population(ax, points, candidates)
    highlight_candidates(ax, candidates)
    lookup = {p["name"]: p for p in points}
    for point in points:
        if point["class"] in ("Self-lensing WD + MS", "This work"):
            highlight_slb(ax, point)
    labels = {
        "KIC 3835482": ("SLB1", (.91, 1500)),
        "KIC 6233093": ("SLB2", (.74, 2700)),
        "KIC 12254688": ("SLB3", (.76, 260)),
        "KIC 8145411": ("SLB4", (.38, 320)),
        "KOI 3278": ("KOI-3278", (.41, 43)),
        "TIC 272090787": ("TIC 272090787\n(SLB5)", (.79, 80)),
        "TIC 382044802": ("TIC 382044802\n(SLB6)", (.94, 48)),
        "IK Peg": ("IK Peg", (1.16, 33)),
    }
    for name, (text, position) in labels.items():
        point = lookup[name]
        color = RED if name == "TIC 382044802" else BLUE if name == "TIC 272090787" else "#242424"
        ax.annotate(text, xy=(point["mwd_msun"], point["period_days"]), xytext=position,
                    color=color, fontsize=10, ha="left", va="center", zorder=9,
                    fontweight="bold" if point["class"] == "This work" else "normal",
                    arrowprops=dict(arrowstyle="-", lw=.7, color=color, shrinkA=3, shrinkB=8),
                    path_effects=[pe.withStroke(linewidth=3, foreground="white", alpha=.95)])
    handles = [
        Line2D([], [], marker=".", ls="none", color="#678b86", ms=6, label="Astrometric WD + MS"),
        Line2D([], [], marker="o", ls="none", mfc="#829c8b", mec="#444444", ms=5, label="Other WD + MS"),
        Line2D([], [], marker="^", ls="none", mfc="#829c8b", mec="#444444", ms=6, label="EL CVn / pre-WD"),
        Line2D([], [], marker="D", ls="none", mfc="#829c8b", mec="#444444", mew=.35, ms=6, alpha=.85, label="Yamaguchi et al. 2024"),
        Line2D([], [], marker=r"$\rightarrow$", ls="none", color="#444444", ms=12, alpha=.85, label="WD mass lower limit"),
        Line2D([], [], marker="*", ls="none", mfc="#829c8b", mec="#202020", ms=11, label="Known SLBs"),
        Line2D([], [], marker="p", ls="none", mfc="#829c8b", mec="#202020", ms=7, label="KOI-3278 (SLB0)"),
        Line2D([], [], marker="*", ls="none", mfc="#829c8b", mec=BLUE, mew=1.6, ms=12, label="TIC 272090787 (SLB5)"),
        Line2D([], [], marker="*", ls="none", mfc="#829c8b", mec=RED, mew=1.6, ms=12, label="TIC 382044802 (SLB6)"),
        Line2D([], [], color="#333333", label="Rappaport et al. 1995"),
        Line2D([], [], color="#666666", ls="--", label="Lin et al. 2011"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.025, 1.01), frameon=False,
              fontsize=9, handlelength=2, borderaxespad=0, labelspacing=.65)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP),
                      cax=fig.add_axes([.815, .17, .022, .27]), extend="max")
    cb.set_label(r"Stellar companion mass ($M_\odot$)", fontsize=11, labelpad=8)
    cb.ax.tick_params(labelsize=10)
    for ext in ("pdf", "png"):
        fig.savefig(out/f"period_mass_updated.{ext}", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=ROOT/"generated")
    args = parser.parse_args()
    out = args.outdir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    baseline = ROOT/"old_figures/period_mass_plotted_systems.csv"
    literature_path = ROOT/"old_figures/yamaguchi2024_ultramassive.json"
    literature = json.loads(literature_path.read_text())
    candidates = {row["name"]: row for row in literature["systems"]}
    points = add_candidates(load_points(baseline), literature)
    draw(points, candidates, out)
    auxiliary = ROOT/"old_figures" if out == ROOT/"figures" else out
    preview = auxiliary/"period_mass_with_ultramassive.png"
    (out/"period_mass_updated.png").replace(preview)
    csv_path = auxiliary/"period_mass_with_ultramassive.csv"
    with csv_path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*points[0], "mass_constraint"], lineterminator="\n")
        writer.writeheader()
        for row in points:
            writer.writerow({**row, "mass_constraint": candidates.get(row["name"], {}).get("mass_constraint", "")})
    receipt = dict(figure_label="fig:slb6-period-mass", reference=literature,
                   input_sha256={str(p.relative_to(ROOT)): sha(p) for p in (baseline, literature_path)},
                   renderer_sha256=sha(Path(__file__)),
                   checks=dict(baseline_3456_rows_unchanged=True, unique_systems=3460,
                               yamaguchi_systems=5, measured_masses=1, rightward_lower_limit_arrows=4,
                               existing_j1314_not_duplicated=True, all_arrow_tips_inside_axes=True),
                   axis_limits=dict(mwd_msun=XLIM, period_days=YLIM),
                   arrow_note="Arrow lengths are graphical only; bars describe uncertainty in the measured mass or minimum mass.",
                   outputs_sha256={"figures/period_mass_updated.pdf": sha(out/"period_mass_updated.pdf"),
                                   preview.name: sha(preview),
                                   csv_path.name: sha(csv_path)})
    (auxiliary/"period_mass_ultramassive_provenance.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt["checks"]))


if __name__ == "__main__":
    main()

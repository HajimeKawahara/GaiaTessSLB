#!/usr/bin/env python3
"""Update Kawahara et al. (2018), Fig. 8 from a pinned living catalogue.

Run from any directory: python /path/to/plot_wdms_period_mass.py
Only reads cached data; no network access or fitting. Outputs PDF/PNG, CSV,
an audit JSON, and an English caption alongside the target analysis products.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from astropy.constants import G, M_sun, R_sun, c
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/raw/wdms_period_mass_20261207"
FIT = ROOT / "results/full_sample/candidate_272090787/joint_model"
POSTERIOR = ROOT / "mceg/evidence/20261207/conditional_posterior.json"
DEFAULT_OUT = ROOT / "results/full_sample/candidate_272090787/period_mass_comparison"
TARGET_GAIA = "Gaia DR3 5213080743808714112"
TARGET_NAME = "TIC 272090787"
XLIM = (0.06, 1.4)
YLIM = (0.04, 4000.0)
NORM = Normalize(0, 2.5, clip=True)
CMAP = plt.get_cmap("viridis")
RED = "#bd2c2c"


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def triplet(row, key):
    value = row.get(key)
    return value if isinstance(value, list) and len(value) == 3 else [None] * 3


def value(row, key):
    return triplet(row, key)[1]


def refs(row):
    ref = row.get("Reference") or []
    return [ref] if isinstance(ref, str) else ref


def exclusion_reason(row):
    """Select non-accreting, stellar-companion WD/pre-WD systems in the view.

    Preserve catalogue classifications; these heterogeneous samples do not
    constitute a uniformly confirmed or complete detached-binary census.
    """
    if {row.get("evol_type_1"), row.get("evol_type_2")} != {"WD", "MS"}:
        return "not_catalogued_WD_MS"
    wd = 1 if row["evol_type_1"] == "WD" else 2
    ms = 3 - wd
    period, mwd, mms = (value(row, k) for k in ("Period", f"M{wd}", f"M{ms}"))
    flags = row.get("quality_flags") or []
    notes = row.get("Notes") or ""
    if re.search(r"Flags:.*\b(?:CV|MT)\b", notes):
        return "flagged_ongoing_mass_transfer"
    if row.get(f"obs_type_{ms}") == "BD" or (mms is not None and mms < 0.075):
        return "substellar_companion"
    if any(f in flags for f in (f"assumed_M{wd}", "assumed_q", f"min_M{wd}")) or "Assumed WD mass" in notes:
        return "assumed_or_minimum_WD_mass"
    if any(x is None or not np.isfinite(x) or x <= 0 for x in (period, mwd, mms)):
        return "missing_or_invalid_period_or_component_mass"
    if not (XLIM[0] <= mwd <= XLIM[1] and YLIM[0] <= period <= YLIM[1]):
        return "outside_displayed_axes"
    return None


def to_point(row, index, updated=False):
    wd = 1 if row["evol_type_1"] == "WD" else 2
    ms = 3 - wd
    p, e = value(row, "Period"), value(row, "Eccentricity")
    known_slb = row["system_class"] == "Self-lensing WD + MS"
    # Kruckow-derived records sometimes store absolute bounds in error slots,
    # despite the common schema. Background points use central values ONLY.
    # Error bars are drawn/exported only for the five verified SLB solutions.
    me = triplet(row, f"M{wd}") if known_slb else [None, None, None]
    perr = triplet(row, "Period") if known_slb else [None, None, None]
    return {
        "name": row["System Name"], "catalogue_index": index,
        "class": row["system_class"], "mwd_msun": value(row, f"M{wd}"),
        "mms_msun": value(row, f"M{ms}"), "period_days": p,
        "eccentricity": e,
        "periastron_equivalent_period_days": p * (1 - e) ** 1.5 if e is not None and 0 <= e < 1 else None,
        "mwd_error_minus": me[0], "mwd_error_plus": me[2],
        "period_error_minus": perr[0], "period_error_plus": perr[2],
        "ra_deg": row.get("RA"), "dec_deg": row.get("Dec"),
        "references": ";".join(refs(row)),
        "origin": "literature replacement" if updated else "van Son catalogue",
        "notes": row.get("Notes") or "",
    }


def target_point():
    fit = read_json(POSTERIOR)["parameters"]
    with np.load(FIT / "nuts_gpu_samples.npz") as draws:
        period = draws["period"].ravel()
        eccentricity = np.hypot(draws["h"].ravel(), draws["k"].ravel())
        periastron_period = period * (1 - eccentricity) ** 1.5
        for name in ("period", "m1", "m2"):
            assert np.isclose(np.median(draws[name]), fit[name]["median"], atol=1e-10, rtol=0)
    assert np.isclose(np.median(eccentricity), fit["eccentricity"]["median"], atol=1e-10)
    q = np.quantile(periastron_period, [0.16, 0.5, 0.84])
    return {
        "name": TARGET_NAME, "catalogue_index": None, "class": "This work",
        "mwd_msun": fit["m2"]["median"], "mms_msun": fit["m1"]["median"],
        "period_days": fit["period"]["median"], "eccentricity": fit["eccentricity"]["median"],
        "periastron_equivalent_period_days": float(q[1]),
        "mwd_error_minus": fit["m2"]["median"] - fit["m2"]["q16"],
        "mwd_error_plus": fit["m2"]["q84"] - fit["m2"]["median"],
        "period_error_minus": fit["period"]["median"] - fit["period"]["q16"],
        "period_error_plus": fit["period"]["q84"] - fit["period"]["median"],
        "ra_deg": 115.74719130978, "dec_deg": -77.1886348245,
        "references": str(POSTERIOR.relative_to(ROOT)), "origin": "joint NUTS posterior",
        "notes": "16th/50th/84th percentiles; finite-temperature CO thick-H WD model. Same object as Gaia DR3 5213080743808714112, replaced rather than duplicated.",
    }, q.tolist()


def rappaport_period(m):
    """Rappaport+1995 approximation also printed in van Kerkwijk+2010 Eq.5."""
    return 1.3e5 * m**6.25 / (1 + 4 * m**4)**1.5


def lin_period(m):
    """Lin+2011 Eq.1; mass in solar units, period in days."""
    return 4.6e6 * m**9 / (1 + 25 * m**3.5 + 29 * m**6)**1.5


def lensing_boundary(m, pulse_to_eclipse):
    """Circular orbit; 2 RE^2 / RWD^2 = ratio; 1 solar-mass primary.

    Nauenberg radius as printed in Kawahara+2018 Appendix C. This reference
    curve is independent of the finite-temperature model of the new fit.
    """
    rwd = 0.01125 * np.sqrt((m / 1.454)**(-2/3) - (m / 1.454)**(2/3)) * R_sun.value
    separation = pulse_to_eclipse * c.value**2 * rwd**2 / (8 * G.value * m * M_sun.value)
    return 2 * np.pi * np.sqrt(separation**3 / (G.value * (1 + m) * M_sun.value)) / 86400


def plot_population(ax, points, zoom=False):
    ast = [r for r in points if r["class"] == "Astrometric WD + MS"]
    other = [r for r in points if r["class"] not in ("Astrometric WD + MS", "Self-lensing WD + MS", "This work")]
    for group, marker, size, alpha, edge in (
        (ast, ".", 13 if not zoom else 17, 0.23, "none"),
        ([r for r in other if r["class"] == "EL CVn" or "EL CVn" in r["notes"]], "^", 35, 0.85, "#444444"),
        ([r for r in other if r["class"] != "EL CVn" and "EL CVn" not in r["notes"]], "o", 25, 0.75, "#444444"),
    ):
        if group:
            ax.scatter([r["mwd_msun"] for r in group], [r["period_days"] for r in group],
                       c=[r["mms_msun"] for r in group], cmap=CMAP, norm=NORM,
                       marker=marker, s=size, alpha=alpha, edgecolors=edge,
                       linewidths=0.35, zorder=2, rasterized=True)


def highlight(ax, point):
    is_target = point["class"] == "This work"
    marker = "p" if point["name"] == "KOI 3278" else "*"
    size = 325 if is_target else (140 if marker == "p" else 200)
    m, p = point["mwd_msun"], point["period_days"]
    color = CMAP(NORM(point["mms_msun"]))
    lower = point["periastron_equivalent_period_days"]
    if lower is not None:
        ax.plot([m, m], [lower, p], color="#595959", lw=0.7, alpha=0.55, zorder=4)
        ax.scatter([m], [lower], marker=marker, s=size, facecolor=color,
                   edgecolor=RED if is_target else "#333333", alpha=0.25, lw=0.8, zorder=4)
    ax.errorbar(m, p, xerr=np.array([[point["mwd_error_minus"]], [point["mwd_error_plus"]]]),
                yerr=np.array([[point["period_error_minus"]], [point["period_error_plus"]]]),
                fmt="none", ecolor=RED if is_target else "#333333", elinewidth=1.25,
                capsize=3, capthick=1, zorder=5)
    ax.scatter([m], [p], marker=marker, s=size * 1.4, facecolor="white", edgecolor="white", zorder=6)
    ax.scatter([m], [p], marker=marker, s=size, facecolor=color,
               edgecolor=RED if is_target else "#202020", linewidths=2 if is_target else 1.25, zorder=7)


def label(ax, point, text, pos, color="#242424", ha="left", fontsize=10):
    ax.annotate(text, xy=(point["mwd_msun"], point["period_days"]), xytext=pos,
                color=color, fontsize=fontsize, ha=ha, va="center", zorder=9,
                fontweight="bold" if point["class"] == "This work" else "normal",
                arrowprops={"arrowstyle": "-", "lw": 0.7, "color": color, "shrinkA": 3, "shrinkB": 8},
                path_effects=[pe.withStroke(linewidth=3, foreground="white", alpha=0.95)])


def make_figure(points, out, zoom=False):
    fig = plt.figure(figsize=(10.6, 7.1))
    ax = fig.add_axes([0.09, 0.12, 0.68, 0.80])
    ax.set_yscale("log")
    ax.set_xlim((0.46, 0.81) if zoom else XLIM)
    ax.set_ylim((45, 1600) if zoom else YLIM)
    ax.set_xlabel(r"White dwarf mass ($M_\odot$)", fontsize=15)
    ax.set_ylabel("Orbital period (days)", fontsize=15)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=11)
    ax.grid(axis="y", which="major", color="#eeeeee", linewidth=0.6, zorder=0)
    mass = np.linspace(0.06, 1.399, 1500)
    if not zoom:
        ax.fill_between(mass, rappaport_period(mass) / 2.4, rappaport_period(mass) * 2.4,
                        color="#d8d8d8", alpha=0.55, zorder=0)
        ax.plot(mass, rappaport_period(mass), color="#333333", lw=1.6, zorder=1)
        ax.plot(mass, lin_period(mass), color="#666666", lw=1.5, ls="--", zorder=1)
        for ratio in (2, 0.5):
            ax.plot(mass, lensing_boundary(mass, ratio), color="#929292", lw=1.1, ls=":", zorder=1)
        ax.text(0.99, 0.20, "Eclipse dominant", color="#777777", fontsize=9, rotation=-31,
                rotation_mode="anchor")
        ax.text(0.88, 7.0, "Lensing dominant", color="#777777", fontsize=9, rotation=-31,
                rotation_mode="anchor")
    plot_population(ax, points, zoom=zoom)
    lookup = {r["name"]: r for r in points}
    slbs = [r for r in points if r["class"] in ("Self-lensing WD + MS", "This work")]
    for point in slbs:
        highlight(ax, point)
    if zoom:
        positions = {
            "KIC 3835482": ("SLB1 / KIC 3835482", (0.66, 1000)),
            "KIC 6233093": ("SLB2 / KIC 6233093", (0.49, 1300)),
            "KIC 12254688": ("SLB3 / KIC 12254688", (0.59, 270)),
            "KIC 8145411": ("SLB4 / KIC 8145411", (0.465, 230)),
            "KOI 3278": ("SLB0 / KOI-3278", (0.47, 61)),
            TARGET_NAME: (TARGET_NAME + "\n(this work)", (0.685, 95)),
        }
    else:
        positions = {
            "KIC 3835482": ("SLB1", (0.91, 1500)),
            "KIC 6233093": ("SLB2", (0.74, 2700)),
            "KIC 12254688": ("SLB3", (0.76, 260)),
            "KIC 8145411": ("SLB4", (0.38, 320)),
            "KOI 3278": ("KOI-3278", (0.41, 43)),
            TARGET_NAME: (TARGET_NAME + "\n(this work)", (0.79, 80)),
        }
        if "IK Peg" in lookup:
            label(ax, lookup["IK Peg"], "IK Peg", (1.10, 38))
    for name, (text, pos) in positions.items():
        label(ax, lookup[name], text, pos, color=RED if name == TARGET_NAME else "#242424")
    handles = [
        Line2D([], [], marker=".", ls="none", color="#678b86", ms=6, label="Astrometric WD + MS"),
        Line2D([], [], marker="o", ls="none", mfc="#829c8b", mec="#444444", ms=5, label="Other WD + MS"),
        Line2D([], [], marker="^", ls="none", mfc="#829c8b", mec="#444444", ms=6, label="EL CVn / pre-WD"),
        Line2D([], [], marker="*", ls="none", mfc="#829c8b", mec="#202020", ms=11, label="Known SLBs"),
        Line2D([], [], marker="p", ls="none", mfc="#829c8b", mec="#202020", ms=7, label="KOI-3278 (SLB0)"),
        Line2D([], [], marker="*", ls="none", mfc="#829c8b", mec=RED, mew=1.6, ms=12, label="TIC 272090787"),
    ]
    if not zoom:
        handles += [Line2D([], [], color="#333333", label="Rappaport et al. 1995"),
                    Line2D([], [], color="#666666", ls="--", label="Lin et al. 2011")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.025, 1.01),
              frameon=False, fontsize=9, handlelength=2.0, borderaxespad=0, labelspacing=0.65)
    cax = fig.add_axes([0.815, 0.17, 0.022, 0.34])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, extend="max")
    cb.set_label(r"Stellar companion mass ($M_\odot$)", fontsize=11, labelpad=8)
    cb.ax.tick_params(labelsize=10)
    stem = "period_mass_slb_zoom" if zoom else "period_mass_updated"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=220, facecolor="white", metadata={"Creator": "scripts/figures/plot_wdms_period_mass.py"} if ext == "pdf" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.outdir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": 0.8})
    catalogue_path = CACHE / "post_mt_systems.json"
    receipt = read_json(CACHE / "post_mt_systems.json.request.json")
    assert digest(catalogue_path) == receipt["sha256"], "Cached catalogue changed since download."
    catalogue = read_json(catalogue_path)
    updates = read_json(CACHE / "slb_literature_updates.json")
    points, excluded, replaced, target_original = [], [], [], None
    for index, original in enumerate(catalogue):
        row = copy.deepcopy(original)
        name = row["System Name"]
        updated = isinstance(name, str) and name in updates["updates"]
        if updated:
            replacement = updates["updates"][name]
            replaced.append({"name": name, "old": original, "new_parameters": replacement})
            for key in ("Period", "M1", "M2", "Eccentricity", "Reference"):
                row[key] = replacement[key]
        reason = exclusion_reason(row)
        if name == TARGET_GAIA:
            assert target_original is None
            target_original = original
            reason = "replaced_by_this_work_joint_posterior"
        if reason:
            excluded.append({"catalogue_index": index, "name": name, "class": row["system_class"], "reason": reason})
        else:
            points.append(to_point(row, index, updated))
    assert target_original is not None, "Expected target identity was not found in the catalogue."
    target, periastron_quantiles = target_point()
    points.append(target)
    assert len({str(r["name"]) for r in points}) == len(points), "Duplicate catalogue identifier."
    assert len([r for r in points if r["class"] == "Self-lensing WD + MS"]) == 5
    assert len(replaced) == 5
    slbs = [r for r in points if r["class"] in ("Self-lensing WD + MS", "This work")]
    for filename, rows in (("plotted_systems.csv", points), ("excluded_catalogue_rows.csv", excluded),
                           ("slb_comparison.csv", slbs)):
        with (out / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    audit = {
        "catalogue": receipt,
        "catalogue_paper": "https://arxiv.org/abs/2605.31290",
        "catalogue_website": "https://binary-observations.github.io/post_mt_catalog/",
        "original_figure": "https://arxiv.org/abs/1801.07874 (Figure 8)",
        "catalogue_rows": len(catalogue), "plotted_rows_including_target": len(points),
        "plotted_classes": dict(Counter(r["class"] for r in points)),
        "exclusion_counts": dict(Counter(r["reason"] for r in excluded)),
        "target": target, "target_catalogue_entry_replaced": target_original,
        "target_periastron_period_q16_q50_q84_days": periastron_quantiles,
        "literature_replacements": replaced, "retained_literature": updates["retained_literature"],
        "axes": {"mwd_msun": XLIM, "period_days": YLIM, "stellar_mass_color_limits_msun": [0, 2.5]},
        "color_scale_overflow_count": sum(r["mms_msun"] > 2.5 for r in points),
        "error_bars": "Only verified SLB mass/period uncertainties are drawn; target uses posterior 16th and 84th percentiles. Background catalogue uncertainty slots are not used (some legacy records have bounds instead of errors).",
        "selection_notes": [
            "Catalogue evolutionary types must be MS and WD, with positive component masses and period.",
            "Exclude BD labels, companion masses below 0.075 Msun, CV/MT flags, assumed or minimum-only WD masses and assumed mass ratios.",
            "Keep EL CVn/pre-WDs separately marked, following the spirit of the original figure.",
            "Keep catalogue MS labels; some companions (including SLB1-3) may be mildly evolved. No new evolutionary classification is inferred.",
            "Astrometric systems include catalogue candidates; this is not a homogeneous confirmed, complete or volume-limited sample.",
            "Target and five known SLBs were checked for duplicate entries within 3 arcsec; one catalogue record each.",
            "The seven out-of-frame entries have catalogue central WD masses above 1.4 Msun; retained in the exclusion audit, not plotted as ordinary WDs."
        ],
        "reference_curves": {
            "Rappaport1995": "P/day = 1.3e5 m^6.25 / (1+4m^4)^1.5; shaded multiplicative period range 1/2.4 to 2.4; approximate low-mass extrapolation as in the original diagram.",
            "Rappaport_formula_source": "https://doi.org/10.1088/0004-637X/715/1/51 (van Kerkwijk et al. 2010, Eq. 5)",
            "Lin2011": "P/day = 4.6e6 m^9 / (1+25m^3.5+29m^6)^1.5",
            "Lin_formula_source": "https://doi.org/10.1088/0004-637X/732/2/70 (Eq. 1)",
            "lensing": "Nauenberg zero-T Rwd=0.01125 sqrt[(m/1.454)^(-2/3)-(m/1.454)^(2/3)] Rsun. Circular Mstar=1 Msun orbit; pulse/eclipse = 8 G Mwd a/(c^2 Rwd^2), boundaries at 2 and 1/2. Reference curves, not detection-completeness contours or the finite-T model used for this fit.",
            "periastron_symbols": "Faint SLB symbols show P(1-e)^1.5. Literature values transform the tabulated central P and e; target uses the median of the transformed posterior draws."
        },
        "reproduce": "python plot_wdms_period_mass.py",
        "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (catalogue_path, CACHE / "slb_literature_updates.json", POSTERIOR, FIT / "nuts_gpu_samples.npz")},
        "software": {"numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }
    (out / "provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    (out / "caption.txt").write_text(
        "Updated version of the period–white-dwarf-mass diagram in Figure 8 of Kawahara et al. (2018). "
        "The background sample is selected from the van Son et al. (2026) living catalogue, commit e408acb (retrieved 2026-12-07). "
        "It includes astrometric WD–MS candidates (small translucent dots), other catalogue WD–MS systems (circles), and EL CVn/pre-WD systems (triangles). "
        "Systems flagged as currently accreting, substellar companions, assumed or minimum-only WD masses, missing component masses, and objects outside the displayed axes are omitted; provenance.json records the selection. "
        "Colour indicates stellar companion mass; values above 2.5 solar masses saturate the scale. "
        "Stars mark self-lensing binaries; KOI-3278 (SLB0) is a pentagon. SLB1, SLB2 and SLB3 are KIC 3835482, KIC 6233093 and KIC 12254688, respectively, with revised parameters from Masuda et al. (2020, Table 1). "
        "SLB4 is KIC 8145411, retaining the triple-aware WD mass and orbit of Yamaguchi et al. (2024), already present in the catalogue; its colour uses the inner companion (their star 2, 0.96 solar masses), correcting the catalogue's use of the tertiary mass. KOI-3278 uses the joint-model Brewer solution of Yahalomi et al. (2019, Table 6). "
        "The red-outlined star is TIC 272090787, using the saved TESS + Gaia RV + Gaia catalogue-orbit joint NUTS solution; its astrometric-catalogue entry is replaced, not plotted twice. "
        "Its WD mass is 0.6373 (+0.0466/-0.0447) solar masses, period 79.603392 (+0.000237/-0.000239) days, and primary mass 1.0778 (+0.1441/-0.1307) solar masses. "
        "Only SLB error bars are shown, using the quoted literature intervals or 16th–84th posterior percentiles for this work. "
        "Faint SLB symbols show the equivalent periods at periastron, P(1-e)^(3/2). "
        "The solid curve and shaded band show the Rappaport et al. (1995) stable-transfer relation and a factor-of-2.4 range in period; the dashed curve gives the Lin et al. (2011) relation. "
        "Dotted curves compare gravitational brightening and geometric occultation at ratios 2 and 1/2, assuming a circular orbit, a one-solar-mass primary and the zero-temperature Nauenberg mass–radius relation. "
        "These are reference curves rather than completeness boundaries. The supplementary zoom shows the same catalogue and SLB values.\n"
    )
    make_figure(points, out)
    make_figure(points, out, zoom=True)
    print(json.dumps({"outdir": str(out), "n_plotted": len(points), "classes": audit["plotted_classes"], "target": target, "exclusions": audit["exclusion_counts"]}, indent=2))


if __name__ == "__main__":
    main()

"""Four figure plates for the three-page TIC 63082902 analysis."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np
from astropy.visualization import ImageNormalize, AsinhStretch

from . import WORK, SECTORS
from .common import read

STEM = "tic63082902_"
INK, BLUE, ORANGE = "#111f38", "#005d98", "#d76906"
VIOLET, SLATE, PALE = "#90408f", "#627590", "#c7d6e4"
COLORS = dict(zip(SECTORS, ["#007ac3", "#ec9900", "#009975", "#e05e02", "#b85798"]))


def style(size, labelsize, ticksize):
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": size,
            "axes.labelsize": labelsize,
            "axes.titlesize": labelsize,
            "axes.titlepad": 6,
            "xtick.labelsize": ticksize,
            "ytick.labelsize": ticksize,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#102136",
            "axes.linewidth": 0.92,
            "axes.labelpad": 3,
            "legend.frameon": False,
            "axes.grid": False,
            "savefig.bbox": None,
            "savefig.facecolor": "white",
        }
    )


def save(fig, root, filename):
    fig.canvas.draw()
    # Fail before exporting any plate with text cut off by a page edge.
    for tx in fig.findobj(plt.Text):
        if tx.get_visible() and tx.get_text() and not tx.get_clip_on():
            box = tx.get_window_extent()
            assert (
                box.x0 >= -1
                and box.x1 <= fig.bbox.x1 + 1
                and box.y0 >= -1
                and box.y1 <= fig.bbox.y1 + 1
            ), (filename, tx.get_text(), box)
    file = root / (STEM + filename)
    fig.savefig(
        file.with_suffix(".pdf"),
        dpi=210,
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(file.with_suffix(".png"), dpi=170)
    plt.close(fig)


def read_csv(root, name):
    return np.genfromtxt(root / (name + ".csv"), names=True, delimiter=",")


def positions(root):
    style(11.5, 12, 11)
    fig = plt.figure(figsize=(13.30, 4.89))
    with (root / "positions.csv").open() as f:
        rows = list(csv.DictReader(f))
    avg = read(root / "orbit.json")["positions"]["mean"]
    with np.load(WORK / "pixels/field.npz") as field:
        img = field["img"]
        np.testing.assert_allclose(field["axis"], np.arange(-155, 156))
    with np.load(WORK / "pixels/differences.npz") as sims:
        trials = {r["tag"]: sims[r["tag"] + "_mocks"][:, 1:3] for r in rows}
    ghost = [patheffects.withStroke(linewidth=2.6, foreground="white")]
    for j, title in enumerate(("2MASS J (1997-12-05)", "All offsets", "Central view")):
        a = fig.add_axes([0.066 + 0.3335 * j, 0.197, 0.260, 0.707])
        limit = 35 if j == 2 else 155
        a.set(
            aspect="equal",
            xlim=(-limit, limit),
            ylim=(-limit, limit),
            xlabel="East offset (arcsec)",
            ylabel="North offset (arcsec)",
        )
        a.set_title(title, fontsize=14.5, pad=6)
        a.spines[["top", "right"]].set_visible(True)
        a.xaxis.set_major_locator(MultipleLocator(20 if j == 2 else 100))
        a.yaxis.set_major_locator(MultipleLocator(10 if j == 2 else 50))
        if j == 0:
            norm = ImageNormalize(
                vmin=-0.90, vmax=np.percentile(img, 99.91), stretch=AsinhStretch(0.026)
            )
            a.imshow(
                img,
                origin="lower",
                extent=[-155.5, 155.5] * 2,
                norm=norm,
                cmap="gray_r",
                interpolation="none",
            )
            a.plot([-137, -116], [-134] * 2, color="k", lw=2, path_effects=ghost)
            a.text(
                -133,
                -123,
                "TESS pixel (≈21 arcsec)",
                color="k",
                fontsize=10,
                path_effects=ghost,
            )
            a.scatter(0, 0, s=94, c="#dd8005", marker="+", lw=1.25, zorder=5)
        else:
            a.axvline(0, c="0.5", lw=0.78, zorder=0)
            a.axhline(0, c="0.5", lw=0.78, zorder=0)
            for r in rows:
                c = COLORS[int(r["sector"])]
                a.scatter(
                    *trials[r["tag"]].T,
                    marker="^",
                    s=10,
                    linewidths=0,
                    facecolor=c,
                    alpha=0.23,
                    zorder=1,
                )
                a.scatter(
                    float(r["east"]),
                    float(r["north"]),
                    marker="^",
                    s=64,
                    facecolor=c,
                    edgecolors=INK,
                    lw=1.05,
                    zorder=3,
                )
            a.scatter(*avg, s=144, c="#c52bb2", marker="+", lw=1.7, zorder=5)
            if j == 1:
                for r in rows:
                    n = int(r["cycle"])
                    if n not in (-68, -73, -74):
                        continue
                    x, y = {-68: (-138, 80), -73: (48, 72), -74: (52, -46)}[n]
                    a.annotate(
                        f'S{r["sector"]} ($n={n}$)',
                        (float(r["east"]), float(r["north"])),
                        xytext=(x, y),
                        arrowprops=dict(arrowstyle="-", lw=0.7, color=INK, shrinkB=5),
                        fontsize=8.7,
                        ha="left",
                        va="center",
                        path_effects=ghost,
                    )
        if j < 2:
            a.add_patch(
                Rectangle(
                    (-35, -35),
                    70,
                    70,
                    fill=False,
                    ls=(0, (3, 2)),
                    lw=1.2,
                    ec=BLUE if j == 0 else INK,
                    zorder=2,
                    path_effects=ghost if j == 0 else None,
                )
            )
    handles = [
        Line2D(
            [], [], color=INK, ls="", marker="^", mfc=c, mew=0.95, ms=7.5, label=f"S{s}"
        )
        for s, c in COLORS.items()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.520, 0.026),
        ncol=len(handles),
        handletextpad=0.3,
        columnspacing=2.4,
        borderaxespad=0,
    )
    save(fig, root, "centroid_offsets")


def ribbon(a, x, b):
    for j, c in enumerate(("#d1eff4", "#8ad0e1")):
        a.fill_between(x, b[j], b[-j - 1], color=c, ec="none", zorder=2.1 + 0.1 * j)
    return a.plot(x, b[2], color=BLUE, lw=1.8, zorder=4)[0]


def photometry(ax, resid, d, bins, j):
    mask = d["secondary"] == j
    b = bins[bins["secondary"] == j]
    ax.set_xlim(-0.188, 0.188)
    for a, key, stat in ((ax, "flux", "flux_ppm"), (resid, "fres", "residual_ppm")):
        a.scatter(
            d["ph"][mask] / 24,
            d[key][mask],
            color="#bbcbd9",
            s=5,
            lw=0,
            alpha=0.65,
            zorder=1,
        )
        a.errorbar(
            b["hours"] / 24,
            b[stat],
            yerr=b["se_ppm"],
            fmt="o",
            color=INK,
            ms=3.6,
            ecolor="#526983",
            elinewidth=0.83,
            mew=0,
            zorder=3,
        )
    x = d["hours"] / 24
    if not j:
        total = ribbon(ax, x, d["lc"][:, 0])
        lens = ax.plot(x, d["lc"][2, 1], c=ORANGE, ls="--", lw=1.35, zorder=4)[0]
        shadow = ax.plot(x, d["lc"][2, 2], c="#c43174", ls="-.", lw=1.35, zorder=4)[0]
        ax.legend(
            [total, lens, shadow],
            ["Combined model", "Pulse (lensing)", "Dip (WD transit)"],
            loc="upper left",
            fontsize=10.2,
            handlelength=2.2,
            handletextpad=0.6,
            labelspacing=0.4,
            frameon=True,
            edgecolor="none",
            facecolor="white",
            framealpha=0.9,
        )
        ax.set_ylim(-2700, 4200)
    else:
        ribbon(ax, x, d["lc"][:, 3])
        ax.set_ylim(-5750, 3100)
    ax.yaxis.set_major_locator(MultipleLocator(2000))
    resid.set_ylim(-2500, 2500)
    resid.set_yticks([-2000, 0, 2000])
    ax.set_ylabel("TESS flux (ppm)")
    resid.set_ylabel("Residual (ppm)")
    resid.set_xticks([-0.1, 0, 0.1])
    resid.set_xlabel("Days from conjunction")


def orbit_inset(ax, d):
    a = ax.inset_axes([0.202, 0.69, 0.759, 0.30], zorder=7)
    a.spines[["top", "right"]].set_visible(True)
    a.set_aspect("equal", adjustable="box")
    a.set_xlim(0.642, -0.642)
    a.set_ylim(-0.292, 0.292)
    a.set_xticks([0.4, 0, -0.4])
    a.set_yticks([-0.2, 0, 0.2])
    a.tick_params(labelsize=8.4, length=1.8, pad=1)
    a.set_xlabel(r"$\Delta\alpha^\ast$ (mas)", fontsize=9.4, labelpad=0.2)
    a.set_ylabel(r"$\Delta\delta$ (mas)", fontsize=9.4, labelpad=1.6)
    p = d["anchor"][:, ::-1]
    direction = np.column_stack((d["east"], d["north"]))
    end = p + direction * d["ares"][:, None]
    u = direction * d["ae"][:, None]
    v = 0.027 * direction[:, ::-1] * np.array([1, -1])
    for v1, v2, c, ls, lw in [
        (p, end, SLATE, "dotted", 0.56),
        (end - u, end + u, "#a4aec0", "solid", 0.72),
        (end - v, end + v, INK, "solid", 0.64),
    ]:
        a.add_collection(
            LineCollection(np.stack([v1, v2], axis=1), colors=c, ls=ls, lw=lw)
        )
    a.plot(*d["sky"][:, ::-1].T, c=BLUE, lw=1.08)
    a.scatter(*p.T, marker=".", c=BLUE, s=6, lw=0, zorder=3)
    a.scatter(0, 0, c=ORANGE, s=36, lw=1, marker="+", zorder=5)


def astrometry(ax, resid, d):
    x = d["atime"]
    for a, key in [(ax, "adata"), (resid, "ares")]:
        a.errorbar(
            x,
            d[key],
            d["ae"],
            color=INK,
            fmt=".",
            ms=3.8,
            elinewidth=1.05,
            mew=0,
            zorder=2,
        )
    b = d["apred_b"]
    for j, c, lw in ((0, "#9ce2ec", 2.9), (1, "#4db5cf", 1.9)):
        ax.vlines(x, b[j], b[-1 - j], lw=lw, color=c, zorder=1)
    ax.plot(x, d["apred"], ls="", marker="_", mew=1.6, ms=6, color=BLUE, zorder=4)
    ax.set(xlim=(-105, 1930), ylim=(-0.45, 0.95), ylabel="Orbital AL (mas)")
    ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8])
    resid.set(xlabel="BTJD (TDB)", ylabel="Residual (mas)", ylim=(-0.165, 0.165))
    resid.set_yticks([-0.1, 0, 0.1])
    resid.set_xticks([0, 600, 1200, 1800])
    orbit_inset(ax, d)


def velocities(ax, resid, d):
    phi = d["phase"]
    i = np.where(abs(phi) <= 0.5)[0]
    i = i[np.argsort(phi[i] % 1)]
    ribbon(ax, phi[i] % 1, d["vcurve"][:, i])
    for k, (marker, col, name) in enumerate(
        [("o", INK, "Gaia"), ("s", ORANGE, "APOGEE"), ("^", "#01846d", "NEID")]
    ):
        use = d["inst"] == k
        for a, key in [(ax, "vobs"), (resid, "vres")]:
            a.errorbar(
                d["vphase"][use] % 1,
                d[key][use],
                d["verr"][use],
                fmt=marker,
                ms=3.8 if k == 0 else 5.0,
                mew=0,
                color=col,
                elinewidth=1.0,
                label=name,
                zorder=5,
            )
    ax.set(xlim=(-0.025, 1.025), ylim=(-98, 98), ylabel="RV (km/s)")
    ax.set_yticks(np.arange(-80, 81, 40))
    ax.legend(
        loc="upper left",
        fontsize=9.5,
        frameon=True,
        edgecolor="none",
        facecolor="white",
        labelspacing=0.38,
        handletextpad=0.15,
        borderpad=0.2,
    )
    resid.set(xlabel="Orbital phase", ylabel="Residual (km/s)", ylim=(-26, 22))
    resid.set_yticks([-20, 0, 20])
    resid.set_xticks([0, 0.3, 0.6, 0.9])


def joint(root):
    style(11.3, 13.9, 11.6)
    bins = read_csv(root, "joint_bins")
    fig, axes = plt.subplots(
        2,
        4,
        sharex="col",
        figsize=(14.8, 6.20),
        gridspec_kw=dict(
            left=0.074,
            right=0.994,
            bottom=0.139,
            top=0.983,
            wspace=0.407,
            hspace=0.041,
            height_ratios=(3, 1.27),
        ),
    )
    with np.load(root / "joint_da.npz") as z:
        d = dict(z)
    for j, (a, r) in enumerate(axes.T):
        r.axhline(0, lw=1.09, c=BLUE, zorder=2)
        a.tick_params(axis="x", bottom=False)
        if j < 2:
            photometry(a, r, d, bins, j)
        elif j == 2:
            astrometry(a, r, d)
        else:
            velocities(a, r, d)
    save(fig, root, "joint_fit_orbit_inset")


def phase_data(a, folder, key, residual=False, small=False):
    t = read_csv(folder, key)
    value = t["residual" if residual else "data"]
    assert np.all(t["error"] > 0)
    return a.errorbar(
        t["phase"],
        value,
        t["error"],
        fmt="o",
        color=INK,
        ms=4.4 if small else 2.25,
        mew=0,
        ecolor=SLATE,
        elinewidth=0.79 if small else 0.62,
        alpha=0.97,
        zorder=2,
        clip_on=True,
    )


def phase_prediction(a, d, full=True):
    x = d["phase"]
    b, e = d["components"]
    a.fill_between(x, *d["band"], color="#f9bb6b", lw=0, zorder=2.5)
    comb = a.plot(x, b + e, c=ORANGE, lw=1.85, zorder=3)[0]
    if full:
        beam = a.plot(x, b, c="#076cd0", ls="--", lw=1.3, zorder=4)[0]
        ell = a.plot(x, e, c=VIOLET, ls=":", lw=1.5, zorder=4)[0]
        return comb, beam, ell
    return comb


def phasecurve(root):
    style(13, 15, 13)
    fig, (a, r) = plt.subplots(
        2,
        1,
        figsize=(8.7, 7.1),
        sharex=True,
        gridspec_kw=dict(
            left=0.165,
            right=0.968,
            bottom=0.129,
            top=0.852,
            hspace=0.063,
            height_ratios=[1.92, 1.14],
        ),
    )
    for axis in (a, r):
        axis.axhline(0, lw=1.0, color="#a5acb5" if axis == a else ORANGE, zorder=1)
        axis.set_xlim(-0.506, 0.504)
    a.tick_params(axis="x", labelbottom=False)
    a.set(ylim=(-5650, 3910), ylabel="TESS flux (ppm)")
    a.set_yticks([-4000, -2000, 0, 2000])
    obs = phase_data(a, root, "sap_220")
    phase_data(r, root, "sap_220", True)
    r.set(
        ylim=(-5470, 3880),
        ylabel="Residual (ppm)",
        xlabel="Orbital phase (primary pulse = 0)",
    )
    r.set_yticks([-4000, -2000, 0, 2000])
    r.set_xticks([-0.5, -0.25, 0, 0.25, 0.5])
    with np.load(root / "intrinsic.npz") as d:
        combo, beam, ell = phase_prediction(a, d)
    fig.legend(
        [combo, beam, ell, obs],
        ["Beaming + ellipsoidal", "Beaming", "Ellipsoidal", "TESS SAP"],
        loc="upper center",
        bbox_to_anchor=(0.555, 0.987),
        ncol=2,
        fontsize=12.2,
        borderaxespad=0.1,
        handlelength=2.2,
        handletextpad=0.6,
        columnspacing=1.5,
        labelspacing=0.42,
    )
    save(fig, root, "phasecurve_prediction")


def aperture(root):
    style(10, 11.5, 10)
    fig = plt.figure(figsize=(12.60, 5.70))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.082,
        right=0.991,
        bottom=0.158,
        top=0.846,
        hspace=0.315,
        wspace=0.405,
        width_ratios=[1.1, 1],
    )
    with np.load(root / "intrinsic.npz") as d:
        for j, (key, tag) in enumerate(
            [("sap_44", "Pipeline SAP"), ("custom_44", "1.6-pixel SAP")]
        ):
            a = fig.add_subplot(gs[j, 0])
            a.set_title(
                tag + "   /   5 sectors", loc="left", color=INK, weight="bold", pad=6
            )
            a.axhline(0, color=PALE, lw=0.85)
            phase_data(a, root, key, small=True)
            fixed = phase_prediction(a, d, False)
            a.set(xlim=(-0.511, 0.505), ylim=(-4650, 4270), ylabel="TESS flux (ppm)")
            a.set_xticks([-0.5, -0.25, 0, 0.25, 0.5])
            a.set_yticks([-3000, 0, 3000])
            if j:
                a.set_xlabel("Orbital phase (primary pulse = 0)")
        lo, mid, hi = np.quantile(d["ab"], [0.16, 0.50, 0.84])
    fig.legend(
        [fixed],
        ["Joint fit prediction"],
        loc="upper center",
        bbox_to_anchor=(0.397, 0.977),
        handlelength=2.6,
        handletextpad=0.4,
        borderaxespad=0.2,
        fontsize=10,
    )
    a = fig.add_subplot(gs[:, 1])
    with (root / "amplitudes.csv").open() as f:
        values = {r["name"]: r for r in csv.DictReader(f)}
    choices = [
        ("sap_all", "SAP, full orbit"),
        ("sap_masked", "SAP, masked"),
        ("sap_quadratic", "SAP, quadratic"),
        None,
        ("matched_sap", "Matched SAP"),
        ("matched_ap16", "Matched 1.6 px"),
        ("matched_prf", "Matched PRF"),
        None,
        ("custom_ap12", "Cutout, 1.2 px"),
        ("custom_ap16", "Cutout, 1.6 px"),
        ("custom_ap20", "Cutout, 2.0 px"),
        ("custom_profile", "Cutout, profile"),
        ("custom_prf", "Cutout, PRF"),
    ]
    a.set_title("Beaming semi-amplitude", loc="left", color=INK, weight="bold")
    a.axvline(0, c=SLATE, lw=1.15, ls="--")
    a.axvspan(lo, hi, color=ORANGE, alpha=0.38)
    a.axvline(mid, c=ORANGE, lw=1.45)
    y = 0
    ticks = []
    labels = []
    for item in choices:
        if item is None:
            a.axhline(y - 0.23, c=PALE, lw=0.86, zorder=-2)
            y += 0.54
            continue
        k, label = item
        r = values[k]
        highlight = k in ("sap_masked", "matched_sap", "matched_ap16", "custom_ap16")
        a.errorbar(
            float(r["beam"]),
            y,
            xerr=float(r["boot_se"]),
            fmt="o",
            color=BLUE if highlight else SLATE,
            capsize=2.25,
            mew=1.1,
            ms=5,
            lw=1.25,
            zorder=5,
        )
        ticks.append(y)
        labels.append(label)
        y += 1
    a.set_yticks(ticks, labels=labels)
    a.set(
        xlim=(-2710, 3450),
        ylim=(ticks[-1] + 0.75, -0.68),
        xlabel="Fitted amplitude (ppm)",
    )
    a.tick_params(axis="y", length=0, pad=7)
    a.xaxis.set_major_locator(MultipleLocator(1000))
    fig.text(
        0.54,
        0.026,
        "Folds retain both conjunctions in 44 bins.  Only the first fit includes conjunctions.  Bars show the sector bootstrap SD.",
        color=SLATE,
        ha="center",
        fontsize=9.8,
    )
    save(fig, root, "phasecurve_checks")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "comparison")
    root = parser.parse_args().out
    for func in (positions, joint, phasecurve, aperture):
        func(root)


if __name__ == "__main__":
    main()

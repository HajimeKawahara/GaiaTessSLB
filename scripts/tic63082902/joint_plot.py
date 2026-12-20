"""Figure 2 counterpart. Only posterior predictions and conditional nuisance removal."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from joint_slb.model import radial_velocity
from . import WORK
from .summarize import load
from .model import detailed
from .common import save, table
from .predict import (
    BLUE,
    TEAL,
    INK,
    ORANGE,
    PINK,
    GREY,
    fold,
    band,
    clock,
    local,
    posterior,
    stratified,
    eval_curve,
    style,
    writefig,
)
from .verify import physical, sky_pos


def along_scan(q, z, ast, ax, negative, draw):
    """Per-FoV precision weights, nuisance mean and one conditional realization."""
    origin = q[9] * ast[:, 5]
    pred = z["al"][:, int(negative)]
    u = ast[:, 1] - origin
    X = ast[:, 6:]
    a, b = np.exp(2 * q[21:23])
    w = 1 / (ast[:, 2] ** 2 + a)
    sw = np.add.reduceat(w, ax[:-1])

    def average(arr):
        return np.add.reduceat(w[:, None] * arr, ax[:-1], axis=0) / sw[:, None]

    M = np.column_stack((X, u - pred))
    Z = w[:, None] * (
        M
        - np.repeat(average(M) * (b * sw / (1 + b * sw))[:, None], np.diff(ax), axis=0)
    )
    L = np.linalg.cholesky(X.T @ Z[:, :-1] + np.eye(6))
    m = np.linalg.solve(L.T, np.linalg.solve(L, X.T @ Z[:, -1]))
    d = np.linalg.solve(L.T, draw)
    z0 = u - X @ m
    # For a fixed nuisance-subtracted observed point, the displacement with
    # uncertainty in those subtracted terms is pred+X@d.
    return np.column_stack(
        (
            average(np.column_stack((z0, pred, X @ d, ast[:, 3:5], ast[:, 0]))),
            np.sqrt(b + 1 / sw),
        )
    )


def predict(name, n):
    _, q, _, a, meta = load(WORK / name)
    return project(q, a, meta, clock(posterior(name)), n)


def project(q, a, meta, ephemeris, n):
    """Project retained draws, with flux fractions already in the observation chart."""
    sample = stratified(q, n)
    P, tf, tb = ephemeris
    phot, ix, sec, rv, ast, ax = a[1]
    flag = np.repeat(sec, np.diff(ix))
    ph = fold(phot[:, 0], np.where(flag, tb, tf), P) * P * 24
    orbit = fold(rv[:, 0], tf, P)
    phase = np.linspace(-0.51, 0.51, 400)
    grid = tf + P * phase
    hours = np.linspace(-4.52, 4.52, 451)
    ex = np.full(len(hours), 1 / 144)
    rng = np.random.default_rng(310669)
    uniforms = rng.permutation((np.arange(n) + 0.5) / n)
    data = []
    curves = []
    velocities = []
    al = []
    sky = []
    orbit_rv = []
    anchors = []
    for i, row in enumerate(sample):
        z = detailed(row, *a)
        neg = uniforms[i] < z["probability"]
        p = physical(row)
        if neg:
            p["cosi"] *= -1
        model = z["flux"]
        y = np.concatenate(
            [local(row, phot[j:k], model[j:k]) for j, k in zip(ix, ix[1:])]
        )
        data.append([y, model, y - model])

        def lc(t, r, sec):
            return eval_curve(row, t + hours / 24, ex, r, z["depth"], sec)

        f = lc(tf, z["rwd"], False)
        lens = lc(tf, 0.0, False)
        curves.append([f, lens, f - lens, lc(tb, z["rwd"], True)])
        gamma = row[10 + rv[:, 3].astype(int)]
        errs = np.hypot(rv[:, 2], np.exp(row[np.where(rv[:, 3] == 0, 16, 17)]))
        velocities.append(
            [rv[:, 1] - gamma, z["vel"] - gamma, rv[:, 1] - z["vel"], errs]
        )
        orbit_rv.append(radial_velocity(grid, p))
        al.append(along_scan(row, z, ast, ax, neg, rng.normal(size=6)))
        sky.append(sky_pos(grid, p, z["beta"])[:, :2])
        anchors.append(sky_pos(al[-1][:, 5], p, z["beta"])[:, :2])
    data, curves = np.array(data) * 1e6, np.array(curves) * 1e6
    al = np.array(al)
    adata, apred, _, north, east, atime, ae = np.median(al, axis=0).T
    ares = np.median(al[:, :, 0] - al[:, :, 1], axis=0)
    apred_b = band(al[:, :, 1] + al[:, :, 2])
    apred_b[2] = apred
    flux, fmodel, fres = np.median(data, axis=0)
    vobs, vpred, vres, verr = np.median(velocities, axis=0)
    return dict(
        ph=ph,
        secondary=flag,
        flux=flux,
        fres=fres,
        fmodel=fmodel,
        ferr=phot[:, 2] * 1e6,
        hours=hours,
        lc=band(curves),
        phase=phase,
        vcurve=band(orbit_rv),
        vphase=orbit,
        vobs=vobs,
        vpred=vpred,
        vres=vres,
        verr=verr,
        inst=rv[:, 3].astype(int),
        adata=adata,
        apred=apred,
        apred_b=apred_b,
        ares=ares,
        north=north,
        east=east,
        aphase=fold(atime, tf, P),
        ae=ae,
        sky=np.median(sky, axis=0),
        anchor=np.median(anchors, axis=0),
        clock=np.array([P, tf, tb]),
        time=phot[:, 0],
        atime=atime,
        vtime=rv[:, 0],
        fband=band(data[:, 1]),
        exposure=phot[:, 3],
        cycles=np.repeat([r["cycle"] for r in meta], np.diff(ix)),
    )


def light_bins(d):
    rows = []
    for kind in [0, 1]:
        s = d["secondary"] == kind
        for j in range(-13, 14):
            k = s & (np.round(d["ph"] * 3) == j)
            if k.sum() < 2:
                continue
            rows.append(
                dict(
                    secondary=kind,
                    n=k.sum(),
                    hours=d["ph"][k].mean(),
                    flux_ppm=d["flux"][k].mean(),
                    residual_ppm=d["fres"][k].mean(),
                    se_ppm=d["fres"][k].std(ddof=1) / np.sqrt(k.sum()),
                )
            )
    return rows


def ribbon(ax, x, y):
    for i, c in enumerate(("#c2ebf4", "#77d1e4")):
        ax.fill_between(x, y[i], y[-1 - i], fc=c, ec="none", zorder=1.4 + i * 0.1)
    ax.plot(x, y[2], color=BLUE, lw=2, zorder=4)


def inset(ax, d):
    a = ax.inset_axes([0.17, 0.69, 0.66, 0.30])
    a.set_aspect("equal", adjustable="box")
    a.set_xlim(0.83, -0.83)
    a.set_ylim(-0.32, 0.32)
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    p = d["anchor"][:, ::-1]
    dir = np.column_stack((d["east"], d["north"]))
    end = p + dir * d["ares"][:, None]

    def lines(start, stop, color, lw, ls="solid"):
        a.add_collection(
            LineCollection(np.stack([start, stop], axis=1), lw=lw, colors=color, ls=ls)
        )

    lines(p, end, INK, 0.65, "dotted")
    lines(end - dir * d["ae"][:, None], end + dir * d["ae"][:, None], "#aab0b9", 0.8)
    ac = 0.026 * dir[:, ::-1] * np.array([1, -1])
    lines(end - ac, end + ac, INK, 0.64)
    a.plot(*d["sky"][:, ::-1].T, c=BLUE, lw=1.1)
    a.scatter(*p.T, marker=".", color=BLUE, s=6)
    a.scatter(0, 0, marker="+", s=58, c=ORANGE, zorder=5)
    a.plot([0.74, 0.54], [-0.23] * 2, color=INK, lw=1)
    a.text(0.64, -0.27, "0.2 mas", ha="center", va="top", fontsize=7)
    a.text(0.01, 0.94, "E ←    ↑ N", va="top", fontsize=7.5, transform=a.transAxes)


def draw(d, rows, root):
    style()
    fig = plt.figure(figsize=(16.6, 5.85))
    g = fig.add_gridspec(
        2,
        4,
        height_ratios=[3, 1.14],
        hspace=0.065,
        wspace=0.32,
        width_ratios=[1, 1, 1.15, 1.08],
    )
    titles = [
        "a   Self-lensing pulse",
        "b   White dwarf eclipse",
        "c   Gaia astrometry",
        "d   Radial velocities",
    ]
    labels = [
        "Hours from pulse",
        "Hours from eclipse",
        "Orbital phase",
        "Orbital phase",
    ]
    for j in range(4):
        ax = fig.add_subplot(g[0, j])
        r = fig.add_subplot(g[1, j], sharex=ax)
        for a in (ax, r):
            a.grid(axis="y", c="#e1e6ec", lw=0.55)
            a.axhline(0, c="#8897a6", lw=0.8, zorder=1)
        ax.set_title(titles[j], loc="left")
        ax.tick_params(labelbottom=False)
        r.set_xlabel(labels[j])
        if j < 2:
            k = d["secondary"] == j
            xx, yy, zz, ee = np.array(
                [
                    [o[n] for n in ("hours", "flux_ppm", "residual_ppm", "se_ppm")]
                    for o in rows
                    if o["secondary"] == j
                ]
            ).T
            for a, key, y in [(ax, "flux", yy), (r, "fres", zz)]:
                a.scatter(
                    d["ph"][k],
                    d[key][k] / 1000,
                    ec="none",
                    c="#a2aab6",
                    alpha=0.53,
                    s=8,
                    rasterized=True,
                    zorder=1.3,
                )
                a.errorbar(
                    xx,
                    y / 1000,
                    ee / 1000,
                    ls="",
                    color=INK,
                    marker="o",
                    ms=3.6,
                    elinewidth=0.96,
                    zorder=6,
                )
            if j == 0:
                for key, c, label in [(1, ORANGE, "Lensing"), (2, PINK, "Occultation")]:
                    ax.plot(
                        d["hours"],
                        d["lc"][2, key] / 1000,
                        c=c,
                        lw=1.55,
                        label=label,
                        zorder=4.1,
                        ls="--" if key == 1 else "-",
                    )
                ax.legend(
                    loc="upper left",
                    ncol=2,
                    columnspacing=1.3,
                    handlelength=2.1,
                    fontsize=8.8,
                )
            else:
                ax.text(
                    0.04,
                    0.948,
                    "10 min  /  20 min bins",
                    fontsize=8.8,
                    transform=ax.transAxes,
                    va="top",
                    c=GREY,
                )
            ribbon(ax, d["hours"], d["lc"][:, j * 3] / 1000)
            ax.set_xlim(-4.5, 4.5)
            ax.set_ylim((-5, 6.4) if j == 0 else (-8.6, 5.7))
            r.set_ylim(-3.9, 3.9)
            r.set_xticks(np.arange(-4, 5, 2))
            ax.set_ylabel("Relative flux  [ppt]")
            r.set_ylabel("O − C  [ppt]")
        elif j == 2:
            x = d["aphase"]
            for a, key in [(ax, "adata"), (r, "ares")]:
                a.errorbar(
                    x,
                    d[key],
                    d["ae"],
                    ls="",
                    marker="o",
                    ms=3.3,
                    c=INK,
                    ecolor="#909ba8",
                    elinewidth=0.85,
                )
            for i, c, lw in [(0, "#c2ebf4", 4.5), (1, "#77d1e4", 3.5)]:
                ax.vlines(
                    x, d["apred_b"][i], d["apred_b"][-1 - i], lw=lw, color=c, zorder=1.5
                )
            ax.scatter(x, d["apred"], s=70, c=BLUE, marker="_", lw=1.6, zorder=4)
            ax.set_xlim(-0.53, 0.53)
            ax.set_ylim(-0.77, 1.23)
            r.set_ylim(-0.31, 0.31)
            inset(ax, d)
            ax.set_ylabel("Along scan  [mas]")
            r.set_ylabel("O − C  [mas]")
        else:
            ribbon(ax, d["phase"], d["vcurve"])
            for inst, c, k, s in zip(
                ["Gaia", "APOGEE", "NEID"], [INK, ORANGE, TEAL], range(3), "os^"
            ):
                u = d["inst"] == k
                for a, y, err in [
                    (ax, d["vobs"], d["verr"]),
                    (r, d["vres"] / d["verr"], np.ones_like(d["verr"])),
                ]:
                    a.errorbar(
                        d["vphase"][u],
                        y[u],
                        err[u],
                        marker=s,
                        ms=4.5,
                        mec="white",
                        mew=0.46,
                        c=c,
                        label=inst,
                        ls="",
                        zorder=5,
                        elinewidth=0.82,
                    )
            ax.legend(ncol=3, loc="upper center", handlelength=1, columnspacing=1)
            ax.set_ylim(-94, 107)
            ax.set_xlim(-0.53, 0.53)
            scale = max(4.0, float(np.max(abs(d["vres"] / d["verr"]))) + 1.1)
            r.set_ylim(-scale, scale)
            ax.set_ylabel(r"$v-\gamma_{\rm inst}$  [km s$^{-1}$]")
            r.set_ylabel("O − C  [σ]")
        if j >= 2:
            r.set_xticks([-0.5, -0.25, 0, 0.25, 0.5])
    fig.suptitle(
        "TIC 63082902      /      Joint orbit with independent eclipse depth and opaque radius",
        x=0.125,
        y=1.001,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    writefig(fig, root, "fig2")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="geometry")
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--out", type=Path, default=WORK / "joint")
    args = parser.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    d = predict(args.name, args.n)
    np.savez_compressed(root / "predictions.npz", **d)
    rows = light_bins(d)
    table(root / "bins.csv", rows)
    diag = dict(
        model=args.name,
        draws=args.n,
        clock=d["clock"],
        astrometric_rms_mas=np.sqrt(np.mean(d["ares"] ** 2)),
        astrometric_chi2_per_transit=np.mean((d["ares"] / d["ae"]) ** 2),
        rv_chi2_per_velocity=[
            np.mean((d["vres"] / d["verr"])[d["inst"] == i] ** 2) for i in range(3)
        ],
        phot_rms_ppm=[np.std(d["fres"][d["secondary"] == k]) for k in [False, True]],
        largest_RV_z=np.max(abs(d["vres"] / d["verr"])),
        largest_AL=np.max(abs(d["ares"])),
        counts=[len(d[x]) for x in ("ph", "adata", "vobs")],
    )
    save(root / "residuals.json", diag)
    print(diag, flush=True)
    draw(d, rows, root)


if __name__ == "__main__":
    main()

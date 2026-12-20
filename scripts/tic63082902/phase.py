"""Figure 3. A fixed prediction, a sector-level precision check and a period search."""

import argparse
from pathlib import Path
import itertools
import numpy as np
import matplotlib.pyplot as plt
from astropy.timeseries import LombScargle
from numba import njit
from . import WORK
from .inputs import DATA, SECTORS, ROCK, read, series, bin10
from .common import save, table
from .orbit import RSUN_AU, elements, centers, state
from .spectra import C, primary, bb, coefficient, spectra
from .predict import (
    clock,
    posterior,
    stratified,
    fold,
    bounds,
    style,
    writefig,
    INK,
    TEAL,
    BLUE,
    ORANGE,
    GREY,
)

NBINS = 220
N = 256
ALPHA = 1.3


def coefficients():
    w, f = primary()
    b1 = coefficient(w, f)
    g, x, m = next(r for r in spectra("DA") if r[0] == 8.5)
    y = m[11000.0]
    b2 = coefficient(x * 1e10, y)
    return dict(
        star=b1,
        wd=b2,
        lo4300=coefficient(*primary(4300)),
        hi4500=coefficient(*primary(4500)),
        bb=coefficient(w, bb(w, 4400)),
        star_double_nodes=coefficient(w, f, n=44801),
        star_low_speed=coefficient(w, f, speed=36.5),
        unreddened=coefficient(w, f, av=0.0),
    )


def curves(name):
    out = []
    for meta in read(DATA / "sectors.json"):
        s = meta["sector"]
        if s not in SECTORS:
            continue
        with np.load(DATA / f"s{s}.npz") as d:
            t, y, e = series(d, name)
        keep = abs(t - ROCK) > 0.25
        tt, f, err, ex = bin10(t[keep], y[keep], e[keep], meta["cadence"])
        out.append(
            dict(
                s=s,
                t=tt,
                y=f * 1.0e6,
                err=err * 1.0e6,
                ex=ex,
                nraw=len(t),
                n_native=int(keep.sum()),
            )
        )
    return out


@njit(cache=True)
def model(q, t, ex, b1, b2):
    orb = elements(q)
    tf = centers(orb)[0]
    a, B, m1, r1 = orb[7:11]
    ft = q[23] * 1e-6 / (1 / (1 + q[15]) - q[23] * 1e-6)
    ell = (
        1e6 * ALPHA / (1 + ft) * (q[7] / m1) * (r1 * RSUN_AU / a) ** 3 * (1 - q[4] ** 2)
    )
    amp = 1e6 * (b1 - ft * b2 * m1 / q[7]) / (1 + ft) * q[6] / C
    y = np.empty((2, len(t)))
    for j in range(len(t)):
        v1 = state(t[j], orb, B * a)[4]
        v2 = state(t[j], orb, (B - 1) * a)[4]
        y[0, j] = -1e6 * (b1 * v1 + ft * b2 * v2) / ((1 + ft) * C)
        y[1, j] = (
            -ell * np.cos(4 * np.pi * (t[j] - tf) / q[0]) * np.sinc(2 * ex[j] / q[0])
        )
    return y, amp, ell


def baseline(t, y, degree):
    x = np.vander((t - t.mean()) / np.ptp(t), degree + 1, increasing=True)
    return y - x @ np.linalg.lstsq(x, y, rcond=None)[0]


def project(time, x, P, tf, b):
    """Two amplitude estimates per sector. Leading harmonics fixed in phase."""
    m, amp, ell = model(x, time, np.zeros_like(time), *b)
    return np.column_stack(
        (
            m[0] / amp,
            m[1] / ell,
            np.cos(2 * np.pi * (time - tf) / P),
            np.sin(4 * np.pi * (time - tf) / P),
        )
    )


def amplitudes(blocks, q, ephem, b, degree, rotate=0.0):
    res = []
    P, tf, tb = ephem
    for block in blocks:
        t, y = block["t"], block["y"]
        clip = (abs(fold(t, tf, P)) * P > 0.12) & (abs(fold(t, tb, P)) * P > 0.12)
        t, y = t[clip], y[clip]
        X = project(t, q, P, tf, b)
        if rotate:
            ang = 2 * np.pi * (t - t.mean()) / rotate
            X = np.column_stack((X, np.cos(ang), np.sin(ang)))
        Z = baseline(t, np.column_stack((X, y)), degree)
        coef = np.linalg.lstsq(Z[:, :-1], Z[:, -1], rcond=None)[0]
        res.append(coef[:4])
    res = np.array(res)
    n = len(res)
    # Exhaustive resampling is feasible for five sectors. These sectors need
    # not be independent. Report the full scatter and omit-one values as well.
    boot = res[list(itertools.product(range(n), repeat=n))].mean(axis=1)
    return dict(
        per_sector=res,
        mean=res.mean(axis=0),
        se=res.std(axis=0, ddof=1) / np.sqrt(n),
        omit_one=(res.sum(axis=0) - res) / (n - 1),
        resample=np.quantile(boot, [0.025, 0.16, 0.84, 0.975], axis=0),
    )


def phasebins(blocks, q, ephem, b):
    P, tf, tb = ephem
    yy = []
    zz = []
    nn = []
    rows = []
    for d in blocks:
        t, f, ex = d["t"], d["y"], d["ex"]
        y = baseline(t, f, 1)
        models = np.array([model(row, t, ex, *b)[0].sum(axis=0) for row in q]).T
        med = np.median(models, axis=1)
        index = np.floor(fold(t, tf, P) * NBINS).astype(int) + NBINS // 2
        n = np.bincount(index, minlength=NBINS)

        def binned(u):
            return np.bincount(index, weights=u, minlength=NBINS) / np.where(
                n, n, np.nan
            )

        yy.append(binned(y))
        zz.append(binned(y - med))
        nn.append(n)
        rows.append(
            dict(
                sector=d["s"],
                nraw=d["nraw"],
                n_native=d["n_native"],
                n=len(t),
                raw_sd_ppm=np.std(f),
                sd_ppm=np.std(y),
                residual_sd_ppm=np.std(y - med),
            )
        )
    y, z, n = [np.array(v) for v in (yy, zz, nn)]
    bins = []
    for j in range(NBINS):
        ok = n[:, j] > 0
        if ok.sum() < 3:
            continue
        bins.append(
            dict(
                phase=(j + 0.5) / NBINS - 0.5,
                n_sector=ok.sum(),
                n=n[:, j].sum(),
                flux=y[ok, j].mean(),
                residual=z[ok, j].mean(),
                error=z[ok, j].std(ddof=1) / np.sqrt(ok.sum()),
                model=(y[ok, j] - z[ok, j]).mean(),
            )
        )
    return bins, rows, dict(data=y, residual=z, count=n)


def periodogram(blocks, ephem):
    P, tf, tb = ephem
    groups = []
    for d in blocks:
        t, y = d["t"], d["y"]
        mask = (abs(fold(t, tf, P)) * P > 0.12) & (abs(fold(t, tb, P)) * P > 0.12)
        groups.append(np.column_stack((t[mask], baseline(t[mask], y[mask], 1))))
    freq = np.linspace(1 / 19.0, 1 / 2.0, 14000)
    a = {}
    for key, g in zip(
        ["all", "early", "late", *map(str, SECTORS)],
        [groups, groups[:3], groups[3:], *[[v] for v in groups]],
    ):
        t, y = np.vstack(g).T
        power = LombScargle(t, y).power(freq)
        a[key] = power
    return 1.0 / freq, a


def draw(root, bins, phase, modelq, ephem):
    style()
    fig, (a, r) = plt.subplots(
        2,
        1,
        figsize=(10, 6.3),
        sharex=True,
        gridspec_kw={"height_ratios": [1.8, 1], "hspace": 0.06},
    )
    x, y, z, e = np.array(
        [[o[k] for k in ("phase", "flux", "residual", "error")] for o in bins]
    ).T
    P, front, back = ephem
    for ax, j in [(a, y), (r, z)]:
        ax.grid(axis="y", color="#e3e8ed")
        ax.axhline(0, c=GREY, lw=0.85)
        for xc in [0, fold(back, front, P)]:
            ax.axvline(xc, c=TEAL, lw=1, ls=":", alpha=0.7)
        ax.errorbar(
            x,
            j / 1000,
            e / 1000,
            color=INK,
            ecolor="#a3afbf",
            elinewidth=0.8,
            marker=".",
            ms=4.2,
            ls="",
            label="SAP",
        )
        m = max(4, np.ceil(max(abs(j) + e) / 1000))
        ax.set_ylim(-m, m + (2 if ax == a else 0))
    for j, ls, label, c in [(0, "--", "Beaming", BLUE), (1, ":", "Ellipsoidal", TEAL)]:
        a.plot(
            phase,
            np.median(modelq[:, j], axis=0) / 1000,
            ls=ls,
            c=c,
            label=label,
            lw=1.4,
            zorder=3,
        )
    lo, md, hi = np.quantile(modelq.sum(axis=1), [0.16, 0.5, 0.84], axis=0) / 1000
    a.fill_between(phase, lo, hi, color=ORANGE, alpha=0.32, zorder=4)
    a.plot(phase, md, c=ORANGE, label="Combined", lw=1.9, zorder=4)
    a.legend(
        loc="upper center",
        ncol=4,
        handlelength=2.8,
        frameon=True,
        facecolor="white",
        edgecolor="none",
    )
    a.set_title("TIC 63082902     /     Orbital phase curve", loc="left", fontsize=14)
    a.set_title(
        "S44–46, 71–72     ·     Fixed prediction",
        loc="right",
        fontsize=10,
        fontweight="normal",
    )
    a.set_ylabel("Relative flux  [ppt]")
    r.set_ylabel("O − C  [ppt]")
    r.set_xlabel("Orbital phase relative to the pulse")
    r.set_xlim(-0.5, 0.5)
    r.set_xticks(np.linspace(-0.5, 0.5, 11))
    writefig(fig, root, "fig3")


def activity(root, p, ls, ephem):
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True)
    P = ephem[0]
    for a, keys in zip(ax, [["all", "early", "late"], list(map(str, SECTORS))]):
        for key, co in zip(keys, [INK, BLUE, ORANGE, TEAL, "#bf4c80"]):
            a.plot(
                p,
                ls[key],
                c=co,
                lw=1.25,
                label={"all": "Five sectors", "early": "S44–46", "late": "S71–72"}.get(
                    key, "S" + key
                ),
            )
        a.axvline(P, color=GREY, ls="--", lw=1)
        a.axvline(6.0429, color=GREY, ls=":", lw=1)
        a.set_ylabel("LS power")
        a.set_ylim(0, 1.25 * max(ls[k].max() for k in keys))
        a.legend(ncol=5, loc="upper left")
    ax[0].set_title(
        "Out-of-event SAP      /      6.043 d (dotted) and orbital period (dashed)",
        loc="left",
    )
    ax[-1].set_xlabel("Period  [d]")
    ax[-1].set_xlim(2, 19)
    writefig(fig, root, "periods")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "phase")
    root = parser.parse_args().out
    root.mkdir(exist_ok=True, parents=True)
    p = posterior("geometry")
    ephem = clock(p)
    P, tf, tb = ephem
    with np.load(WORK / "geometry" / "chains.npz") as chain:
        q = stratified(chain["q"], N)
    co = coefficients()
    b = co["star"], co["wd"]
    blocks = curves("sap_all")
    bins, rows, d = phasebins(blocks, q, ephem, b)
    phase = np.linspace(-0.5, 0.5, 501)
    t = tf + P * phase
    ex = np.full_like(t, 1 / 144)
    m, a1, a2 = map(np.array, zip(*(model(row, t, ex, *b) for row in q)))
    test = q[0]
    nodes, w = np.polynomial.legendre.leggauss(12)
    avg = np.sum(
        [
            model(test, t + ex * node / 2, ex * 0, *b)[0] * wt / 2
            for node, wt in zip(nodes, w)
        ],
        axis=0,
    )
    error = np.max(abs(avg - m[0]))
    assert error < 0.003 and abs(co["star"] - co["star_double_nodes"]) < 1.0e-4
    stats = {}
    for name in ("sap_all", "qlp", "prf", "tars", "pipeline"):
        block = curves(name)
        for degree, rot in [(1, 0), (2, 0), (1, 6.0429)]:
            k = f"{name}_order{degree}" + ("_rotation" if rot else "")
            stats[k] = amplitudes(block, np.median(q, axis=0), ephem, b, degree, rot)
    periods, ls = periodogram(blocks, ephem)
    peaks = {k: periods[np.argmax(v)] for k, v in ls.items()}
    test = stats["sap_all_order1"]
    result = dict(
        clock=ephem,
        coefficients=co,
        n=N,
        native=sum(r["n_native"] for r in rows),
        binned=sum(r["n"] for r in rows),
        used_phase_bins=len(bins),
        exposure_error_ppm=error,
        amplitude_beam_ppm=bounds(a1),
        amplitude_ellip_ppm=bounds(a2),
        undiluted_star_ppm=bounds(p["K"] * b[0] / C * 1e6),
        diluted_beam_ppm=bounds(a1 / (1 + q[:, 15])),
        order=["RV-shaped", "minus cos 2", "cos 1", "sin 2"],
        peak_periods_days=peaks,
        fitted_sap_mean=test["mean"],
        fitted_sap_se=test["se"],
        other_checks=stats,
    )
    save(root / "phase.json", result)
    table(root / "phase_bins.csv", bins)
    table(root / "sectors.csv", rows)
    np.savez_compressed(
        root / "phase.npz",
        **d,
        phase=phase,
        med=np.median(m, axis=0),
        percentiles=np.quantile(m.sum(axis=1), [0.16, 0.5, 0.84], axis=0),
        period=periods,
        **ls,
    )
    draw(root, bins, phase, m, ephem)
    activity(root, periods, ls, ephem)
    print(
        {k: v for k, v in result.items() if k not in ("other_checks", "coefficients")}
    )
    print(test["per_sector"])


if __name__ == "__main__":
    main()

"""Two-band inversions with held-out colors, not a joint UV+TESS posterior.

The scale in the TESS band comes from XP and the full eclipse depth. The
primary structure need not be fixed to a blackbody. The ultraviolet bands
use the unflagged MIS source. All computations are at *observed*, reddened
photon-counting fluxes. Temperatures and radii obtained by propagating the
flux errors assume a spherical single-temperature photosphere.
"""

import argparse
from pathlib import Path
import numpy as np
from numba import njit
from . import WORK
from .common import read, save, table
from .model import grids, cooling
from .orbit import EARTH, GSUN
from .predict import (
    bounds,
    posterior,
    style,
    writefig,
    INK,
    BLUE,
    TEAL,
    ORANGE,
    PINK,
    GREY,
)
from .spectra import absolute, BANDS, white, surface_star, surface_wd
import matplotlib.pyplot as plt

N = 8192
SEED = 63085901


def logs(g, t, r, plx, atm):
    points = np.stack(np.broadcast_arrays(g, t), axis=-1)
    return atm(points) + np.log(absolute(1.0, EARTH * r, plx))[..., None]


def invert(mass, plx, values, indices, av=0.09, kind="DA"):
    """Damped Newton in ln T, ln R, including the gravity change at fixed mass."""
    atm = white(kind, av)
    low, high = atm.grid[0][[0, -1]]
    cols = np.asarray(indices)
    y = np.log(values)
    lgt = np.log(np.full_like(mass, 11100.0))
    lgr = np.log(np.full_like(mass, 1.20))
    g0 = np.log10(GSUN * mass / EARTH**2)

    def forward(x, r):
        g = g0 - 2 * r / np.log(10)
        return logs(np.clip(g, low, high), np.exp(x), np.exp(r), plx, atm)

    h = 1.0e-4
    for j in range(16):
        f = forward(lgt, lgr)[:, cols]
        res = y - f
        if np.max(abs(res)) < 1.0e-7:
            break
        dt = (forward(lgt + h, lgr)[:, cols] - f) / h
        dr = (forward(lgt, lgr + h)[:, cols] - f) / h
        A = np.stack((dt, dr), axis=-1)
        d = np.linalg.solve(A, res[:, :, None])[:, :, 0]
        lgt = np.clip(
            lgt + np.clip(d[:, 0], -0.22, 0.22), np.log(6100.0), np.log(39000.0)
        )
        lgr = np.clip(lgr + np.clip(d[:, 1], -0.30, 0.30), np.log(0.18), np.log(4.0))
    f = forward(lgt, lgr)
    g = g0 - 2 * lgr / np.log(10)
    err = np.abs(y - f[:, cols]).max(axis=1)
    ok = (err < 1.0e-5) & (g >= low) & (g <= high)
    return np.exp(lgt), np.exp(lgr), np.exp(f), ok, err


@njit(cache=True)
def track(mass, temp, grid):
    return np.array([cooling(mass[i], temp[i], grid) / EARTH for i in range(len(mass))])


def fixed_mass_solution(mass, plx, obs, col, grid, av=0.09):
    """Interpolate the thick-H tracks and match *one* observed band."""

    def evaluate(t):
        r = track(mass, t, grid)
        g = np.log10(GSUN * mass / (r * EARTH) ** 2)
        f = absolute(surface_wd(t, g, av), r[:, None] * EARTH, plx[:, None])
        return r, f

    a, b = np.full(len(mass), 6500.0), np.full(len(mass), 55000.0)
    ok = (evaluate(a)[1][:, col] < obs) & (evaluate(b)[1][:, col] > obs)
    for j in range(31):
        t = 0.5 * (a + b)
        r, f = evaluate(t)
        left = f[:, col] < obs
        a, b = np.where(left, t, a), np.where(left, b, t)
    return t, r, f, ok


def point(m, r, t, plx, av=0.09, kind="DA"):
    g = np.log10(GSUN * m / (r * EARTH) ** 2)
    return absolute(surface_wd(t, g, av, kind)[0], r * EARTH, plx)


def report(samples, fr, mask, masses, grid, observed, third):
    temp, r = samples
    cool = track(masses, np.clip(temp, 3000, 40000), grid)
    cols = dict(
        temp=temp,
        radius=r,
        standard=cool,
        ratio=r / cool,
        FUV=fr[:, 0],
        NUV=fr[:, 1],
        TESS=fr[:, 2],
        G=fr[:, 3],
        g=fr[:, 4],
        r=fr[:, 5],
        ppm=1e6 * fr[:, 2] / observed["TESS"] / (1 + third),
        g_pct=100 * fr[:, 4] / observed["g"],
        r_pct=100 * fr[:, 5] / observed["r"],
    )
    assert mask.sum() > 0.95 * len(mask)
    return dict(
        n=len(mask),
        failed=int((~mask).sum()),
        **{k: bounds(v[mask]) for k, v in cols.items()},
    )


def propagate(aux, out):
    xp = aux["xp"][0]["microjy"]
    z = aux["ztf"]["field"]
    mis = next(r for r in aux["gr6"] if r["obsid"] == 5475)
    p = posterior("no_pulse")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(p["rwd"]), N, replace=False)
    mass, plx, third, depth = [p[k][idx] for k in ["m2", "parallax", "third", "d_ppm"]]
    grid = grids()[:3]

    def draw_uv(item):
        return rng.normal(
            item["microjy"], np.hypot(item["error"], 0.05 * item["microjy"]), N
        )

    fv = draw_uv(mis["FUV"])
    nv = draw_uv(mis["NUV"])
    ais = draw_uv(aux["uv"]["AIS"]["FUV"])
    # Estimate the small NUV photospheric component against XP, not the
    # unknown chromosphere. Vary the fraction allocated to the WD below.
    primary_rates = surface_star()
    k_scale = xp["TESS"] * primary_rates[1] / primary_rates[2]
    nuv = nv - k_scale
    te = xp["TESS"] * rng.normal(1, 0.03, N) * depth * 1e-6 * (1 + third)
    gobs = (
        rng.normal(z["g"]["depth_percent"], z["g"]["err_percent"], N)
        / 100
        * xp["g"]
        * rng.normal(1, 0.03, N)
    )
    assert np.min(gobs) > 0.0
    draws = dict(mass=mass, plx=plx, te=te, fuv=fv, nu=nv)
    rows = {}
    tests = [
        ("FUV_TESS", fv, te, [0, 2], 0.09, "DA"),
        ("FUV_NUV", fv, nuv, [0, 1], 0.09, "DA"),
        ("FUV_g", fv, gobs, [0, 4], 0.09, "DA"),
        ("NUV_TESS", nuv, te, [1, 2], 0.09, "DA"),
        ("FUV_TESS_A0", fv, te, [0, 2], 0.0, "DA"),
        ("FUV_TESS_A18", fv, te, [0, 2], 0.18, "DA"),
        ("FUV_NUV_A0", fv, nuv, [0, 1], 0.0, "DA"),
        ("FUV_NUV_A18", fv, nuv, [0, 1], 0.18, "DA"),
        ("FUV_TESS_halfUV", 0.50 * fv, te, [0, 2], 0.09, "DA"),
        ("FUV_NUV_halfNUV", fv, 0.50 * nuv, [0, 1], 0.09, "DA"),
        ("FUV_TESS_AIS", ais, te, [0, 2], 0.09, "DA"),
        ("FUV_TESS_no_third", fv, te / (1 + third), [0, 2], 0.09, "DA"),
        ("FUV_TESS_He", fv, te, [0, 2], 0.09, "He"),
    ]
    for key, x, y, cols, av, kind in tests:
        t, r, flux, ok, err = invert(mass, plx, np.column_stack((x, y)), cols, av, kind)
        print(
            key,
            "outside",
            sum(~ok),
            "median",
            np.median(t[ok]),
            np.median(r[ok]),
            flush=True,
        )
        if ok.sum() < 0.95 * N:
            rows[key] = dict(
                n=N,
                failed=int((~ok).sum()),
                status="No reliable two-band solution inside grid",
            )
            continue
        rows[key] = report(
            (t, r),
            flux,
            ok,
            mass,
            grid,
            xp,
            third if "no_third" not in key else np.zeros(N),
        )
        rows[key]["max_relative_error"] = np.expm1(err[ok].max())
        if key in ("FUV_TESS", "FUV_NUV", "FUV_g"):
            draws[key + "_temperature"] = t[ok]
            draws[key + "_radius"] = r[ok]
            draws[key + "_flux"] = flux[ok]
    for col, x, key in [(0, fv, "MR_FUV"), (2, te, "MR_TESS")]:
        t, r, flux, ok = fixed_mass_solution(mass, plx, x, col, grid)
        rows[key] = report((t, r), flux, ok, mass, grid, xp, third)
        draws[key + "_flux"] = flux[ok]
        print(
            key,
            "outside",
            sum(~ok),
            "median",
            np.median(t[ok]),
            np.median(r[ok]),
            flush=True,
        )
    # Held out predictions under the BB + DA joint fit, containing no UV data.
    a = posterior("standard")
    i = np.arange(0, len(a["T2"]), 4)
    f = absolute(
        surface_wd(a["T2"][i], a["logg2"][i]),
        a["rwd"][i, None] * EARTH,
        a["parallax"][i, None],
    )
    pred = {k: bounds(v) for k, v in zip(BANDS, f.T)}
    obs = dict(FUV=bounds(fv), NUV=bounds(nv), TESS=bounds(te), g=bounds(gobs))
    for b in ("r",):
        obs[b] = bounds(
            rng.normal(z[b]["depth_percent"], z[b]["err_percent"], N)
            / 100
            * xp[b]
            * rng.normal(1, 0.03, N)
        )
    stats = dict(
        n=N,
        seed=SEED,
        observations=obs,
        primary_nuv_microjy=k_scale,
        conditional=rows,
        standard_predicted_microjy=pred,
        standard_dimmer_than_MIS=float(np.mean(f[:, 0] < mis["FUV"]["microjy"])),
        reported_SED_nominal=dict(zip(BANDS, point(1.08, 1.54, 10900, np.median(plx)))),
        reported_eclipse_nominal=dict(
            zip(BANDS, point(1.08, 1.30, 8429, np.median(plx)))
        ),
    )
    save(out / "thermal.json", stats)
    np.savez_compressed(out / "propagation.npz", **draws)
    table(
        out / "solutions.csv",
        [
            dict(
                model=k,
                failures=v["failed"],
                **{
                    t + "_" + p: v[t][p]
                    for t in (
                        "temp",
                        "radius",
                        "ratio",
                        "FUV",
                        "NUV",
                        "ppm",
                        "g_pct",
                        "r_pct",
                    )
                    for p in ["p16", "median", "p84"]
                },
            )
            for k, v in rows.items()
            if "radius" in v
        ],
    )
    return stats, draws


def validate():
    """Recompute surface rates with the repository's SI photon integral."""
    from astropy.constants import h
    from slb5_epochs.atmosphere import spectra, integrate
    from .spectra import filt

    errors = []
    for g, w, m in spectra("DA"):
        for b in ["TESS", "G"]:
            fw, ft = filt(b)
            lam = w * 1e10
            u = np.union1d(fw, lam[(lam >= min(fw)) & (lam <= max(fw))])
            norm = np.trapezoid(np.interp(u, fw, ft) / u, u)
            for temp in [9000.0, 11000.0, 20000.0]:
                f = surface_wd(temp, g, 0.0)[0, BANDS.index(b)]
                errors.append(
                    abs(f * norm * 1.0e-3 / (h.value * integrate(w, m[temp], b)) - 1)
                )
    assert max(errors) < 1e-7
    # Recover known pairs spanning likely DA solutions, including extremes of
    # the radius alternatives. No posterior draws enter the forward test.
    r = np.array([0.62, 0.75, 1.05, 1.3, 1.54, 2.0, 2.25])
    t = np.array([24500, 19100, 11200, 10700, 10900, 10200, 9800])
    mass = np.linspace(1.02, 1.17, len(t))
    plx = np.linspace(7.18, 7.26, len(t))
    flux = np.array([point(*x) for x in zip(mass, r, t, plx)])
    tests = {}
    for k, cols in [("TESS", [0, 2]), ("NUV", [0, 1])]:
        tf, rf, _, ok, _ = invert(mass, plx, flux[:, cols], cols)
        tests[k] = dict(
            max_radius_delta=np.max(abs(rf - r)), max_temp_delta=np.max(abs(tf - t))
        )
        print(k, tests[k])
        assert ok.all() and np.max(abs(rf - r)) < 1.0e-5
    return dict(
        si_photon_integrals=len(errors),
        max_relative_error=max(errors),
        inverse_errors=tests,
    )


def extra(aux, stats, grid):
    """Vary the independent total-flux and depth assumptions one at a time."""
    xp = aux["xp"][0]["microjy"]
    obs = stats["observations"]
    p = posterior("no_pulse")
    m, plx = [np.median(p[k]) for k in ("m2", "parallax")]
    tests = {}
    for name in ["no_pulse", "geometry", "native", "wide", "pipeline"]:
        data = posterior(name)
        f = np.median(data["d_ppm"] * 1.0e-6 * (1.0 + data["third"])) * xp["TESS"]
        t, r, _, ok, _ = invert(
            np.array([m]),
            np.array([plx]),
            np.array([[obs["FUV"]["median"], f]]),
            [0, 2],
        )
        assert ok[0]
        tests[name] = dict(fTESS=f, temp=t[0], radius=r[0])
    # Infer what level of *additional* dilution would be needed for the
    # reported SED point at the given TESS depth, for the adopted DA grid.
    wd = stats["reported_SED_nominal"]
    intrinsic = wd["TESS"] / xp["TESS"]
    ratio = intrinsic / (np.median(p["d_ppm"]) * 1.0e-6) - 1
    fuvt = stats["conditional"]["FUV_TESS"]
    # Observed total NUV minus projected WD and photospheric contributions.
    excess = obs["NUV"]["median"] - stats["primary_nuv_microjy"] - fuvt["NUV"]["median"]
    samples = posterior("geometry")
    checks = track(samples["m2"][:300], np.full(300, 11000.0), grid)
    np.testing.assert_allclose(checks, samples["r_model_11000"][:300], rtol=1.0e-10)
    return dict(
        nominal_SED_depth_ppm=1.0e6 * intrinsic,
        required_contaminant_over_binary=ratio,
        depth_choice_at_common_mass=tests,
        unassigned_NUV_microjy=excess,
        photosphere_nuv_range=[
            surface_star(t)[1] / surface_star(t)[2] * xp["TESS"]
            for t in [4200.0, 4400.0, 4600.0]
        ],
    )


def plot(root, a, d):
    style()
    fig, (ax, b) = plt.subplots(
        1, 2, figsize=(12.2, 5.5), gridspec_kw={"wspace": 0.28, "width_ratios": [1, 1]}
    )
    pairs = [
        ("FUV_TESS", "FUV + TESS", BLUE),
        ("FUV_g", "FUV + ZTF g", TEAL),
        ("FUV_NUV", "FUV + NUV", ORANGE),
    ]
    for name, label, color in pairs[::-1]:
        r = d[name + "_radius"]
        t = d[name + "_temperature"]
        ax.scatter(
            t[::7] / 1000, r[::7], c=color, ec="none", s=6, alpha=0.14, rasterized=True
        )
        ax.plot(
            np.median(t) / 1.0e3,
            np.median(r),
            marker="o",
            mec="white",
            c=color,
            label=label,
            ls="",
            ms=7,
        )
    ax.errorbar(
        10.9,
        1.54,
        0.07,
        0.6,
        color=PINK,
        fmt="s",
        mec="white",
        capsize=3,
        label="Published SED",
    )
    temp = np.linspace(9200, 13100)
    grid = grids()[:3]
    r = np.array(
        [
            track(np.full_like(temp, m), temp, grid)
            for m in np.quantile(d["mass"], [0.16, 0.5, 0.84])
        ]
    )
    ax.fill_between(temp / 1e3, r[0], r[2], fc="#c6d2dd", alpha=0.52)
    ax.plot(temp / 1.0e3, r[1], c=INK, lw=1.5, label="Thick H")
    ax.set_xlabel("WD temperature  [kK]")
    ax.set_ylabel(r"Emitting radius  [$R_{\oplus}$]")
    ax.set_ylim(0.48, 2.85)
    ax.set_xlim(9.2, 13.1)
    ax.legend(loc="upper right", frameon=True, edgecolor="none", facecolor="white")
    ax.set_title("a    Radii from pairs of bands", loc="left")
    ax.grid(axis="y", c="#e4e9ee", lw=0.7)
    cols = [0, 1, 4, 5, 2]
    labels = ["FUV", "NUV", "g", "r", "TESS"]
    x = np.arange(5, dtype=float)

    def points(x, f, fmt, c, label):
        y = f[1]
        b.errorbar(
            x,
            y,
            [y - f[0], f[2] - y],
            c=c,
            fmt=fmt,
            ms=6,
            capsize=2.2,
            elinewidth=1.3,
            mec="white",
            mew=0.6,
            label=label,
            zorder=4,
        )

    obs = np.array(
        [[a["observations"][j][k] for j in labels] for k in ("p16", "median", "p84")]
    )
    points(x - 0.23, obs, "o", INK, "Data")
    for dx, key, col, label, marker in [
        (-0.075, "FUV_TESS", BLUE, "FUV + TESS", "s"),
        (0.075, "FUV_NUV", ORANGE, "FUV + NUV", "^"),
        (0.23, "MR_FUV", GREY, "Thick H + FUV", "D"),
    ]:
        pred = d[key + "_flux"][:, cols].copy()
        pred[:, 1] += a["primary_nuv_microjy"]
        val = np.quantile(pred, [0.16, 0.5, 0.84], axis=0)
        points(x + dx, val, marker, col, label)
    b.axhline(0, c=GREY, lw=0.8, ls=":")
    b.set_xticks(x, ["FUV", "NUV", "ZTF g", "ZTF r", "TESS"])
    b.set_ylim(-350, 680)
    b.set_ylabel(r"Band mean $F_\nu$  [µJy]")
    b.grid(axis="y", c="#e4e9ee", lw=0.7)
    b.legend(loc="upper left", ncol=2, fontsize=8.6, handletextpad=0.3, columnspacing=1)
    b.set_title("b    Measured and predicted fluxes", loc="left")
    b.set_xlabel("Total UV flux     /     Eclipsed optical flux")
    fig.suptitle(
        "TIC 63082902     /     Single-temperature DA atmosphere",
        x=0.125,
        y=1.01,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    writefig(fig, root, "colors")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WORK / "thermal")
    root = p.parse_args().out
    root.mkdir(exist_ok=True, parents=True)
    checks = validate()
    aux = read(WORK / "external" / "checks.json")
    a, d = propagate(aux, root)
    checks.update(extra(aux, a, grids()[:3]))
    save(root / "consistency.json", checks)
    plot(root, a, d)


if __name__ == "__main__":
    main()

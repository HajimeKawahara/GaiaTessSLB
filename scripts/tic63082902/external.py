"""Checks of ZTF and Gaia epochs and of the absolute flux scale from sampled XP."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
from astropy.utils import iers
from astropy.table import Table
import matplotlib.pyplot as plt
from . import SID, RA, DEC, WORK, RAW
from .common import save, mad, read, position
from astropy.io import fits
from .orbit import EARTH
from .predict import (
    clock,
    posterior,
    fold,
    eval_curve,
    stratified,
    style,
    writefig,
    INK,
    GREY,
    ORANGE,
)
from .spectra import AA, BANDS, weights, primary, dust, bb

iers.conf.auto_download = False
iers.conf.auto_max_age = None
SOURCE = SkyCoord(RA * u.deg, DEC * u.deg)


def xp():
    """Integrate the calibrated, observed mean spectrum through the passbands.

    DR3 sampled flux in W/m2/nm is 100 times as large in erg/s/cm2/Angstrom.
    The red end of the TESS band needs a short extension. No UV extrapolation.
    """
    star = Table.read(RAW / "dr3_xp.vot", format="votable")
    assert len(star) == 1 and str(star["source_id"][0]) == SID
    v = np.asarray(star["flux"][0], float)
    w = np.arange(336.0, 1021.0, 2.0) * 10
    assert v.shape == w.shape and np.isfinite(v).all()
    f = 100 * v * w**2 / AA
    results = []
    for T, kind in [
        (4400, "CK04"),
        (4400, "BB"),
        (4000, "BB"),
        (4800, "BB"),
        (4400, "constant_Fnu"),
    ]:
        u0, s = primary(T)
        if kind == "constant_Fnu":
            s = np.ones(len(u0))
        if kind == "BB":
            s = bb(u0, T)
        s *= 10 ** (-0.4 * 0.09 * dust(np.clip(u0, 1260, 30000)))
        j = (w > 9150) & (w < 10000)
        sc = np.median(f[j] / np.interp(w[j], u0, s))
        a = u0 < w.min()
        b = u0 > w.max()
        ww = np.r_[u0[a], w, u0[b]]
        ff = np.r_[s[a] * sc, f, s[b] * sc]
        mat = weights(ww, 0)
        flux = mat @ ff * 1e29
        red = ww > w[-1]
        frac = (mat[:, red] @ ff[red]) / (mat @ ff)
        results.append(
            dict(
                temperature=T,
                model=kind,
                microjy=dict(zip(BANDS[2:], flux[2:])),
                red_fraction=frac[2],
            )
        )
    return results


def ultraviolet():
    surveys = {}
    for name, file in [("MIS", "galex_mis"), ("AIS", "guv")]:
        t = Table.read(RAW / f"{file}.xml", format="votable")
        row = t[np.argmin(t["_r"])]
        assert row["_r"] < 1.0
        obj = dict(
            id=str(row["objid"]),
            sep_arcsec=row["_r"],
            tile=row["tile"],
            image=row["img"],
        )
        for key in ["F", "N"]:
            mag = key + "UV" + ("mag" if name == "AIS" else "")
            f = key + "flux"
            assert abs(-2.5 * np.log10(row[f] / 3.631e9) - row[mag]) < 0.01
            obj[key + "UV"] = dict(
                mag=row[mag],
                magerr=row["e_" + mag],
                microjy=row[f],
                error=row["e_" + f],
                artifact=row[key + "afl"],
                extraction=row[key + "exf"],
            )
        surveys[name] = obj
    return surveys


def galex_archive():
    """Check the three distinct GR6 coadds. Only the short MIS exposure
    has both unflagged UV bands and a single time interval.
    """
    rows = []
    chain = posterior("no_pulse")
    observations = read(RAW / "mast/galex_cone.json")["data"]
    for row in observations:
        if row["obs_collection"] != "GALEX" or row["filters"] != "NUV":
            continue
        obsid = row["obsid"]
        t = Time(
            [row["t_min"], row["t_max"]],
            format="mjd",
            scale="utc",
            location=EarthLocation.from_geocentric(0.0, 0.0, 0.0, unit="m"),
        )
        ra, dec = position(np.mean(t.jyear))
        time = (t.tdb + t.light_travel_time(SOURCE)).jd - 2457000
        cat = fits.getdata(RAW / f"mcat_{obsid}.fits.gz", 1)
        dist = 3600 * np.hypot(
            (cat["alpha_j2000_merged"] - ra) * np.cos(np.deg2rad(dec)),
            cat["delta_j2000_merged"] - dec,
        )
        i = np.nanargmin(dist)
        assert dist[i] < 1.5
        obj = dict(
            name=row["target_name"],
            id=str(cat["ggoid_dec"][i]),
            obsid=obsid,
            sep_arcsec=dist[i],
            next_nearest_arcsec=np.sort(dist)[1],
            tile=cat["tilenum"][i],
            t_min=row["t_min"],
            t_max=row["t_max"],
            exptime=row["t_exptime"],
            btjd_start_end=time,
        )
        if np.ptp(time) < 0.1:
            dt = fold(np.mean(time), chain["t_back"], chain["period"]) * chain["period"]
            obj["days_from_secondary"] = np.quantile(dt, [0.005, 0.5, 0.995])
        for name in ["FUV", "NUV"]:

            def val(k):
                return float(cat[name.lower() + "_" + k][i])

            obj[name] = dict(
                mag=val("mag"),
                magerr=val("magerr"),
                microjy=val("flux"),
                error=val("fluxerr"),
                artifact=int(val("artifact")),
                extraction=int(val("flags")),
            )
        rows.append(obj)
    assert len(rows) == 3
    return rows


def gaia_epochs(ephem):
    P, tf, tb = ephem
    u = Table.read(RAW / "EPOCH_PHOTOMETRY.vot", format="votable")
    assert all(u["source_id"] == int(SID))
    ans = {}
    for color in ["g", "bp", "rp"]:
        epoch = np.asarray(
            u[color + "_obs_time"].filled(np.nan)
            if hasattr(u[color + "_obs_time"], "filled")
            else u[color + "_obs_time"]
        )
        k = np.isfinite(epoch)
        t = Time(epoch[k] + 2455197.5, format="jd", scale="tcb").tdb.jd - 2457000
        ans[color] = dict(
            count=len(t),
            closest_front_hr=min(abs(fold(t, tf, P))) * P * 24,
            closest_back_hr=min(abs(fold(t, tb, P))) * P * 24,
        )
    return ans


def ztf_times():
    z = pd.read_csv(RAW / "ztf.csv")
    assert z.expid.is_unique
    observatory = EarthLocation.from_geodetic(
        -116.8598 * u.deg, 33.3573 * u.deg, 1706 * u.m
    )
    tx = Time(
        z.mjd.to_numpy() + z.exptime.to_numpy() / 172800,
        format="mjd",
        scale="utc",
        location=observatory,
    )
    residual = 86400 * (
        z.hjd.to_numpy() - tx.jd - tx.light_travel_time(SOURCE, "heliocentric").value
    )
    assert np.max(abs(residual)) < 0.3
    z["btjd"] = (tx.tdb + tx.light_travel_time(SOURCE)).jd - 2457000
    z["night"] = np.floor(z.mjd - 0.5).astype(int)
    z["band"] = z.filtercode.str[-1]
    return z, dict(nraw=len(z), hjd_check_max_seconds=np.max(abs(residual)))


def differential(z, omit=None):
    """Residual median of nearby quiet objects with same filter, field and detector."""
    stars = pd.concat(
        [pd.read_csv(s) for s in sorted(RAW.glob("ztf_s*.csv")) if s.stem != omit],
        ignore_index=True,
    )
    controls = stars.loc[
        (~stars.oid.isin(z.oid.unique()))
        & (stars.catflags == 0)
        & (stars.magerr < 0.05)
    ].copy()
    g = controls.groupby("oid")
    controls["dmag"] = controls.mag - g.mag.transform("median")
    controls["median"] = g.mag.transform("median")
    controls["scatter"] = controls.groupby("oid").dmag.transform(mad)
    controls["n"] = controls.groupby("oid").mag.transform("size")
    use = (
        (controls.n >= 20)
        & (controls.scatter < 0.04)
        & (controls["median"].between(12.5, 16.3))
        & (abs(controls.dmag) < 0.12)
    )
    c = controls.loc[use]
    g = c.groupby(["expid", "ccdid", "qid", "filtercode"])
    shifted = g.dmag.agg(["median", "count", "std"])
    xy = pd.MultiIndex.from_frame(z[["expid", "ccdid", "qid", "filtercode"]])
    offset = shifted.reindex(xy)
    z["nref"] = offset["count"].fillna(0).to_numpy(int)
    z["referr"] = offset["median"].to_numpy()
    z["ref_noise"] = (offset["std"] * 1.2533 / np.sqrt(offset["count"])).to_numpy()
    return dict(
        n_field=len(stars),
        n_comparison_oids=int(c.oid.nunique()),
        n_with_3_comparisons=int((z.nref >= 3).sum()),
    )


def add_phases(z, ephem):
    P, tf, tb = ephem
    z["h"] = fold(z.btjd, tb, P) * P * 24
    z["hf"] = fold(z.btjd, tf, P) * P * 24
    z["out"] = (abs(z.h) > 2.5) & (abs(z.hf) > 2.5)
    z["in_eclipse"] = abs(z.h) < 0.75
    with np.load(WORK / "no_pulse" / "chains.npz") as chain:
        q = stratified(chain["q"], 2048)
    k = abs(z.h) < 2
    t = z.btjd.to_numpy()[k]
    ex = z.exptime.to_numpy()[k] / 86400
    overlap = np.array(
        [
            -eval_curve(row, t, ex, row[25] * EARTH, row[23] * 1.0e-6, True)
            / (row[23] * 1.0e-6)
            for row in q
        ]
    )
    z["occulted"] = 0.0
    z.loc[k, "occulted"] = np.mean(overlap, axis=0)
    assert np.array_equal(z.in_eclipse, z.occulted > 0.95)


def summarize_ztf(z, method):
    x = z.loc[z.catflags == 0].copy()
    if method.startswith("field"):
        x = x.loc[x.nref >= 3].copy()
        x["mag"] = x.mag - x.referr
        x["magerr"] = np.hypot(x.magerr, x.ref_noise)
    x["mag0"] = np.nan
    x["err"] = np.nan
    for k, d in x.groupby("oid"):
        oo = d.loc[d.out]
        if len(oo) < 12:
            continue
        med = oo.mag.median()
        if method == "field_color":
            from scipy.optimize import least_squares

            # Fit catalog color coefficient and extinction residuals on out-of-event data only.
            a = np.column_stack(
                (
                    np.ones(len(d)),
                    d.clrcoeff - d.clrcoeff.median(),
                    d.airmass - d.airmass.median(),
                )
            )
            b = least_squares(
                lambda v: a[d.out] @ v - oo.mag.to_numpy(),
                [med, 0.0, 0.0],
                loss="soft_l1",
                f_scale=0.015,
            )
            x.loc[d.index, "mag0"] = a @ b.x
        elif method.endswith("nearby"):
            reference = np.array(
                [
                    oo.loc[abs(oo.btjd - v) < 75, "mag"].median()
                    if (abs(oo.btjd - v) < 75).sum() >= 8
                    else med
                    for v in d.btjd
                ]
            )
            x.loc[d.index, "mag0"] = reference
        else:
            x.loc[d.index, "mag0"] = med
        x.loc[d.index, "err"] = np.maximum(d.magerr, mad(oo.mag))
    x = x.dropna(subset=["mag0", "err"])
    x["deficit"] = 100 * (1 - 10 ** (-0.4 * (x.mag - x.mag0)))
    x["err"] = 100 * 0.4 * np.log(10) * x.err
    bands = {}
    for name, g in x.groupby("band"):
        inecl = g.loc[g.in_eclipse]
        nights = inecl.groupby("night")
        row = dict(ngood=len(g), nobs=len(inecl), nights=nights.ngroups)
        if len(inecl):
            a = nights.deficit.mean().to_numpy()
            e = nights.err.max().to_numpy()
            # Conservative full correlation of the two measurements in a night.
            row.update(
                depth_percent=a.mean(),
                err_percent=np.sqrt(e @ e) / len(e),
                depths=a,
                scatter_se_percent=a.std(ddof=1) / np.sqrt(len(a))
                if len(a) > 1
                else None,
                min_occulted=inecl.occulted.min(),
            )
        bands[name] = row
    return bands, x


def draw(root, x):
    style()
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, b in zip(axs, ["g", "r"]):
        g = x.loc[(x.band == b) & (abs(x.h) < 6)]
        sel = g.in_eclipse
        ax.axvspan(-1, 1, color="#d5edf3", zorder=0)
        ax.axhline(0, c=GREY, ls=":", lw=1)
        ax.errorbar(
            g.h,
            g.deficit,
            g.err,
            c=INK,
            marker="o",
            ms=4.3,
            ls="",
            elinewidth=1,
            zorder=2,
        )
        ax.scatter(
            g.h[sel],
            g.raw_deficit[sel],
            facecolors="none",
            edgecolors=GREY,
            lw=0.9,
            s=42,
            zorder=3,
        )
        ax.scatter(
            g.h[sel],
            g.deficit[sel],
            c=ORANGE,
            edgecolor="white",
            lw=0.4,
            zorder=4,
            s=41,
        )
        ax.set_xlim(-6, 6)
        ax.set_xlabel("Hours from predicted eclipse")
        ax.set_title(
            "ZTF  "
            + b
            + "     /     "
            + str(sel.sum())
            + " exposures on "
            + str(g[sel].night.nunique())
            + " nights",
            loc="left",
        )
    fig.text(
        0.5,
        -0.02,
        "Open markers show the original deficits. Filled markers include the comparison-star correction.",
        fontsize=9,
        ha="center",
    )
    axs[0].set_ylabel("Flux deficit  [%]")
    writefig(fig, root, "ztf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WORK / "external")
    root = p.parse_args().out
    root.mkdir(exist_ok=True, parents=True)
    ephem = clock(posterior("no_pulse"))
    z, stats = ztf_times()
    add_phases(z, ephem)
    stats.update(differential(z))
    for method in ("oid", "nearby", "field", "field_nearby", "field_color"):
        bands, x = summarize_ztf(z, method)
        stats[method] = bands
        print(
            method,
            {
                k: (v["nobs"], v.get("depth_percent"), v.get("err_percent"))
                for k, v in bands.items()
            },
            flush=True,
        )
        if method == "oid":
            z["raw_deficit"] = x.deficit
        if method == "field":
            x.to_csv(root / "ztf_good.csv", index=False)
            x.loc[abs(x.h) < 2.5].to_csv(root / "ztf_eclipse.csv", index=False)
            draw(root, x)
    leave = {}
    for ref in sorted(RAW.glob("ztf_s*.csv")):
        z1 = z.copy()
        differential(z1, ref.stem)
        val, _ = summarize_ztf(z1, "field")
        leave[ref.stem] = [val[b]["depth_percent"] for b in ["g", "r"]]
    stats["omit_one_star_g_r"] = leave
    obj = dict(
        xp=xp(),
        gr6=galex_archive(),
        uv=ultraviolet(),
        gaia=gaia_epochs(ephem),
        ztf=stats,
        ephem=ephem,
    )
    save(root / "checks.json", obj)
    print(obj["xp"][0], obj["gaia"])


if __name__ == "__main__":
    main()

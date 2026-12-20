"""One light curve per exposure, independent Gaia epochs and Table 1 velocities."""

import csv
import numpy as np
from astropy.table import Table
from astropy.time import Time

from . import RAW, SID, SECTORS
from .common import DATA, ROCK, events, mad, read, star

REF_TCB = 2457936.875


def series(d, name):
    if name == "sap_all":
        name = "sap" if "sap" in d else "qlp"
    if name == "pipeline":
        name = "pdcsap" if "pdcsap" in d else "qlp"
    y = d[name]
    t = d[name + "_time"] if name + "_time" in d else d["t"]
    error = d[name + "_err"] if name + "_err" in d else np.ones_like(y)
    assert np.all(np.isfinite(t + y + error)) and np.all(np.diff(t) > 0)
    assert np.all(error > 0)
    # Propagate relative uncertainties, rescale the median with first differences.
    error = error * (mad(np.diff(y)) / np.sqrt(2) / np.median(error))
    return t, y, error


def bin10(t, y, dy, cad):
    """Disjoint groups of 1 or 3 cadences. Never bridge a data gap."""
    bins = int(round(600 / (86400 * cad)))
    assert bins in (1, 3)
    if bins == 1:
        return t, y, dy, np.full(t.size, cad)
    first = np.r_[0, np.nonzero(np.diff(t) > 1.5 * cad)[0] + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(t)]))
    index = start + (np.arange(len(t)) - start) // bins * bins
    _, i, n = np.unique(index, return_index=True, return_counts=True)
    return (
        np.add.reduceat(t, i) / n,
        np.add.reduceat(y, i) / n,
        np.sqrt(np.add.reduceat(dy * dy, i)) / n,
        t[i + n - 1] - t[i] + cad,
    )


def lightcurves(name="prf", width=0.55, native=False):
    rows = []
    meta = []
    skipped = []
    for m in read(DATA / "sectors.json"):
        s = m["sector"]
        cad = m["cadence"]
        if s not in SECTORS:
            assert s == 1751 and not any(e["core"] for e in m["event_coverage"])
            continue
        with np.load(DATA / f"s{s}.npz") as d:
            t, y, dy = series(d, name)
        for kind, k, c in events(t):
            x = t - c
            use = abs(x) < width
            core = x[abs(x) < 0.14]
            why = ""
            if abs(c - ROCK) < 0.25:
                why = "71543"
            elif len(core) < 0.6 * 0.28 / cad or np.diff(core).max(initial=0) > max(
                0.04, 2.5 * cad
            ):
                why = "core"
            elif min(np.sum(use & (x < -0.25)), np.sum(use & (x > 0.25))) < 10:
                why = "baseline"
            if why:
                skipped.append(dict(sector=s, cycle=k, kind=kind, center=c, reason=why))
                continue
            if native:
                tt, f, err, ex = t[use], y[use], dy[use], np.full(use.sum(), cad)
            else:
                tt, f, err, ex = bin10(t[use], y[use], dy[use], cad)
            assert min(abs(tt - ROCK)) > 0.25
            meta.append(
                dict(
                    sector=s,
                    cycle=k,
                    kind=kind,
                    center=c,
                    n=len(tt),
                    native=use.sum(),
                    error_ppm=np.median(err) * 1e6,
                )
            )
            rows.append(np.column_stack((tt, f, err, ex, tt - c)))
    arr = np.vstack(rows)
    assert len(np.unique(arr[:, 0])) == len(arr)
    index = np.cumsum(np.array([0] + [len(row) for row in rows]))
    flags = np.array([e["kind"] == "secondary" for e in meta])
    return (arr, index, flags), meta, skipped


def velocities():
    gaia = np.genfromtxt(
        RAW / "epoch_rv_valid.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )
    assert np.all(gaia["source_id"] == int(SID)) and len(
        set(gaia["transit_id"])
    ) == len(gaia)
    with (DATA / "rv_literature.csv").open() as f:
        mos = list(csv.DictReader(f))
    data = [
        [r["btjd_tdb"], r["radial_velocity_kms"], r["radial_velocity_error_kms"], 0]
        for r in gaia
    ]
    for r in mos:
        data.append(
            [
                float(r["jd"]) - 2457000,
                float(r["rv"]),
                float(r["error"]),
                {"APOGEE": 1, "NEID": 2}[r["instrument"]],
            ]
        )
    return np.array(data)


def astrometry():
    f = np.genfromtxt(
        RAW / "epoch_astrometry_af.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )
    assert np.all(f["source_id"] == int(SID))
    assert len(set(zip(f["transit_id"], f["ccd"]))) == len(f)
    f = f[f["btjd_tdb"].argsort()]
    g = star()
    time = f["btjd_tdb"]
    dt = (Time(time + 2457000, format="jd", scale="tdb").tcb.jd - REF_TCB) / 365.25
    theta = np.deg2rad(f["scan_pos_angle_deg"])
    st, ct = np.sin(theta), np.cos(theta)
    pf = f["parallax_factor_al"]
    chrom = float(Table.read(RAW / "epoch_astrometry.ecsv")["nu_eff_error"][0])
    # Numerical coordinate origin and an independent 0.02 mas bias allowance.
    y = f["centroid_pos_al_mas"] - dt * (float(g["pmra"]) * st + float(g["pmdec"]) * ct)
    y -= float(g["tentative_parallax_bias"]) * pf
    design = np.column_stack(
        [
            100 * st,
            100 * ct,
            100 * dt * st,
            100 * dt * ct,
            chrom * f["colour_factor_al"],
            0.02 * pf,
        ]
    )
    ids = f["transit_id"]
    splits = np.r_[0, 1 + np.flatnonzero(np.diff(ids)), len(f)]
    assert len(splits) - 1 == len(np.unique(ids))
    arr = np.column_stack((time, y, f["centroid_pos_error_al_mas"], ct, st, pf, design))
    assert np.isfinite(arr).all()
    return arr, splits


def observations(**kwargs):
    ps, meta, skip = lightcurves(**kwargs)
    return (*ps, velocities(), *astrometry()), meta, skip

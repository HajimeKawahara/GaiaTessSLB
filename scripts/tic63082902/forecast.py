"""Posterior timing predictions for a UV color check and second RV component.

The first clock in each row is BJD(TDB). The secondary UTC clock is only for
orientation (geocenter, builtin solar system ephemeris, known leap seconds).
No visibility or observatory constraints are imposed.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy import constants as c, units as u
from astropy.coordinates import get_body_barycentric
from astropy.time import Time, TimeDelta
from astropy.utils import iers
from numba import njit, prange

from . import WORK
from .common import position, save, table
from .predict import posterior, bounds
from .orbit import elements, relative, RSUN_AU, EARTH

iers.conf.auto_download = False


def correction(t):
    xyz = get_body_barycentric("earth", t, ephemeris="builtin").xyz.to_value(u.au)
    ra, dec = np.deg2rad(position(t.jyear))
    axis = np.array([np.cos(ra) * np.cos(dec), np.sin(ra) * np.cos(dec), np.sin(dec)])
    return TimeDelta((xyz * axis).sum(axis=0) * (u.au / c.c).to(u.s))


def geocenter(bjd):
    time = Time(bjd, format="jd", scale="tdb")
    g = time
    for _ in range(3):
        g = time - correction(g)
    err = np.max(np.abs((g + correction(g) - time).sec))
    assert err < 1.0e-4
    return g.utc, err


@njit(cache=True, parallel=True)
def contacts(q, mid, r):
    result = np.empty((len(q), 4))
    for j in prange(len(q)):
        orb = elements(q[j])
        for k in range(4):
            limit = (orb[10] + (1 if k == 0 or k == 3 else -1) * r[j] * EARTH) * RSUN_AU
            side = 1 if k >= 2 else -1
            left = 0.0
            right = 0.17
            for _ in range(32):
                dt = (left + right) / 2
                x, y = relative(mid[j] + side * dt, orb)[:2]
                if np.hypot(x, y * orb[5]) < limit:
                    left = dt
                else:
                    right = dt
            result[j, k] = side * dt
    return result


def eclipse(name, p):
    with np.load(WORK / name / "chains.npz") as z:
        q = z["q"]
    q = q.reshape(-1, q.shape[-1])
    delta = contacts(q, p["t_back"], p["rwd"]) * 1440.0
    assert (np.diff(delta, axis=1) > 0).all() and np.max(abs(delta)) < 0.167 * 1440.0
    return dict(
        contacts_min=bounds(delta),
        T14_min=bounds(delta[:, 3] - delta[:, 0]),
        totality_min=bounds(delta[:, 2] - delta[:, 1]),
        ingress_sec=bounds((delta[:, 1] - delta[:, 0]) * 60),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "forecast")
    root = parser.parse_args().out
    root.mkdir(parents=True, exist_ok=True)
    p = posterior("geometry")
    z = np.stack([p["period"], p["t_front"], p["t_back"]])
    start = Time("2026-12-20T00:00:00", scale="utc")
    stop = Time("2028-01-01T00:00:00", scale="utc")
    rows = []
    others = {k: posterior(k) for k in ("pipeline", "gaia", "common", "common_track")}
    for kind in ["back", "front"]:
        for k in range(106, 155):
            t = p["t_" + kind] + k * p["period"] + 2457000.0
            lo, a, m, b, hi = np.quantile(t, [0.025, 0.16, 0.5, 0.84, 0.975])
            row = dict(
                event="WD_eclipse" if kind == "back" else "SL_pulse",
                cycle=k,
                bjd_tdb_median=m,
                bjd_tdb_p16=a,
                bjd_tdb_p84=b,
                bjd_tdb_p025=lo,
                bjd_tdb_p975=hi,
                sigma_minutes=np.std(t, ddof=1) * 1440,
            )
            for key, q in others.items():
                y = q["t_" + kind] + k * q["period"] + 2457000.0
                row[key + "_minus_reference_min"] = 1440 * (np.median(y) - m)
            rows.append(row)
    rows.sort(key=lambda v: v["bjd_tdb_median"])
    utc, err = geocenter([r["bjd_tdb_median"] for r in rows])
    assert utc[0] < start and utc[-1] > stop
    values = []
    utc.precision = 0
    for i, r in enumerate(rows):
        if start <= utc[i] < stop:
            values.append(dict(approx_geocentric_utc=utc[i].isot, **r))
    table(root / "events.csv", values)
    label = ["period", "t_front", "t_back"]
    meta = dict(
        columns=label,
        units=["days", "BJD_TDB - 2457000", "BJD_TDB - 2457000"],
        centers={k: bounds(p[k]) for k in label},
        covariance_days2=np.cov(z),
        event_count=len(values),
        utc_inverse_error_sec=err,
        scope="Constant Kepler elements. Statistical intervals from geometry draws. Approximate UTC at Earth center. No station, weather, visibility, future leap second or dynamical drift prediction.",
        other_models="Positive differences mean later than geometry. All comparisons share exposures.",
        eclipse={},
        secondary_K_kms={},
        mass_function_solar={},
    )
    for name, q in {"geometry": p, **others}.items():
        # Absolute orbital semi-amplitude. No gravitational-redshift prediction.
        meta["secondary_K_kms"][name] = bounds(q["K"] * q["m1"] / q["m2"])
        f = (
            (1 - q["e"] ** 2) ** 1.5
            * (q["K"] * 1e3) ** 3
            * q["period"]
            * 86400
            / (2 * np.pi * c.GM_sun.value)
        )
        np.testing.assert_allclose(
            f,
            q["m2"] ** 3 * (1 - q["cosi"] ** 2) ** 1.5 / (q["m1"] + q["m2"]) ** 2,
            rtol=1.0e-5,
        )
        meta["mass_function_solar"][name] = bounds(f)
        if name in ["geometry", "common", "common_track"]:
            meta["eclipse"][name] = eclipse(name, q)
    save(root / "ephemeris.json", meta)
    print(len(values), values[0], meta["eclipse"]["common"], flush=True)


if __name__ == "__main__":
    main()

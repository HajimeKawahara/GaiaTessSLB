"""Compare the 26 Table 1 candidates to Gaia DR4. Keep Appendix A separate."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

from astropy.io import fits
from astropy.time import Time
from bs4 import BeautifulSoup
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "mceg/evidence/20261213/yamaguchi2024"
PAPER = "https://arxiv.org/html/2410.13939v2"
TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
MAST = "https://mast.stsci.edu/api/v0.1/Download/file"
# Approximate centers and widths read from Fig. 16, in days. Fit the data below.
WINDOWS = {
    "82324681": (44, 2517.16, 0.28),
    "320193438": (44, 2519.93, 0.23),
    "247719397": (44, 2507.80, 0.60),
    "61845524": (7, 1507.64, 0.54),
    "457200146": (5, 1453.98, 0.83),
    "314487191": (54, 2773.80, 0.59),
    "155813746": (7, 1501.88, 0.88),
    "468473101": (56, 2843.20, 0.40),
    "229510522": (56, 2851.90, 0.82),
    "394019762": (53, 2753.65, 0.77),
    "65191369": (7, 1498.40, 0.70),
    "247480759": (44, 2522.38, 0.26),
}
SECTORS = {
    "230114166": [*range(16, 27), 40, 41, *range(47, 61), *range(73, 82), *range(83, 87)],
    "29850601": [9, 10, 36, 63],
}
REFERENCE = 2451545.0 + 17.5 * 365.25  # J2017.5 TCB
RATE = 1 - 1.550519768e-8  # TDB/TCB
FILES = {}


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def retrieve(cache, name, url):
    path = cache / name
    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            ["curl", "-L", "-fsS", "--max-time", "120", "--retry", "2", url, "-o", str(part)], check=True
        )
        part.replace(path)
    FILES[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def catalogue(cache):
    html = retrieve(cache, "paper.html", PAPER)
    table = BeautifulSoup(html.read_bytes(), "html.parser").find("table", id="A3.T1.2")
    data = [[c.get_text(strip=True) for c in row.select("td")] for row in table.select("tr")[1:]]
    targets = {r[0]: r[1] for r in data}
    assert len(data) == len(targets) == 26 and list(targets)[:12] == list(WINDOWS)
    targets["55276301"] = "631849788720040448"  # withdrawn in Appendix A
    assert len(set(targets.values())) == 27 and all(s.isdigit() for s in targets.values())

    def query(name, table, ids, key="source_id", columns="*"):
        adql = f"SELECT {columns} FROM {table} WHERE {key} IN ({','.join(ids)})"
        form = dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", MAXREC=20000, QUERY=adql)
        path = retrieve(cache, name + ".csv", TAP + "?" + urlencode(form))
        with path.open() as f:
            reader = csv.DictReader(f)
            assert key in reader.fieldnames, path
            rows = list(reader)
        assert len(rows) < 20000 and all(r[key] in ids and None not in r.values() for r in rows)
        return rows

    cross = query("xm", "gaiadr4.dr3_neighbourhood", targets.values(), "dr3_source_id")
    matches = [r for r in cross if r["probable_match"].lower() == "true"]
    assert len(matches) == 27 and {r["dr3_source_id"] for r in matches} == set(targets.values())
    matched = {r["dr3_source_id"]: r["source_id"] for r in matches}
    assert len(set(matched.values())) == 27
    ids = list(matched.values())
    tables = {}
    for name in (
        "gaia_source",
        "nss_two_body_orbit",
        "nss_two_body_orbit_supp",
        "nss_multiple_orbits",
        "nss_multiple_orbits_supp",
        "nss_acceleration_astro",
        "nss_acceleration_astro_supp",
        "nss_non_linear_spectro",
        "nss_masses",
        "rvs_two_body_orbit",
        "all_source_rvs",
        "ap_xp",
    ):
        tables[name] = query(name, "gaiadr4." + name, ids)
    tables["dr3"] = query(
        "dr3",
        "gaiadr3.nss_two_body_orbit",
        targets.values(),
        columns="source_id,nss_solution_type,period,period_error,eccentricity,inclination,inclination_error",
    )
    for name in ("gaia_source", "all_source_rvs", "ap_xp"):
        assert len(tables[name]) == 27 and {r["source_id"] for r in tables[name]} == set(ids)
    assert all(float(r["ref_epoch"]) == 2017.5 for r in tables["gaia_source"])
    assert not any(v for k, v in tables.items() if k.endswith("_supp"))
    return targets, matched, tables


def tess(cache, tic, sector, kind="lc", column="PDCSAP_FLUX"):
    ident = tic.zfill(16)
    folders = "/".join(ident[i : i + 4] for i in range(0, 16, 4))
    uri = (
        f"mast:HLSP/tess-spoc/s{sector:04d}/target/{folders}/"
        f"hlsp_tess-spoc_tess_phot_{ident}-s{sector:04d}_tess_v1_{kind}.fits"
    )
    stem = tic if tic in WINDOWS else f"{tic}_s{sector}"
    name = stem + ("_tp" if kind == "tp" else "") + ".fits"
    path = retrieve(cache, name, MAST + "?" + urlencode({"uri": uri}))
    with fits.open(path) as f:
        assert f[0].header["TICID"] == int(tic) and f[0].header["SECTOR"] == sector
        d = f[1].data
        t = d["TIME"]
        keep = (d["QUALITY"] == 0) & np.isfinite(t)
        if kind == "tp":
            pos = np.column_stack([d["POS_CORR1"], d["POS_CORR2"]])
            keep &= np.isfinite(pos).all(axis=1)
            return t[keep], d["FLUX"][keep].astype(float), (f[2].data & 2) != 0, pos[keep]
        flux = d[column]
        keep &= np.isfinite(flux)
        return t[keep], flux[keep].astype(float)


def event(cache, tic):
    sector, center, width = WINDOWS[tic]
    t, y = tess(cache, tic, sector)
    keep = abs(t - center) < 1.7 * width
    x = (t[keep] - center) / width
    flux = (y[keep] / np.median(y[keep]) - 1) * 1e6

    def residual(p):
        mid, span, intercept, slope, amp = p
        z = (x - mid) / 0.06
        box = (np.tanh(z + span / 0.12) - np.tanh(z - span / 0.12)) / 2
        return flux - (intercept + slope * x + amp * box)

    fit = least_squares(
        residual,
        [0, 1, 0, 0, 1000],
        loss="soft_l1",
        f_scale=max(1.0, np.median(abs(np.diff(flux)))),
        bounds=([-0.35, 0.45, -1e5, -1e5, 0], [0.35, 1.6, 1e5, 1e5, 1e5]),
    )
    assert fit.success and not fit.active_mask.any()
    return center + fit.x[0] * width, fit.x[1] * width


def elements(r):
    return np.array([float(r[k]) for k in ("period", "eccentricity", "arg_periastron", "t_periastron")])


def btjd(offset):
    return Time(REFERENCE, offset, format="jd", scale="tcb").tdb.jd - 2457000.0


def conjunction(p, e, omega, tp, observed):
    # Primary moving away at the ascending node. Test an edge-on foreground companion.
    nu = np.pi / 2 - np.deg2rad(omega)
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    t = btjd(tp + p * (E - e * np.sin(E)) / (2 * np.pi))
    return t + np.rint((observed - t) / (p * RATE)) * (p * RATE)


def timing(r, observed):
    # DR4 upper triangle in column-major order, transposed to NumPy's lower triangle.
    if r["solution_type"] == "SB1":
        n, idx = 6, [1, 3, 4, 5]
    else:
        assert r["solution_type"] == "AstroSpectroSB1"
        n, idx = 14, [12, 11, 6, 13]
    corr = np.eye(n)
    corr[np.tril_indices(n, -1)] = np.fromstring(r["correlations"].strip("()"), sep=",")
    corr += np.tril(corr, -1).T
    err = np.array(
        [float(r[k + "_error"]) for k in ("period", "eccentricity", "arg_periastron", "t_periastron")]
    )
    cov = corr[np.ix_(idx, idx)] * np.outer(err, err)
    rng = np.random.default_rng(int(r["source_id"]))
    draws = rng.multivariate_normal(elements(r), cov, size=100000, check_valid="raise")
    draws = draws[(draws[:, 0] > 0) & (draws[:, 1] >= 0) & (draws[:, 1] < 1)]
    times = conjunction(*draws.T, observed)
    return conjunction(*elements(r), observed), *np.percentile(times, [16, 50, 84])


def number(row, key):
    return float(row[key]) if row.get(key) else ""


def compare(cache, out):
    targets, matched, tables = catalogue(cache)
    paths = [
        ROOT / "results/all_assessed_status.csv",
        ROOT / "results/compact_remaining_20261210/targets.csv",
    ]
    assessed = [r for p in paths for r in csv_rows(p)]
    assert len(assessed) == len({r["source_id"] for r in assessed}) == 14547
    catalog = HERE.parent / "pulse_catalog.json"
    objects = json.loads(catalog.read_text())["objects"]
    assert [r["tic_id"] for r in objects if r["tic_id"] in targets] == ["55276301"]
    fp = next(o for o in objects if o["tic_id"] == "55276301")
    assert fp["category"] == "FP" and fp["events"][0]["pattern"] == "MOVE"
    for path in [*paths, catalog]:
        FILES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows, orbits, folds = [], [], {}
    for tic, dr3 in targets.items():
        sid = matched[dr3]
        source = {
            k: [r for r in v if r["source_id"] == (dr3 if k == "dr3" else sid)]
            for k, v in tables.items()
        }
        nss = source["nss_two_body_orbit"]
        for table in ("nss_two_body_orbit", "nss_multiple_orbits"):
            for r in source[table]:
                cols = (
                    "solution_type period period_error eccentricity eccentricity_error inclination "
                    "inclination_error arg_periastron arg_periastron_error t_periastron t_periastron_error "
                    "semi_amplitude_primary semi_amplitude_primary_error gof significance flags"
                )
                orbits.append(
                    dict(tic=tic, source_id=sid, table=table, **{k: r.get(k, "") for k in cols.split()})
                )
        priority = [
            "AstroSpectroSB1",
            "Orbital",
            "OrbitalAlternative",
            "OrbitalPoorlyConstrained",
            "SB1",
        ]
        main = min(nss, key=lambda r: priority.index(r["solution_type"]), default={})
        rv = next((r for r in nss if r["semi_amplitude_primary"]), {})
        acc = next(iter(source["nss_acceleration_astro"]), {})
        old = next(iter(source["dr3"]), {})
        mass = next(iter(source["nss_masses"]), {})
        stats = source["all_source_rvs"][0]
        ap = source["ap_xp"][0]
        kind = main.get("solution_type", acc.get("solution_type", "none"))
        b = ""
        if main.get("inclination"):
            p, e, _, _ = elements(main)
            a = (float(ap["mass_flame"]) * (p / 365.25) ** 2) ** (1 / 3)
            b = (
                a
                * (1 - e)
                * abs(np.cos(np.deg2rad(float(main["inclination"]))))
                / (0.00465047 * float(ap["radius_flame"]))
            )
        mid = width = tc = q16 = q50 = q84 = dt = ""
        if tic in WINDOWS:
            mid, width = event(cache, tic)
        elif tic == "55276301":
            mid = fp["epoch_btjd"]
        if mid != "" and rv:
            tc, q16, q50, q84 = timing(rv, mid)
            dt = mid - tc
        if tic in SECTORS:
            folds[tic] = rv
        data = dict(
            tic=tic,
            sample="Appendix A" if tic == "55276301" else "Table 1",
            dr3_id=dr3,
            dr4_id=sid,
            dr3_period_d=number(old, "period"),
            dr4_type=kind,
            period_d=number(main, "period"),
            period_error_d=number(main, "period_error"),
            e=number(main, "eccentricity"),
            i_deg=number(main, "inclination"),
            i_error_deg=number(main, "inclination_error"),
            b_floor=b,
            rv_period_d=number(rv, "period"),
            K1_kms=number(rv, "semi_amplitude_primary"),
            mass_method=mass.get("combination_method", ""),
            m2_msun=mass.get("m2", ""),
            m2_lower_msun=mass.get("m2_lower", ""),
            m2_upper_msun=mass.get("m2_upper", ""),
            rv_range_robust_kms=stats["rv_amplitude_robust"],
            rv_gof=stats["rv_renormalised_gof"],
            sector=WINDOWS[tic][0] if tic in WINDOWS else (45 if tic == "55276301" else ""),
            pulse_btjd=mid,
            width_d=width,
            foreground_btjd=tc,
            pulse_minus_foreground_d=dt,
            foreground_p16=q16,
            foreground_p50=q50,
            foreground_p84=q84,
            in_selections_1_2=int(any(r["source_id"] == sid for r in assessed)),
        )
        rows.append(
            {k: round(v, 6) if isinstance(v, (float, np.floating)) else v for k, v in data.items()}
        )
    sample = rows[:-1]
    assert sum(r["dr3_period_d"] != "" for r in sample) == 4
    assert sum(r["period_d"] != "" for r in sample) == 14
    assert sum(r["i_deg"] != "" for r in sample) == 11
    assert sum(r["dr4_type"] == "JerkColour" for r in sample) == 3
    assert sum(r["in_selections_1_2"] for r in sample) == 0 and rows[-1]["in_selections_1_2"]
    assert all(r["b_floor"] > 13 for r in sample if r["i_deg"] != "")
    write_rows(out / "candidates.csv", rows)
    write_rows(out / "orbits.csv", orbits)
    return rows, folds


def phase(t, p, epoch):
    return ((t - epoch) / p + 0.5) % 1 - 0.5


def fold(cache, tic, rv):
    data = []
    for sector in SECTORS[tic]:
        t, y = tess(cache, tic, sector)
        y = (y / np.median(y) - 1) * 1e6
        if np.median(abs(np.diff(y))) > 1000:
            assert (tic, sector) == ("230114166", 17)
            continue
        data.append((t, y, np.full(len(t), sector)))
    t, y, s = (np.concatenate(a) for a in zip(*data))
    p, e, w, tp = elements(rv)
    t0 = conjunction(p, e, w, tp, t.mean())
    phi = phase(t, p * RATE, t0)
    peri = phase(btjd(tp), p * RATE, t0)
    edges = np.linspace(-0.5, 0.5, 101)
    mids = (edges[1:] + edges[:-1]) / 2
    groups = [(16, 26), (40, 60), (73, 86)] if tic == "230114166" else [(9, 63)]
    lines, results = [], []
    for lo, hi in groups:
        mask = (s >= lo) & (s <= hi)
        med = np.array([np.median(y[mask & (phi >= a) & (phi < b)]) for a, b in zip(edges, edges[1:])])
        assert np.all(np.isfinite(med))
        lines.append((f"S{lo}–{hi}" if len(groups) > 1 else "S9, S10, S36, S63", med))
        results.append(
            dict(
                sectors=sorted(map(int, set(s[mask]))),
                n=int(mask.sum()),
                peak_bin_phase=round(mids[med.argmax()], 3),
                peak_ppm=round(med.max(), 2),
                near_conjunction_ppm=round(np.median(y[mask & (abs(phi) < 0.01)]), 2),
            )
        )
    stats = dict(phase_periastron=round(peri, 6), phases=results)
    if tic == "230114166":
        # Cross-check the repeating PDCSAP feature in the original aperture photometry.
        contrasts = {}
        for sector in sorted(set(s)):
            t_sap, flux = tess(cache, tic, sector, column="SAP_FLUX")
            sap = (flux / np.median(flux) - 1) * 1e6
            ph = phase(t_sap, p * RATE, t0)
            peak = sap[abs(ph - 0.13) < 0.02]
            front = sap[abs(ph) < 0.02]
            if min(len(peak), len(front)) >= 9:
                contrasts[str(sector)] = round(np.median(peak) - np.median(front), 2)
        stats["sap_peak_minus_conjunction_ppm"] = contrasts
    return mids, lines, stats


def plot(cache, out, rows, folds):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#15314a",
            "axes.labelcolor": "#15314a",
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.0), sharex=True)
    results = {}
    for ax, (tic, rv) in zip(axes, folds.items()):
        x, lines, stats = fold(cache, tic, rv)
        results[tic] = stats
        ax.set_title(
            f"TIC {tic}     P = {float(rv['period']):.5f} d     e = {float(rv['eccentricity']):.3f}",
            loc="left",
            fontsize=11,
            weight="bold",
            pad=10,
        )
        ax.axhline(0, color="#d2dce0", lw=0.8)
        ax.axvline(0, color="#243549", lw=1.3, ls="--")
        ax.axvline(stats["phase_periastron"], color="#b63326", lw=1.5, ls=":")
        for (name, med), col in zip(lines, ["#2066a4", "#159084", "#b77313"]):
            ax.plot(x, med, color=col, lw=1.6, label=name)
        ax.set_ylabel("PDCSAP (ppm)")
        ax.set_xlim(-0.5, 0.5)
        ax.set_xticks(np.arange(-5, 6) / 10)
        ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=len(lines))
        ax.set_ylim((-550, 1250) if tic == "230114166" else (-600, 780))
    axes[-1].set_xlabel("Orbital phase from predicted foreground conjunction")
    fig.legend(
        handles=[
            Line2D([], [], ls="--", color="#243549", label="Foreground conjunction at 90° inclination"),
            Line2D([], [], ls=":", color="#b63326", label="Periastron"),
        ],
        ncol=2,
        loc="upper center",
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2)
    fig.savefig(out / "phase.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(2, 7, figsize=(11, 4.65))
    for ax, tic in zip(axes, ["247719397", "247480759"]):
        row = next(r for r in rows if r["tic"] == tic)
        t, f, ap, pointing = tess(cache, tic, 44, "tp")
        u = (t - row["pulse_btjd"]) / row["width_d"]
        use = (abs(u) < 3) & np.isfinite(f).all(axis=(1, 2))
        u, f = u[use], f[use]
        side = abs(u) > 1.4
        design = np.column_stack([np.ones(len(u)), u, pointing[use]])
        y = f.reshape(len(u), -1)
        diff = (y - design @ np.linalg.lstsq(design[side], y[side], rcond=None)[0]).reshape(f.shape)
        diff -= np.median(diff, axis=(1, 2))[:, None, None]
        for a, mid in zip(ax, np.arange(-3, 4) * 0.32):
            img = diff[abs(u - mid) < 0.16].mean(axis=0)
            a.imshow(img, origin="lower", vmin=-4, vmax=4, cmap="RdBu_r", interpolation="nearest")
            a.contour(ap, [0.5], colors="#178069", linewidths=0.9)
            a.set_title(f"{mid*row['width_d']*24:+.1f} h" if mid else "Pulse center", fontsize=10)
            a.set_xticks([])
            a.set_yticks([])
            for spine in a.spines.values():
                spine.set_visible(False)
        ax[0].set_ylabel(f"TIC {tic}", fontsize=9, weight="bold")
    fig.suptitle(
        "TESS Sector 44    /    Difference images relative to each pulse center", weight="bold", y=0.99
    )
    fig.text(
        0.5,
        0.02,
        "Red shows excess flux, blue shows a deficit (±4 electrons/s per pixel). Green marks the aperture.",
        ha="center",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.045, right=0.993, top=0.865, bottom=0.09, hspace=0.39, wspace=0.045)
    fig.savefig(out / "pixels.png", dpi=165)
    plt.close(fig)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Gaia and TESS download directory")
    parser.add_argument("output", type=Path, help="New directory for the comparison")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True)
    rows, folds = compare(args.cache, args.output)
    phase_checks = plot(args.cache, args.output, rows, folds)
    record = {
        "paper": PAPER,
        "gaia": TAP,
        "tess": MAST,
        "phase_checks": phase_checks,
        "input_sha256": FILES,
    }
    (args.output / "evidence.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")

"""Numerical source for the three-page companion to the TIC 52869343 report.

The selections are all local to TIC 63082902. Use the common DA posterior
for both Figures 2 and 3 and every percentile in the parameter table.
The temperature and log gravity of the primary enter the beaming calculation
as fixed reference settings and are not presented as fitted quantities.
"""

import argparse
from pathlib import Path
import csv
import itertools

import numpy as np
from . import WORK, SECTORS, TIC, SID
from .common import read, save, table, DATA, RAW, ROCK, star
from .inputs import series, bin10, observations
from .orbit import EARTH, TAU, AU_KMS, GM
from .model import args, keys
from .predict import clock, stratified, posterior, fold
from .joint_plot import project, light_bins
from .phase import coefficients, model

STEM = "tic63082902"
BOOT = 20000
SEED = 63082902


def quantiles(x):
    return np.quantile(x, [0.16, 0.50, 0.84], axis=0)


def common_draws():
    definition = read(WORK / "common/model.json")
    assert definition["name"] == "common" and definition["phot"] == "prf"
    assert definition["occulting_equals_emitting"] and not definition["constrained"]
    obs, meta, _ = observations(name="prf")
    # Reuse only the orbit and photometry operator. Translate the two
    # sampled log coordinates to their actual per-draw light fractions.
    # No new priors or likelihood terms are applied.
    p = posterior("common")
    with np.load(WORK / "common/chains.npz") as z:
        q = z["q"].copy()
    assert list(keys("geometry"))[:23] == definition["keys"][:23]
    assert q.shape == (16, 4000, 26)
    np.testing.assert_allclose(q[:, :, 25].ravel(), p["rwd"], rtol=1e-12)
    np.testing.assert_allclose(np.exp(q[:, :, 23].ravel()), p["T2"], rtol=1e-12)
    np.testing.assert_allclose(np.exp(q[:, :, 24].ravel()), p["XP_scale"], rtol=1e-12)
    q[:, :, 23] = p["d_ppm"].reshape(q.shape[:2])
    q[:, :, 24] = p["G_fraction"].reshape(q.shape[:2])
    np.testing.assert_allclose(
        p["F_TESS"]
        * 1.0e6
        / (p["XP_scale"] * definition["conditioning"]["TESS"] * (1 + p["third"])),
        p["d_ppm"],
        rtol=1e-11,
    )
    np.testing.assert_allclose(p["peak"], p["lens"] + p["shadow"], atol=1e-9)
    d = p["d_ppm"] * 1.0e-6
    np.testing.assert_allclose(d / (1 / (1 + p["third"]) - d), p["T_ratio"], rtol=1e-11)
    p["mass_function"] = (
        p["period"] * (p["K"] / AU_KMS) ** 3 * (1 - p["e"] ** 2) ** 1.5 / (TAU * GM)
    )
    np.testing.assert_allclose(
        p["mass_function"],
        (p["m2"] * np.sqrt(1 - p["cosi"] ** 2)) ** 3 / (p["m1"] + p["m2"]) ** 2,
        rtol=1e-12,
    )
    p["G_ratio_ppm"] = 1.0e6 * p["G_fraction"] / (1 - p["G_fraction"])
    p["T_ratio_ppm"] = 1.0e6 * p["T_ratio"]
    p["rwd_solar"] = p["rwd"] * EARTH
    p["third_pct"] = p["third"] * 100
    for k, factor in {
        "phot": 1.0e6,
        "red": 1.0e6,
        "gaia": 1,
        "ext": 1,
        "white": 1.0e3,
        "transit": 1.0e3,
        "tau": 1,
    }.items():
        p["noise_" + k] = np.exp(p["ln_" + k]) * factor
    np.testing.assert_allclose(p["rwd"] / p["r_model"], p["radius_ratio"], rtol=1e-12)
    with (WORK / "common/summary.csv").open() as f:
        for r in csv.DictReader(f):
            np.testing.assert_allclose(
                quantiles(p[r["name"]]),
                [float(r[k]) for k in ("p16", "median", "p84")],
                rtol=1e-10,
                atol=1e-10,
            )
    return q, p, meta, args("geometry", obs)


def localization(root):
    loc = read(WORK / "pixels/pixels.json")
    out = []
    with (
        (WORK / "pixels/centroids.csv").open() as f,
        np.load(WORK / "pixels/differences.npz") as images,
    ):
        for row in csv.DictReader(f):
            if row["kind"] != "primary":
                continue
            pos = np.array([float(row[k]) for k in ("east", "north")])
            sims = images[row["tag"] + "_mocks"][:, 1:3]
            assert sims.shape == (67, 2)
            center = np.median(sims, axis=0)
            d = np.linalg.norm(pos - center)
            r95 = np.quantile(np.linalg.norm(sims - center, axis=1), 0.95)
            out.append(
                dict(
                    tag=row["tag"],
                    sector=int(row["sector"]),
                    cycle=int(row["cycle"]),
                    east=pos[0],
                    north=pos[1],
                    displacement=np.linalg.norm(pos),
                    distance_to_mock_median=d,
                    mock95=r95,
                    inside=d <= r95,
                )
            )
    mean = np.mean([[row["east"], row["north"]] for row in out], axis=0)
    np.testing.assert_allclose(loc["primary"]["mean"], mean)
    assert len(out) == loc["primary"]["n"] == 8
    table(root / "positions.csv", out)
    return dict(
        count=len(out),
        mean=mean,
        within95=sum(r["inside"] for r in out),
        maximum=max(r["displacement"] for r in out),
        stack=loc["primary"]["stack"]["radius"],
    )


def orbit_products(root):
    q, p, meta, settings = common_draws()
    eph = clock(p)
    scene = project(q, settings, meta, eph, 512)
    assert (
        len(scene["time"]) == 2927
        and len(scene["adata"]) == 77
        and len(scene["vtime"]) == 51
    )
    assert (np.diff(scene["atime"]) > 0).all()
    assert scene["lc"].shape == (5, 4, 451)
    assert scene["lc"][2, 0].max() > 0 and scene["lc"][2, 3].min() < 0
    assert np.array_equal(np.bincount(scene["inst"]), [33, 3, 15])
    table(root / "joint_bins.csv", light_bins(scene))
    np.savez_compressed(root / "joint_da.npz", **scene)
    terms = {k: quantiles(v) for k, v in p.items()}
    table(
        root / "posterior.csv",
        [dict(name=k, p16=r[0], median=r[1], p84=r[2]) for k, r in terms.items()],
    )
    priors = read(WORK / "common/model.json")
    other = {}
    for mode in (
        "geometry",
        "pipeline",
        "common_pipeline",
        "common_flexible",
        "common_track",
    ):
        with (WORK / mode / "summary.csv").open() as f:
            other[mode] = {
                a["name"]: {k: float(a[k]) for k in ("p16", "median", "p84", "p95")}
                for a in csv.DictReader(f)
                if a["name"]
                in ("m1", "m2", "rwd", "T2", "d_ppm", "peak", "radius_ratio")
            }
    with (WORK / "signal/signals.csv").open() as f:
        signed = {
            a["kind"]: {k: float(a[k]) for k in ("amp", "se", "positive", "n")}
            for a in csv.DictReader(f)
            if a["extraction"] == "prf"
            and a["OU"] == "True"
            and a["native"] == "False"
            and float(a["box_hours"]) == 0
            and float(a["width"]) == 0.55
            and int(a["degree"]) == 2
            and float(a["shift"]) == 0
        }
    check = read(WORK / "common/diagnostics.json")
    gaia = star()
    tic = read(RAW / "mast/tic.json")["data"][0]
    assert str(tic["ID"]) == TIC and str(tic["GAIA"]) == SID
    stats = dict(
        model="common",
        tic=TIC,
        gaia=SID,
        G=float(gaia["phot_g_mean_mag"]),
        T=float(tic["Tmag"]),
        amplitude_draws=len(p["period"]),
        joint_draws=512,
        phase_draws=256,
        samples_per_chain=4000,
        clock=eph,
        diagnostics=check,
        signed=signed,
        AL_rms_mas=np.sqrt(np.mean(scene["ares"] ** 2)),
        fig2_peak=scene["lc"][2, 0].max(),
        fig2_eclipse=-scene["lc"][2, 3].min(),
        gaussian_XP=priors["scale_width"],
        Av=priors["Av"],
        fuv=priors["fuv"],
        other=other,
        positions=localization(root),
    )
    save(root / "orbit.json", stats)
    return q, eph


def make_block(sector, t, values, sigma, cad):
    """Apply the same gap-aware ten-minute grouping to every column."""
    keep = abs(t - ROCK) > 0.25
    y = {}
    for name, v in values.items():
        tt, yy, ee, ex = bin10(t[keep], v[keep], sigma[keep], cad)
        y[name] = yy * 1.0e6
    return dict(
        sector=sector, t=tt, ex=ex, err=ee * 1.0e6, values=y, native=int(keep.sum())
    )


def datasets():
    sap, matched, custom = [], [], []
    for m in read(DATA / "sectors.json"):
        sector = m["sector"]
        if sector not in SECTORS:
            continue
        cad = m["cadence"]
        with np.load(DATA / f"s{sector}.npz") as d:
            t, y, e = series(d, "sap_all")
            sap.append(make_block(sector, t, dict(sap=y), e, cad))
            tp = d["t"]
            apertures = {k: d[k] for k in ("prf", "ap12", "ap16", "ap20", "profile")}
            # Sky amplitude only enters an optional background regression.
            apertures["sky"] = d["sky"] - np.median(d["sky"])
            custom.append(make_block(sector, tp, apertures, series(d, "prf")[2], cad))
            i = np.minimum(np.searchsorted(tp, t - 1 / 86400), len(tp) - 1)
            ok = abs(tp[i] - t) < 1 / 86400
            assert np.unique(i[ok]).size == ok.sum()
            values = {"sap": y[ok], **{k: v[i[ok]] for k, v in apertures.items()}}
            matched.append(make_block(sector, t[ok], values, e[ok], cad))
    assert all(
        [b["sector"] for b in group] == list(SECTORS)
        for group in (sap, matched, custom)
    )
    assert sum(len(b["t"]) for b in sap) == 15075
    assert sum(b["native"] for b in sap) == 26449
    return dict(sap=sap, matched=matched, custom=custom)


def gaussian_projection(block, arr, mask, degree=1, sky=False):
    """Whiten first. Project response and four templates off identical columns."""
    t = block["t"]
    basis = np.vander((t - t.mean()) / np.ptp(t), degree + 1, increasing=True)
    if sky:
        bkg = block["values"]["sky"]
        basis = np.column_stack((basis, (bkg - bkg.mean()) / bkg.std()))
    w = 1 / block["err"][mask, None]
    X = basis[mask] * w
    Y = arr[mask] * w
    return Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]


def mask_for(b, eph, half_width):
    P, tf, tb = eph
    if not half_width:
        return np.ones(len(b["t"]), dtype=bool)
    return (
        np.minimum(abs(fold(b["t"], tf, P)), abs(fold(b["t"], tb, P))) * P
        > half_width + b["ex"] / 2
    )


def pooled(group, col, eph, amp, half_width=1.0, degree=1, sky=False):
    """Common harmonics, sector-specific trends, whole-sector uncertainty."""
    mats = []
    scores = []
    rows = []
    ref = []
    for b in group:
        keep = mask_for(b, eph, half_width)
        z = np.column_stack((b["templates"], b["values"][col]))
        x = gaussian_projection(b, z, keep, degree, sky)
        mat = x.T @ x
        mats.append(mat)
        r = x[:, 0] - x[:, 1:4] @ np.linalg.lstsq(x[:, 1:4], x[:, 0], rcond=None)[0]
        u, v = r @ x[:, -1], r @ r
        scores.append((u, v))
        coeff = np.linalg.solve(mat[:4, :4], mat[:4, 4])
        np.testing.assert_allclose(u / v, coeff[0], atol=1e-7)
        rows.append(
            dict(
                sector=b["sector"],
                n=int(keep.sum()),
                beam=u / v,
                information=v,
                ellip=coeff[2],
            )
        )
        ref.append(x[:, :4].T @ (x[:, 0] * amp[0] + x[:, 2] * amp[1]))
    mats = np.array(mats)

    def solve(g):
        return np.linalg.solve(g[..., :4, :4], g[..., :4, 4:])[..., 0]

    info = mats.sum(axis=0)
    v = solve(info)
    n = len(group)
    rng = np.random.default_rng(SEED)
    ix = rng.integers(n, size=(BOOT, n))
    boots = solve(mats[ix].sum(axis=1))
    leave = solve(info - mats)
    np.testing.assert_allclose(
        np.linalg.solve(info[:4, :4], np.sum(ref, axis=0)),
        [amp[0], 0.0, amp[1], 0.0],
        atol=1e-7,
    )
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    a, w = np.array(scores).T

    def sign_test(value):
        parts = a - w * value
        all_scores = signs @ parts
        eps = np.max(abs(all_scores)) * 1.0e-10
        return dict(
            upper=np.sum(all_scores >= parts.sum() - eps),
            two_sided=np.sum(abs(all_scores) >= abs(parts.sum()) - eps),
            total=len(signs),
        )

    return dict(
        n=sum(k["n"] for k in rows),
        sector_rows=rows,
        coef=v,
        bootstrap_se=np.std(boots, axis=0, ddof=1),
        bootstrap95=np.quantile(boots, [0.025, 0.975], axis=0),
        leave_sector=leave,
        jackknife_se=np.std(leave, axis=0) * np.sqrt(n - 1),
        positive=np.sum(a > 0),
        sign_null=sign_test(0.0),
        sign_prediction=sign_test(amp[0]),
        mask_days=half_width,
        order=degree,
        background=sky,
        flux=col,
    )


def folded(group, col, eph, nbin, amp):
    """Equal sector weights in each bin. Place a bin centre at primary phase 0."""
    total = []
    expected = []
    counts = []
    for b in group:
        keep = mask_for(b, eph, 0.0)
        z = np.column_stack((b["templates"], b["values"][col]))
        d = gaussian_projection(b, z, keep) * b["err"][:, None]
        v = np.column_stack((d, b["model"].sum(axis=1)))
        ix = (
            np.floor((b["t"] - eph[1]) / eph[0] * nbin + 0.5).astype(int) + nbin // 2
        ) % nbin
        w = b["err"] ** -2
        tab = np.zeros((nbin, v.shape[1]))
        np.add.at(tab, ix, v * w[:, None])
        den = np.bincount(ix, weights=w, minlength=nbin)
        val = np.divide(
            tab, den[:, None], out=np.full_like(tab, np.nan), where=den[:, None] > 0
        )
        total.append(val[:, :5])
        expected.append(val[:, -1])
        counts.append(np.bincount(ix, minlength=nbin))
    matrices = np.array(total)
    expected = np.array(expected)
    delta = matrices[:, :, -1] - expected
    contributing = np.isfinite(delta).sum(axis=0)
    assert min(contributing) >= 3
    data = np.nanmean(matrices[:, :, -1], axis=0)
    pred = np.nanmean(expected, axis=0)
    error = np.nanstd(delta, axis=0, ddof=1) / np.sqrt(contributing)
    np.testing.assert_allclose(data - pred, np.nanmean(delta, axis=0), atol=1.0e-9)
    out = dict(
        phase=np.arange(nbin) / nbin - 0.5,
        data=data,
        residual=data - pred,
        model=pred,
        error=error,
        n_sector=contributing,
        n=np.sum(counts, axis=0),
    )
    assert out["n"].sum() == sum(len(b["t"]) for b in group)

    def estimate(a):
        m = np.nanmean(a, axis=0)
        return np.linalg.lstsq(
            np.column_stack((m[:, :4], np.ones(nbin))), m[:, 4], rcond=None
        )[0]

    v = estimate(matrices)
    tests = np.array(
        [estimate(np.delete(matrices, i, axis=0)) for i in range(len(group))]
    )
    inj = np.array([amp[0], 0.0, amp[1], 0.0, 0.0])
    add = matrices.copy()
    add[:, :, 4] += add[:, :, :4] @ inj[:4]
    np.testing.assert_allclose(estimate(add) - v, inj, rtol=0, atol=1e-7)
    return [dict(zip(out, x)) for x in zip(*out.values())], dict(
        coef=v,
        leave_sector=tests,
        jackknife_se=tests.std(axis=0) * np.sqrt(len(group) - 1),
    )


def phase_products(root, q, eph):
    co = coefficients()
    b1, b2 = co["star"], co["wd"]
    samples = stratified(q, 256)
    phase = np.linspace(-0.5, 0.5, 1001)
    t = eph[1] + phase * eph[0]
    curve, ab, ae = map(
        np.asarray, zip(*(model(x, t, np.zeros_like(t), b1, b2) for x in samples))
    )
    mean = curve.mean(axis=0)
    assert mean[0, 750] > 0 > mean[0, 250] and mean[1, 500] < 0
    amp = [ab.mean(), ae.mean()]
    np.savez_compressed(
        root / "intrinsic.npz",
        phase=phase,
        components=mean,
        band=np.quantile(curve.sum(axis=1), [0.16, 0.84], axis=0),
        ab=ab,
        ae=ae,
    )
    data = datasets()
    # Each block uses one common window for all its flux columns.
    cache = {}
    selection = []
    for key, group in data.items():
        for b in group:
            t = b["t"]
            sample_times = (t.tobytes(), b["ex"].tobytes())
            if sample_times not in cache:
                sums = np.zeros((2, len(t)))
                for row in samples:
                    sums += model(row, t, b["ex"], b1, b2)[0]
                cache[sample_times] = (sums / len(samples)).T
            b["model"] = cache[sample_times]
            phi = 2 * np.pi * (t - eph[1]) / eph[0]
            b["templates"] = np.column_stack(
                (
                    b["model"][:, 0] / amp[0],
                    np.cos(phi),
                    b["model"][:, 1] / amp[1],
                    np.sin(2 * phi),
                )
            )
            selection.append(
                dict(
                    selection=key,
                    sector=b["sector"],
                    native=b["native"],
                    binned=len(t),
                    masked=mask_for(b, eph, 1.0).sum(),
                )
            )
    table(root / "selection.csv", selection)
    results = dict(
        sap_all=pooled(data["sap"], "sap", eph, amp, 0.0),
        sap_masked=pooled(data["sap"], "sap", eph, amp),
        sap_close=pooled(data["sap"], "sap", eph, amp, 0.12),
        sap_quadratic=pooled(data["sap"], "sap", eph, amp, degree=2),
        matched_background=pooled(data["matched"], "sap", eph, amp, sky=True),
    )
    for key in ("matched", "custom"):
        for col in data[key][0]["values"]:
            if col == "sky":
                continue
            results[key + "_" + col] = pooled(data[key], col, eph, amp)
    matched = {v["n"] for k, v in results.items() if k.startswith("matched_")}
    assert len(matched) == 1
    summary = []
    for name, r in results.items():
        summary.append(
            dict(
                name=name,
                n=r["n"],
                beam=r["coef"][0],
                boot_se=r["bootstrap_se"][0],
                ellip=r["coef"][2],
                ellip_boot_se=r["bootstrap_se"][2],
                leave_min=r["leave_sector"][:, 0].min(),
                leave_max=r["leave_sector"][:, 0].max(),
                npositive=r["positive"],
                n_ge=r["sign_null"]["upper"],
                combinations=r["sign_null"]["total"],
            )
        )
    table(root / "amplitudes.csv", summary)
    fold_est = {}
    for key, col in [("sap", "sap"), ("custom", "ap16")]:
        for n in [220, 44]:
            name = f"{key}_{n}"
            rows, fold_est[name] = folded(data[key], col, eph, n, amp)
            table(root / (name + ".csv"), rows)
    save(
        root / "beaming.json",
        dict(
            model="common",
            sector_bootstraps=BOOT,
            seed=SEED,
            clock=eph,
            columns=[
                "beaming",
                "cosine",
                "ellipsoidal",
                "second sine",
                "offset in folded analysis only",
            ],
            beam=quantiles(ab),
            ellip=quantiles(ae),
            mean=amp,
            coefficients=co,
            convention="Intrinsic binary amplitudes in ppm. Remove independent sector trends. Use a common four-term orbital fit and a mask of ±1 d around both predicted conjunctions, including intersecting exposures. No phase likelihood.",
            weights="First differences for per-sector scales. Matched series use the SAP weights. All custom apertures use PRF weights. Folds weight contributing sectors equally.",
            folds=fold_est,
            tests=results,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "comparison")
    parser.add_argument("--phase-only", action="store_true")
    args0 = parser.parse_args()
    root = args0.out
    root.mkdir(exist_ok=True, parents=True)
    if args0.phase_only:
        q, p, _, _ = common_draws()
        eph = clock(p)
    else:
        q, eph = orbit_products(root)
    phase_products(root, q, eph)


if __name__ == "__main__":
    main()

"""Offline replay and independent numerical checks of the three-page report.

Invoke with the fit Python from the repository root. Emit a JSON receipt on stdout.
No original measurements, archived objects or published plates are changed.
"""

from pathlib import Path
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from astropy.constants import c, R_earth, R_sun

from . import WORK, EVID
from .replay import files, stage, digest, records, read


def published(name):
    p = Path(name)
    return (EVID if p.stem == "tic63082902_report" else EVID / "comparison") / p.name


def compare_prints(folder, env):
    """Recompile directly from the delivered four PDF plates, independently of the chains."""
    path = folder / "typeset"
    (path / "comparison").mkdir(parents=True)
    target = "tic63082902_report"
    for plate in (EVID / "comparison").glob("*.pdf"):
        shutil.copyfile(plate, path / "comparison" / plate.name)
    assert len(list((path / "comparison").glob("*.pdf"))) == 4
    shutil.copyfile(EVID / (target + ".tex"), path / (target + ".tex"))
    for _ in range(2):
        subprocess.run(
            [
                "pdflatex",
                "-no-shell-escape",
                "-halt-on-error",
                "-interaction=nonstopmode",
                target + ".tex",
            ],
            cwd=path,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    pdf = path / (target + ".pdf")
    info = subprocess.check_output(["pdfinfo", pdf], text=True)
    assert (
        next(x.split()[-1] for x in info.splitlines() if x.startswith("Pages:")) == "3"
    )

    def raster(fn, i):
        return subprocess.check_output(
            ["pdftoppm", "-f", str(i), "-l", str(i), "-r", "160", fn]
        )

    for i in (1, 2, 3):
        assert raster(pdf, i) == raster(EVID / pdf.name, i)
    return 3


def stage_check(tmp):
    dest = tmp / "trial"
    n = stage("comparison", dest)
    cmd = "NUMBA_NUM_THREADS=8 bash scripts/tic63082902/brief_report.sh"
    start, finish = records("comparison")
    assert start["command"] == cmd and len(start["inputs"]) == n
    env = dict(
        os.environ,
        PYTHONPATH="",
        PYTHONNOUSERSITE="1",
        TMPDIR=str(tmp),
        FIT_PY=sys.executable,
        NUMBA_NUM_THREADS="8",
        TZ="UTC",
    )
    subprocess.run(
        ["bash", "scripts/tic63082902/brief_report.sh"],
        cwd=dest,
        env=env,
        stdout=sys.stderr,
        check=True,
    )
    for name, h in files("comparison", outputs=True).items():
        assert digest(dest / name) == digest(published(name)) == h, name
    pages = compare_prints(tmp, env)
    return dict(
        input_hashes=n,
        output_hashes=len(finish["outputs"]),
        pages_recompiled_160dpi=pages,
        trial_id=start["trial_id"],
        pdf_sha256=digest(EVID / "tic63082902_report.pdf"),
    )


def check_table():
    """Match every displayed percentile to a fresh calculation from stored draws."""
    from .brief_report import GROUPS
    from .predict import posterior

    draws = posterior("common")
    cos2 = draws["cosi"] ** 2
    draws["mass_function"] = (
        draws["m2"] ** 3 * (1 - cos2) ** 1.5 / (draws["m1"] + draws["m2"]) ** 2
    )
    draws["G_ratio_ppm"] = 1e6 / (1 / draws["G_fraction"] - 1)
    draws["T_ratio_ppm"] = (
        1e6 * draws["d_ppm"] / (1e6 / (1 + draws["third"]) - draws["d_ppm"])
    )
    draws["rwd_solar"] = draws["rwd"] * (R_earth / R_sun).value
    draws["third_pct"] = 100 * draws["third"]
    draws["radius_ratio"] = draws["rwd"] / draws["r_model"]
    for name in ("phot", "red", "gaia", "ext", "white", "transit", "tau"):
        unit = (
            1e6
            if name in ("phot", "red")
            else 1e3
            if name in ("white", "transit")
            else 1
        )
        draws["noise_" + name] = np.exp(draws["ln_" + name]) * unit
    with (EVID / "comparison/posterior.csv").open() as f:
        post = {
            r["name"]: [float(r[x]) for x in ("p16", "median", "p84")]
            for r in csv.DictReader(f)
        }
    src = (EVID / "tic63082902_report.tex").read_text()
    n = 0
    for group in GROUPS.values():
        for key, title, unit, digits in group:
            quant = np.percentile(draws[key], [16, 50, 84])
            np.testing.assert_allclose(quant, post[key], rtol=1e-12)
            line = next(
                line
                for line in src.splitlines()
                if line.startswith(title + " & " + unit + " & ")
            )
            vals = [
                float(x.strip().replace(r"\ensuremath{-}", "-"))
                for x in line.removesuffix(r"\\").split("&")[-3:]
            ]
            np.testing.assert_allclose(
                vals, quant, rtol=0, atol=0.500001 * 10 ** (-digits)
            )
            n += 1
    assert n == 39
    return n * 3


def check_phase():
    """Use a direct design matrix, without the blockwise normal equations.

    Recreate the 256-draw velocities with a separate Kepler solver and three
    light-time iterations. Compare the intrinsic curve, the two SAP estimates
    and the folded errors with explicit independent sector trends.
    """
    from joint_slb.model import radial_velocity, RSUN_AU
    from .verify import physical
    from .predict import posterior
    from .phase import curves

    root = EVID / "comparison"
    b = read(root / "beaming.json")
    P, tf, tb = b["clock"]
    co = b["coefficients"]
    data = curves("sap_all")
    t, y, err, ex = (
        np.concatenate([r[k] for r in data]) for k in ("t", "y", "err", "ex")
    )
    sec = np.repeat(np.arange(5), [len(r["t"]) for r in data])
    with np.load(root / "intrinsic.npz") as save:
        phase = save["phase"]
        grid = tf + P * phase
        times = np.r_[t, grid]
        durations = np.r_[ex, np.zeros(len(grid))]
        mean = np.zeros((len(times), 2))
        post = posterior("common")
        with np.load(WORK / "common/chains.npz") as file:
            chain = file["q"].reshape(-1, 26)
        # Midpoints of 16 equal contiguous intervals in each of the 16 chains.
        ix = np.arange(125, 64000, 250)
        factors = []
        for i in ix:
            q = chain[i]
            par = physical(q)
            v1 = radial_velocity(times, par)
            # Swap barycentric semimajor axes and rotate the pericentre by pi.
            secondary = dict(
                par,
                m1=par["m2"],
                m2=par["m1"],
                h=-par["h"],
                k=-par["k"],
                lambda0=par["lambda0"] + np.pi,
            )
            v2 = radial_velocity(times, secondary)
            f = post["T_ratio"][i]
            ratio = par["m1"] / par["m2"]
            factor = 1e6 / (1 + f)
            beam = (
                factor * (co["star"] - co["wd"] * ratio * f) * q[6] / c.to_value("km/s")
            )
            ell = (
                factor
                * 1.3
                / ratio
                * (par["r1"] * RSUN_AU / post["a"][i]) ** 3
                * (1 - par["cosi"] ** 2)
            )
            factors.append([beam, ell])
            mean[:, 0] -= (
                factor * (co["star"] * v1 + f * co["wd"] * v2) / c.to_value("km/s")
            )
            scale = 2 / par["period"]
            mean[:, 1] -= (
                ell
                * np.cos(2 * np.pi * scale * (times - post["t_front"][i]))
                * np.sinc(scale * durations)
            )
        mean /= len(ix)
        np.testing.assert_allclose(
            np.array(factors).T, np.vstack([save["ab"], save["ae"]]), rtol=1e-10
        )
        maxerr = float(abs(mean[len(t) :].T - save["components"]).max())
        assert maxerr < 1e-6, maxerr
    phi = (t - tf) / P
    beam, ell = np.mean(factors, axis=0)
    z = np.column_stack(
        (
            mean[: len(t), 0] / beam,
            np.cos(2 * np.pi * phi),
            mean[: len(t), 1] / ell,
            np.sin(4 * np.pi * phi),
        )
    )
    centered = t - np.array([r["t"].mean() for r in data])[sec]
    sectors = np.eye(5)[sec]
    trends = np.column_stack((sectors, centered[:, None] * sectors))
    x = np.column_stack((z, trends))
    mask = np.ones(len(t), bool)
    for center in (tf, tb):
        mask &= abs(t - center - P * np.rint((t - center) / P)) > 1 + ex / 2
    direct = {}
    for key, m in (("sap_all", np.ones(len(t), bool)), ("sap_masked", mask)):
        v = np.linalg.lstsq(x[m] / err[m, None], y[m] / err[m], rcond=None)[0]
        rec = b["tests"][key]
        assert int(m.sum()) == rec["n"]
        np.testing.assert_allclose(v[:4], rec["coef"], atol=1e-5, rtol=0)
        direct[key] = float(v[0])
    j = (np.rint(phi * 220).astype(int) + 110) % 220
    a = np.column_stack((z, y))
    a -= (
        trends @ np.linalg.lstsq(trends / err[:, None], a / err[:, None], rcond=None)[0]
    )
    w = 1 / err**2
    val = np.column_stack((a, mean[: len(t)].sum(axis=1)))
    fold = np.stack(
        [
            np.bincount(j + sec * 220, weights=w * col)
            / np.bincount(j + sec * 220, weights=w)
            for col in val.T
        ],
        axis=1,
    ).reshape(5, 220, -1)
    data = np.genfromtxt(root / "sap_220.csv", delimiter=",", names=True)
    avg = fold.mean(axis=0)
    check = np.column_stack(
        (
            avg[:, 4],
            avg[:, 5],
            np.std(fold[:, :, 4] - fold[:, :, 5], axis=0, ddof=1) / np.sqrt(5),
        )
    )
    np.testing.assert_allclose(
        check,
        np.column_stack([data[i] for i in ("data", "model", "error")]),
        atol=1e-6,
        rtol=0,
    )
    est = np.linalg.lstsq(
        np.column_stack((avg[:, :4], np.ones(220))), avg[:, 4], rcond=None
    )[0]
    np.testing.assert_allclose(est, b["folds"]["sap_220"]["coef"], atol=1e-5, rtol=0)
    return dict(
        independent_orbits=256,
        max_curve_difference_ppm=maxerr,
        SAP_direct_ppm=direct,
        folded_coefficient_ppm=float(est[0]),
        fold_bins=220,
        compared_columns=["data", "model", "error"],
    )


def main():
    with tempfile.TemporaryDirectory(prefix="tic63082902-mceg-") as folder:
        result = stage_check(Path(folder))
    result["checked_table_cells"] = check_table()
    result["phase"] = check_phase()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Isolated, offline figure recovery and posterior summary cross-checks.

A single read-only snapshot can stage all inputs to this trial. Figure
scripts then run in separate temporary directories, each with just its
inputs and the recorded shared imports. No samplers or downloads are run.
"""

import argparse
import csv
from pathlib import Path
import json
import os
import sys
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import WORK, ROOT
from .common import save, table
from .replay import read, records, files, digest, stage

FITS = (
    "geometry",
    "standard",
    "free",
    "large",
    "no_pulse",
    "native",
    "gaia",
    "wide",
    "pipeline",
    "common",
    "common_pipeline",
    "common_flexible",
    "common_track",
)
COMMANDS = {
    "measurements": ["bash", "scripts/tic63082902/run.sh", "measurements"],
    "pixels": ["bash", "scripts/tic63082902/run.sh", "pixels"],
    "joint": ["bash", "scripts/tic63082902/analysis.sh", "joint_plot"],
    "phase": ["bash", "scripts/tic63082902/analysis.sh", "phase"],
}
FIT_PY = os.environ.get("FIT_PY", sys.executable)
PIXEL_PY = os.environ.get("TESS_PIXEL_PY", "/tmp/gaiatessslb-reorg-env/bin/python")


def runtime(interpreter, packages):
    code = (
        "import sys,json,importlib.metadata as m; "
        "print(json.dumps(dict(python=sys.version.split()[0],"
        "distributions={x:m.version(x) for x in sys.argv[1:]})))"
    )
    return json.loads(subprocess.check_output([interpreter, "-c", code, *packages]))


def figure(key):
    with TemporaryDirectory(prefix="tic63082902-replay-") as tmp:
        folder = Path(tmp) / "root"
        n = stage(key, folder)
        cmd = COMMANDS[key]
        if " ".join(cmd) != records(key)[0]["command"]:
            raise ValueError(key)
        env = os.environ.copy()
        env.update(
            TESS_PIXEL_PY=PIXEL_PY,
            FIT_PY=FIT_PY,
            PYTHONPATH=str(folder),
            NUMBA_NUM_THREADS="8",
            PYTHONNOUSERSITE="1",
            TMPDIR=tmp,
        )
        sub = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, text=True)
        if sub.returncode:
            raise RuntimeError(
                f"{key} error {sub.returncode}\n{sub.stdout[-800:]}\n{sub.stderr[-1300:]}"
            )
        matched = []
        for path, h in files(key, outputs=True).items():
            candidate = folder / path
            if digest(candidate) == h:
                metric = "sha256"
            elif candidate.suffix == ".pdf":
                # PDF creation dates can change. Compare the rendering as
                # raw PPM using precisely the same installed Poppler.
                def raster(path):
                    return subprocess.check_output(["pdftoppm", "-r", "160", str(path)])

                if raster(candidate) != raster(ROOT / path):
                    raise ValueError(path)
                metric = "identical raster at 160 dpi"
            elif candidate.suffix == ".npz":
                with np.load(candidate) as a, np.load(ROOT / path) as b:
                    assert set(a.files) == set(b.files)
                    for k in a:
                        np.testing.assert_array_equal(a[k], b[k])
                metric = "identical arrays"
            else:
                raise ValueError(f"{path} produced {digest(candidate)} instead of {h}")
            matched.append(dict(file=candidate.name, check=metric))
        print(key, n, matched, flush=True)
        return dict(staged_inputs=n, reproduced=matched)


def draws(folder):
    desc = read(folder / "model.json")
    diag = read(folder / "diagnostics.json")
    validation = read(folder / "validation.json")
    assert validation["passed"] and diag["chains"] == 16
    assert all(v < validation["limits"][k] for k, v in validation["maximum"].items())
    with np.load(folder / "chains.npz") as z:
        q = z["q"]
        assert q.shape[:2] == (diag["chains"], diag["saved_per_chain"])
        assert np.isfinite(q).all() and np.isfinite(z["lp"]).all()
        assert q.shape[2] == len(desc["keys"])
        values = {key: q[:, :, i] for i, key in enumerate(desc["keys"])}
    with np.load(folder / "physical.npz") as a:
        values.update({k: a[k] for k in a})
    with (folder / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    probs = [0.025, 0.05, 0.16, 0.50, 0.84, 0.95, 0.975, 0.99]
    names = ["p025", "p05", "p16", "median", "p84", "p95", "p975", "p99", "mean", "sd"]
    assert set(r["name"] for r in rows) == {
        k for k, v in values.items() if np.ptp(v) != 0
    }
    err = 0.0
    for row in rows:
        v = values[row["name"]]
        expected = np.array([float(row[k]) for k in names])
        actual = np.r_[np.quantile(v, probs), v.mean(), v.std()]
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(
            actual,
            expected,
            atol=1.0e-11,
            rtol=1.0e-12,
            err_msg=folder.name + "/" + row["name"],
        )
        err = max(err, np.max(abs(actual - expected)))
    for op, k in [(max, "rhat"), (min, "bulk"), (min, "tail")]:
        actual = op(float(r[k]) for r in rows)
        np.testing.assert_allclose(actual, diag[op.__name__ + "_" + k])
    assert diag["max_rhat"] < 1.01 and min(diag["min_bulk"], diag["min_tail"]) > 400
    # Check branch normalization and the mass function directly on all draws.
    v = values
    assert ((v["prob_negative"] >= 0) & (v["prob_negative"] <= 1)).all()
    np.testing.assert_allclose(diag["prob_negative"], v["prob_negative"].mean())
    dyn = v["m2"] ** 3 * (1 - v["cosi"] ** 2) ** 1.5 / (v["m1"] + v["m2"]) ** 2
    from astropy.constants import GM_sun

    rv = (
        v["period"]
        * 86400
        * (v["K"] * 1000) ** 3
        * (1 - v["e"] ** 2) ** 1.5
        / (2 * np.pi * GM_sun.value)
    )
    mass_err = np.max(abs(rv / dyn - 1))
    assert mass_err < 1.0e-6
    assert (
        np.max(
            abs(v["secondary_phase"] - (1 + (v["t_back"] - v["t_front"]) / v["period"]))
        )
        < 1.0e-12
    )
    if folder.name.startswith("common"):
        flux = (
            v["d_ppm"]
            * 1.0e-6
            * desc["conditioning"]["TESS"]
            * v["XP_scale"]
            * (1 + v["third"])
        )
        np.testing.assert_allclose(v["F_TESS"], flux, rtol=1.0e-10)
    return dict(
        fit=folder.name,
        draws=q.shape[0] * q.shape[1],
        columns=len(rows),
        max_summary_delta=err,
        max_mass_function_rel_error=mass_err,
        max_rhat=diag["max_rhat"],
        min_bulk=diag["min_bulk"],
        min_tail=diag["min_tail"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "replication")
    parser.add_argument("--only", nargs="+", choices=[*COMMANDS, "fits"])
    opt = parser.parse_args()
    dest = opt.out
    dest.mkdir(exist_ok=True, parents=True)
    names = opt.only or [*COMMANDS, "fits"]
    result = dict(
        fit=runtime(
            FIT_PY,
            [
                "numpy",
                "scipy",
                "astropy",
                "matplotlib",
                "numba",
                "llvmlite",
                "pandas",
                "arviz",
                "jax",
                "jaxlib",
                "jaxoplanet",
                "numpyro",
                "equinox",
            ],
        ),
        pixel=runtime(
            PIXEL_PY, ["numpy", "scipy", "astropy", "matplotlib", "TESS_PRF"]
        ),
        recovery={},
    )
    if "fits" in names:
        rows = [draws(WORK / k) for k in FITS]
        table(dest / "fits.csv", rows)
        result["checks"] = dict(
            fits=len(rows),
            draws=sum(x["draws"] for x in rows),
            columns=sum(x["columns"] for x in rows),
            max_rhat=max(x["max_rhat"] for x in rows),
            min_bulk=min(x["min_bulk"] for x in rows),
            min_tail=min(x["min_tail"] for x in rows),
        )
        print(result["checks"], flush=True)
    for name in names:
        if name in COMMANDS:
            result["recovery"][name] = figure(name)
    save(dest / "recovery.json", result)


if __name__ == "__main__":
    main()

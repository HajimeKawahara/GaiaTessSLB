"""Summaries and an independent evaluation of the XP-conditioned joint model."""

import argparse
from pathlib import Path
import numpy as np
import arviz as az
from . import WORK
from .common import read, save, table
from .absolute import definition, arguments, posterior_log, prediction, LOGIT
from .model import args, density
from .orbit import GSUN, EARTH
from .spectra import surface_wd, absolute
from .temperature import track
from .summarize import NAMES, derived
from .verify import validate_one


def review(root):
    d = read(root / "model.json")
    spec = definition(d["name"])
    np.testing.assert_allclose(d["bounds"], spec["bounds"])
    assert {k: v for k, v in d.items() if k not in ("bounds", "sampler")} == {
        k: v for k, v in spec.items() if k != "bounds"
    }
    a, _ = arguments(d)
    obs, tracks, atm, s, b, _, _ = a
    with np.load(root / "chains.npz") as z:
        q, lp, jac = z["q"], z["lp"], z["logjac"]
    y = q.reshape(-1, q.shape[-1])
    temp = np.exp(y[:, 23])
    scale = np.exp(y[:, 24])
    r0 = track(y[:, 7], temp, tracks)
    r = r0 if d["constrained"] else y[:, 25]
    g = np.log10(GSUN * y[:, 7] / (EARTH * r) ** 2)
    # The sampler interpolates each band with Numba. Use independent SciPy
    # interpolation and the explicit angular radius here.
    flux = absolute(surface_wd(temp, g, av=d["Av"]), r[:, None] * EARTH, y[:, 9, None])
    xp = d["conditioning"]
    beta = flux[:, 3] / xp["G"] / scale
    depth = flux[:, 2] / xp["TESS"] / scale / (1 + y[:, 15])
    phys = np.column_stack((y[:, :23], depth * 1.0e6, beta, r))
    ref = args("geometry", obs)
    delta = d["fuv_error"]
    width = d["scale_width"]
    extra = -0.5 * (
        (y[:, 24] / width) ** 2 + ((flux[:, 0] - d["fuv"]) / delta) ** 2
    ) - np.log(2 * np.pi * delta * width)
    # Verify the logit determinant across all saved draws.
    term = (
        (y[:, LOGIT] - b[LOGIT, 0])
        * (b[LOGIT, 1] - y[:, LOGIT])
        / (b[LOGIT, 1] - b[LOGIT, 0])
    )
    diffjac = np.max(abs(np.log(term).sum(axis=1) - jac.ravel()))
    rng = np.random.default_rng(6701)
    idx = np.unique(
        np.r_[
            rng.choice(len(y), 16, replace=False),
            np.argmax(lp),
            np.argmin(r),
            np.argmax(r),
        ]
    )
    values = []
    for j in idx:
        v = phys[j]
        actual = lp.ravel()[j]
        pos = density(v, *ref)
        test = validate_one(v, pos, ref)
        rp, dp, bp, fp = prediction(y[j], tracks, atm, s)
        test.update(
            prior_and_fuv_logp=abs(actual - (pos + extra[j])),
            full_replay=abs(posterior_log(y[j], *a) - actual),
            flux_relative=np.max(abs(fp / flux[j] - 1)),
            radius_solar=abs(rp - r[j] * EARTH),
            depth_ppm=abs(dp - depth[j]) * 1.0e6,
            G_fraction=abs(bp - beta[j]),
        )
        values.append(test)
    limits = dict(
        replay=1.0e-7,
        log_jacobian=1.0e-7,
        rv_kms=1.0e-7,
        rv_ll=1.0e-6,
        al_mas=1.0e-9,
        al_ll=3.0e-5,
        phot_ll=1.0e-6,
        quad_ppm=0.05,
        quad_ll=0.0001,
        independent_ppm=2.0,
        prior_and_fuv_logp=1.0e-6,
        full_replay=1.0e-7,
        flux_relative=1.0e-8,
        radius_solar=1.0e-8,
        depth_ppm=1.0e-4,
        G_fraction=1.0e-8,
        logit=1.0e-7,
    )
    maxima = {k: max(v[k] for v in values) for k in values[0]}
    maxima["logit"] = diffjac
    ok = all(v < limits[k] for k, v in maxima.items())
    save(
        root / "validation.json",
        dict(maximum=maxima, limits=limits, indices=idx, passed=ok, values=values),
    )
    print("replay", ok, maxima, flush=True)
    assert ok
    ext = read(WORK / "external/checks.json")
    nuv = next(item["NUV"]["microjy"] for item in ext["gr6"] if item["obsid"] == 5475)
    vals = dict(zip(NAMES, derived(phys, *ref[:3]).T))
    vals.update(
        T2=temp,
        r_model=r0,
        XP_scale=scale,
        FUV=flux[:, 0],
        NUV=flux[:, 1],
        missing_NUV=nuv - flux[:, 1],
        g_percent=100 * flux[:, 4] / (xp["g"] * scale),
        r_percent=100 * flux[:, 5] / (xp["r"] * scale),
        F_TESS=flux[:, 2],
        absolute_loglike=extra,
        posterior=lp.ravel(),
    )
    if not d["constrained"]:
        vals["radius_ratio"] = r / r0
    physical = {k: x.reshape(q.shape[:2]) for k, x in vals.items()}
    np.savez_compressed(root / "physical.npz", **physical)
    allvals = {key: q[:, :, i] for i, key in enumerate(d["keys"])}
    allvals.update(physical)
    rows = []
    probs = [0.025, 0.05, 0.16, 0.5, 0.84, 0.95, 0.975, 0.99]
    for k, sample in allvals.items():
        if np.ptp(sample) == 0:
            continue
        data = dict(
            zip(
                ("p025", "p05", "p16", "median", "p84", "p95", "p975", "p99"),
                np.quantile(sample, probs),
            )
        )
        rows.append(
            dict(
                name=k,
                **data,
                mean=sample.mean(),
                sd=sample.std(),
                rhat=float(az.rhat(sample)),
                bulk=float(az.ess(sample, method="bulk")),
                tail=float(az.ess(sample, method="tail")),
            )
        )
        if k in [
            "m1",
            "m2",
            "r1",
            "rwd",
            "r_model",
            "T2",
            "XP_scale",
            "d_ppm",
            "g_percent",
            "FUV",
            "NUV",
            "peak",
            "radius_ratio",
        ]:
            print(
                k, np.round([data[f] for f in ("p16", "median", "p84")], 5), flush=True
            )
    table(root / "summary.csv", rows)
    diag = dict(
        chains=len(q),
        saved_per_chain=q.shape[1],
        max_rhat=max(x["rhat"] for x in rows),
        min_bulk=min(x["bulk"] for x in rows),
        min_tail=min(x["tail"] for x in rows),
        largest_rhat=max(rows, key=lambda x: x["rhat"])["name"],
        min_bulk_parameter=min(rows, key=lambda x: x["bulk"])["name"],
        min_tail_parameter=min(rows, key=lambda x: x["tail"])["name"],
        n_primary=sum(~obs[2]),
        n_secondary=sum(obs[2]),
        prob_negative=vals["prob_negative"].mean(),
        phot_points=len(obs[0]),
        velocities=len(obs[3]),
        astrometric_ccds=len(obs[4]),
        transits=len(obs[5]) - 1,
    )
    if not d["constrained"]:
        diag["prob_above_track"] = float(np.mean(r > r0))
    save(root / "diagnostics.json", diag)
    print(diag, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    review(p.parse_args().folder)

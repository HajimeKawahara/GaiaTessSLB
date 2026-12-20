"""Posterior quantities, effective sample sizes and split rank diagnostics."""

import argparse
from pathlib import Path

import numpy as np
from numba import njit, prange
from .common import save, read, table
from .inputs import observations
from .model import keys, args, emission, cooling, along_scan
from .orbit import (
    elements,
    centers,
    relative,
    light,
    EARTH,
    LENS,
    RSUN_AU,
    GSUN,
    _EX,
    _WE,
)

NAMES = (
    "m1",
    "r1",
    "rwd",
    "r_model",
    "T2",
    "logg2",
    "t_front",
    "t_back",
    "b",
    "b2",
    "a",
    "e",
    "omega",
    "i_offset",
    "photocentre",
    "prob_negative",
    "parallax_distance",
    "d_ppm",
    "G_fraction",
    "T_ratio",
    "peak",
    "einstein",
    "lens",
    "shadow",
    "duration_hours",
    "loglike_AL",
    "ld1",
    "ld2",
    "secondary_phase",
)


@njit(cache=True, parallel=True)
def derived(samples, mode, obs, grid):
    out = np.empty((len(samples), len(NAMES)))
    for i in prange(len(samples)):
        q = samples[i]
        orb = elements(q)
        tf, tb = centers(orb)
        h, k, ci, si, a, B, m1, r1 = orb[3:11]
        r, d, beta, t2 = emission(q, orb, mode, grid)
        rc = cooling(q[7], t2 if t2 > 0 else 11000.0, grid)
        x, y, vx, vy = relative(tf, orb)
        x2, y2, _, _ = relative(tb, orb)
        b = np.hypot(x, ci * y) / (r1 * RSUN_AU)
        b2 = np.hypot(x2, ci * y2) / (r1 * RSUN_AU)
        re = np.sqrt(LENS * q[7] * abs(y) * si)
        u1, u2 = 2 * np.sqrt(q[13]) * q[14], np.sqrt(q[13]) * (1 - 2 * q[14])
        dil = 1 / (1 + q[15]) - d
        pulse = 1e6 * light(
            tf, 1.0 / 144, orb, q[7], r, u1, u2, d, dil, False, _EX, _WE
        )
        lens = 1e6 * light(
            tf, 1.0 / 144, orb, q[7], 0.0, u1, u2, d, dil, False, _EX, _WE
        )
        la, lb = along_scan(q, orb, beta, obs[4], obs[5], np.empty((0, 2)))
        neg = np.exp(lb - np.logaddexp(la, lb))
        duration = (
            48.0 * np.sqrt(max(0.0, 1 - b * b)) * r1 * RSUN_AU / np.hypot(vx, ci * vy)
        )
        alpha = a * (B - beta) * q[9]
        out[i] = np.array(
            [
                m1,
                r1,
                r / EARTH,
                rc / EARTH,
                t2,
                np.log10(GSUN * q[7] / r**2),
                tf,
                tb,
                b,
                b2,
                a,
                np.hypot(h, k),
                np.arctan2(k, h) * 180 / np.pi % 360,
                np.arcsin(ci) * 180 / np.pi,
                alpha,
                neg,
                1000.0 / q[9],
                1e6 * d,
                beta,
                d / (dil),
                pulse,
                re / EARTH,
                lens,
                pulse - lens,
                duration,
                np.logaddexp(la, lb) - np.log(2.0),
                u1,
                u2,
                1 + (tb - tf) / q[0],
            ]
        )
    return out


def load(folder):
    d = read(folder / "model.json")
    obs, meta, skip = observations(name=d["phot"], width=d["width"], native=d["native"])
    if d["gaia_only"]:
        obs = (*obs[:3], obs[3][obs[3][:, 3] == 0], *obs[4:])
    a = args(d["name"], obs, d["sampler"]["order"])
    assert d["keys"] == list(keys(d["name"])) and np.array_equal(a[3], d["bounds"])
    with np.load(folder / "chains.npz") as x:
        q, lp = x["q"], x["lp"]
    return d, q, lp, a, meta


def quantities(d, q, a):
    out = {k: q[..., i] for i, k in enumerate(d["keys"])}
    detail = derived(q.reshape(-1, q.shape[-1]), *a[:3]).reshape(*q.shape[:2], -1)
    out.update({k: detail[..., i] for i, k in enumerate(NAMES)})
    if d["name"] not in ("free", "standard"):
        out.pop("T2")
        out["r_model_11000"] = out.pop("r_model")
    for name in d["keys"]:
        if name.startswith("ln_"):
            out["sigma_" + name[3:] if name != "ln_tau" else "tau_days"] = np.exp(
                out[name]
            )
    return out


def summarize(folder):
    import arviz as az

    d, q, lp, a, m = load(folder)
    samples = quantities(d, q, a)
    samples.update(log_posterior=lp)
    np.savez_compressed(
        folder / "physical.npz",
        **{k: v for k, v in samples.items() if k not in d["keys"]},
    )
    rows = []
    probs = [0.025, 0.05, 0.16, 0.5, 0.84, 0.95, 0.975, 0.99]
    for k, x in samples.items():
        if np.ptp(x) == 0:
            continue
        quant = dict(
            zip(
                ("p025", "p05", "p16", "median", "p84", "p95", "p975", "p99"),
                np.quantile(x, probs),
            )
        )
        rows.append(
            dict(
                name=k,
                **quant,
                mean=x.mean(),
                sd=x.std(),
                rhat=float(az.rhat(x)),
                bulk=float(az.ess(x, method="bulk")),
                tail=float(az.ess(x, method="tail")),
            )
        )
        if k in (
            "m1",
            "r1",
            "m2",
            "rwd",
            "r_model",
            "t_front",
            "T2",
            "d_ppm",
            "peak",
            "period",
            "b",
            "K",
            "i_offset",
            "prob_negative",
            "sigma_phot",
            "tau_days",
            "G_fraction",
            "sigma_red",
            "e",
        ):
            print(
                k,
                *np.round(
                    [quant["median"], quant["p16"], quant["p84"], quant["p95"]], 7
                ),
                flush=True,
            )
    table(folder / "summary.csv", rows)
    stat = dict(
        max_rhat=max(r["rhat"] for r in rows),
        min_bulk=min(r["bulk"] for r in rows),
        min_tail=min(r["tail"] for r in rows),
        largest_rhat=max(rows, key=lambda z: z["rhat"])["name"],
        min_bulk_parameter=min(rows, key=lambda z: z["bulk"])["name"],
        min_tail_parameter=min(rows, key=lambda z: z["tail"])["name"],
        prob_negative=samples["prob_negative"].mean(),
        prob_over_130=np.mean(samples["rwd"] > 1.30),
        prob_over_154=np.mean(samples["rwd"] > 1.54),
        chains=q.shape[0],
        saved_per_chain=q.shape[1],
        n_primary=int(sum(not v for v in a[1][2])),
        n_secondary=int(sum(a[1][2])),
        phot_points=len(a[1][0]),
        velocities=len(a[1][3]),
        astrometric_ccds=len(a[1][4]),
        transits=len(a[1][5]) - 1,
    )
    save(folder / "diagnostics.json", stat)
    print(stat, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    summarize(p.parse_args().folder)

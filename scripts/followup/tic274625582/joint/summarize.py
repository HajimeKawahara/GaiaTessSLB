"""Summarize every retained draw. Keep only a small, balanced plotting subset."""
import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import arviz as az
import numpy as np
from numba import njit, prange
from scripts.tic63082902.orbit import light, relative, GSUN
from .model import DATA, INFO, EPOCH, KEYS, BOUNDS, RSUN_AU, orbit, emission, timings, grid
from .mixture import WARM, THIN
from .sample import SEED

ORBIT = "Orbit and astrometry"
STAR = "Luminous star and companion"
PULSE = "Conjunctions and fluxes"
NOISE = "Noise and dilution"
TABLE = [
    (ORBIT, "Orbital period, P", "d", 5),
    (ORBIT, "Primary conjunction at cycle 47", "BTJD", 4),
    (ORBIT, "Eccentricity, e", "—", 4),
    (ORBIT, "Departure from edge-on, |i − 90°|", "deg", 3),
    (ORBIT, "Relative semimajor axis, a", "au", 4),
    (ORBIT, "RV semi-amplitude, K1", "km s−1", 2),
    (ORBIT, "Systemic velocity, γ", "km s−1", 2),
    (ORBIT, "Mass function, f(M)", "M⊙", 4),
    (ORBIT, "Photocentre semimajor axis, α", "mas", 4),
    (ORBIT, "Parallax, ϖ", "mas", 4),
    (ORBIT, "Distance, d", "pc", 1),
    (STAR, "Stellar mass, M1", "M⊙", 3),
    (STAR, "Stellar radius, R1", "R⊙", 3),
    (STAR, "Stellar effective temperature, T1", "K", 0),
    (STAR, "White dwarf mass, M2", "M⊙", 3),
    (STAR, "White dwarf radius, R2", "R⊙", 5),
    (STAR, "White dwarf effective temperature, T2", "K", 0),
    (STAR, "White dwarf surface gravity, log10 g2", "cgs", 3),
    (PULSE, "Primary impact parameter, b", "—", 3),
    (PULSE, "Approximate crossing time", "h", 2),
    (PULSE, "Secondary conjunction phase", "cycles", 5),
    (PULSE, "Lensing contribution at primary conjunction", "ppm", 1),
    (PULSE, "White dwarf transit contribution", "ppm", 1),
    (PULSE, "Net primary brightening", "ppm", 0),
    (PULSE, "Predicted secondary eclipse depth", "ppm", 1),
    (PULSE, "TESS flux ratio, F2/F1", "ppm", 1),
    (PULSE, "Gaia G flux ratio, F2/F1", "ppm", 1),
    (NOISE, "RV jitter", "km s−1", 3),
    (NOISE, "Additional photometric white noise", "ppm", 0),
    (NOISE, "Correlated photometric noise amplitude", "ppm", 0),
    (NOISE, "Photometric correlation time", "d", 3),
    (NOISE, "AL white jitter per CCD measurement", "µas", 1),
    (NOISE, "AL jitter shared within each transit", "µas", 1),
    (NOISE, "Third light relative to the binary flux", "%", 2),
]


@njit(cache=True)
def properties(q, g):
    o = orbit(q)
    r, depth, beta = emission(q, o, g)
    tf, tb = timings(o)
    x, y, vx, vy = relative(tf, o)
    b = np.hypot(x, o[5]*y)/(q[8]*RSUN_AU)
    hours = 48*q[8]*RSUN_AU*np.sqrt(max(0., 1-b*b))/np.hypot(vx, o[5]*vy)
    u1, u2 = 2*np.sqrt(q[11])*q[12], np.sqrt(q[11])*(1-2*q[12])
    dilution = 1/(1+q[13])-depth
    def flux(t, m, rear):
        return 1e6*light(t, 1/144, o, m, r, u1, u2, depth, dilution, rear)
    net = flux(tf, q[7], False)
    dip = flux(tf, 0., False)
    eclipse = -flux(tb, q[7], True)
    return np.array([
        q[0], tf, np.hypot(q[2], q[3]), np.degrees(np.arcsin(o[5])), o[7],
        q[6], q[10], q[7]*(o[8]**2)*o[6]**3, o[7]*(o[8]-beta)*q[9], q[9], 1000/q[9],
        o[9], q[8], q[20], q[7], r, np.exp(q[21]), np.log10(GSUN*q[7]/r**2),
        b, hours, (tb-tf)/q[0], net-dip, dip, net, eclipse,
        depth/dilution*1e6, beta/(1-beta)*1e6, np.exp(q[14]), 1e6*np.exp(q[15]),
        1e6*np.exp(q[16]), np.exp(q[17]), 1e3*np.exp(q[18]), 1e3*np.exp(q[19]), q[13]*100,
    ])


@njit(cache=True, parallel=True)
def derived(q, g):
    out = np.empty((len(q), 34))
    for i in prange(len(q)):
        out[i] = properties(q[i], g)
    return out


def diagnostics(q, p):
    cols = {k:q[:, :, j] for j, k in enumerate(KEYS)}
    for j, k in [(1, "front"), (11, "m1"), (15, "rwd"), (20, "phase"),
                 (23, "peak"), (24, "eclipse")]:
        cols[k] = p[:, j].reshape(q.shape[:2])
    cols["near_survey_time"] = 1.*(abs(cols["front"]-EPOCH) < .15)
    rows = {k:dict(rhat=float(az.rhat(x, method="rank")),
                   bulk=float(az.ess(x, method="bulk")), tail=float(az.ess(x, method="tail")))
            for k, x in cols.items()}
    rhat = max(r["rhat"] for r in rows.values())
    ess = min(min(r["bulk"], r["tail"]) for r in rows.values())
    assert rhat < 1.01 and ess > 400, rows
    return dict(max_rhat=rhat, min_ess=ess, diagnostics=rows)


def run(posterior, check):
    with np.load(posterior) as d:
        q, accept = d["q"], d["accept"]
    flat = q.reshape(-1, len(KEYS))
    p = derived(flat, grid())
    assert np.isfinite(p).all() and np.all((flat>BOUNDS[:, 0]) & (flat<BOUNDS[:, 1]))
    diag = diagnostics(q, p)
    lo, med, hi = np.percentile(p, [16, 50, 84], axis=0)
    with (DATA/"parameters.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["section", "parameter", "unit", "p16", "median", "p84"])
        for i, (s, k, u, n) in enumerate(TABLE):
            w.writerow([s, k, u, *(f"{x[i]:.{n}f}" for x in (lo, med, hi))])
    # Use all draws for percentiles and counts. Preserve 32 per chain for curves.
    # The display orbit is a sampled vector nearest the marginal medians.
    rng = np.random.default_rng(SEED+2)
    idx = np.array([rng.choice(q.shape[1], 32, replace=False) for _ in q])
    plot = q[np.arange(len(q))[:, None], idx]
    delta = (flat-np.median(flat, axis=0))/np.std(flat, axis=0)
    best = np.argmin(np.sum(delta**2, axis=1))
    np.savez_compressed(DATA/"figure_draws.npz", q=plot, index=idx, reference=flat[best],
                        midpoint=q[:, q.shape[1]//2])
    dc = (p[:, 1]-EPOCH)*24
    hist, edge = np.histogram(dc, bins=np.linspace(-15., 15., 121))
    assert hist.sum() == len(p)
    with (DATA/"timing.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["left_hours", "right_hours", "draws"])
        w.writerows(zip(edge[:-1], edge[1:], hist))
    info = dict(chains=len(q), retained=q.shape[1], warmup=WARM, thinning=THIN, seed=SEED+1,
                mean_acceptance=float(accept.mean()), draws_sha256=hashlib.sha256(flat.tobytes()).hexdigest(),
                bounds=dict(zip(KEYS, BOUNDS.tolist())), **diag,
                primary_windows=sum(r["kind"]=="primary" for r in INFO["windows"]),
                secondary_windows=sum(r["kind"]=="secondary" for r in INFO["windows"]),
                ref_tess_btjd=EPOCH, offset_hours=np.percentile(dc, [16, 50, 84]).tolist(),
                within_3p6h=float(np.mean(abs(dc)<3.6)), early_tail=float(np.mean(dc < -12)),
                reference=dict(period=p[best, 0], front=p[best, 1],
                               back=p[best, 1]+p[best, 20]*p[best, 0]),
                catalog=dict(period_days=med[0], height_ppm=med[23], wd_mass_msun=med[14]),
                independent_check=json.loads(check.read_text()),
                versions={s:version(s) for s in ("numpy", "scipy", "astropy", "numba", "arviz",
                                                  "matplotlib", "jax", "jaxoplanet")})
    (DATA/"diagnostics.json").write_text(json.dumps(info, indent=2)+"\n")
    print({k:v for k,v in info.items() if k not in ("diagnostics","bounds")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("posterior", type=Path)
    parser.add_argument("check", type=Path)
    a = parser.parse_args()
    run(a.posterior, a.check)

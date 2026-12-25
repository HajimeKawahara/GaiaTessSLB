"""Independent likelihood checks at posterior draws, including both AL reflections."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from slc6 import secondary as da
from slc6.model import radial_velocity
from . import model as m


def params(q):
    # Independent inversion of the mass function and projected separation.
    # Solve for Mtot from K and cos(i) at a fixed primary impact parameter.
    n, h, k = 2*np.pi/q[0], q[2], q[3]
    e = np.hypot(h, k)
    mt = 1.5
    for _ in range(15):
        a = (m.GM*mt/n**2)**(1/3)
        ci = q[4]*q[8]*m.RSUN_AU/a*(1+k)/(1-e**2)
        mt = (m.GM*n*(q[7]*m.AU_KMS*np.sqrt((1-ci*ci)/(1-e*e))/q[6])**3)**.5
    omega = np.arctan2(k, h)
    v = np.pi/2-omega
    anomaly = 2*np.arctan2(np.sqrt(1-e)*np.sin(v/2), np.sqrt(1+e)*np.cos(v/2))
    lam = anomaly-e*np.sin(anomaly)+omega + n*(da.TREF-m.EPOCH-q[1])
    return dict(period=q[0], lambda0=lam, h=h, k=k, cosi=ci, node=q[5], m1=mt-q[7],
                m2=q[7], r1=q[8], t1=q[20], t2=np.exp(q[21]), gamma=q[10],
                parallax=q[9], q1=q[11], q2=q[12], third_light=q[13])


def jacobian(q):
    def f(z):
        p = params(z)
        return np.array([p["lambda0"], p["cosi"], p["m1"]])
    jac = []
    for i in [1, 4, 6]:
        d = np.eye(len(q))[i]*1e-5
        jac.append((f(q+d)-f(q-d))/2e-5)
    return abs(np.linalg.det(jac))


def loglike(y, cov):
    c = cho_factor(cov)
    return -.5*(y @ cho_solve(c, y)+2*np.log(c[0].diagonal()).sum()+len(y)*np.log(2*np.pi))


def dense_phot(q, f, phot, ix):
    result = []
    for a, b in zip(ix[:-1], ix[1:]):
        t, y, dy, _, dt = phot[a:b].T
        trend = .02*(1+f[a:b, None])*np.column_stack([np.ones(len(t)), dt, dt**2])
        cov = np.exp(2*q[16]-abs(t[:, None]-t)/np.exp(q[17]))
        cov += np.diag(dy**2+np.exp(2*q[15]))+trend @ trend.T
        result.append(loglike(y-f[a:b], cov))
    return np.array(result)


def check(draws):
    obs, g, xe, we = m.args()
    phot, ix, sec, rv, ast, ax = obs
    ids = np.repeat(np.arange(len(ax)-1), np.diff(ax))
    same = ids[:, None] == ids
    theta = np.arctan2(ast[:, 4], ast[:, 3])
    # Direct 101-node integration on every exposure, using the shared JAX code.
    reference = jax.jit(lambda q: (
        da.light_curve(jnp.array(phot[:, 0]), q, jnp.array(phot[:, 3]), 101, 40)-1.,
        radial_velocity(jnp.array(rv[:, 0]), q),
        jnp.stack([da.photocentre_al(jnp.array(ast[:, 0]), jnp.array(theta),
                    {**q, "cosi": sign*q["cosi"]}) for sign in [1., -1.]], axis=1)))
    worst = {}
    def test(k, diff, limit):
        v = float(np.max(abs(diff)))
        worst[k] = max(v, worst.get(k, 0.))
        assert v < limit, (k, v, limit)

    for q in draws:
        orb = m.orbit(q)
        r, depth, beta = m.emission(q, orb, g)
        model = m.profile(q, orb, r, depth, phot, ix, sec, xe, we)
        pred, al = np.empty(len(rv)), np.empty((len(ast), 2))
        lr, u, v = m.gaia(q, orb, beta, rv, ast, ax, pred, al)
        test("jacobian_relative", jacobian(q)/orb[11]-1, 1e-6)
        f, vel, pos = map(np.asarray, reference(params(q)))
        test("curve_ppm", (model-f)*1e6, .4)
        test("rv_km_s", pred-vel, 1e-7)
        test("astrometry_mas", al-pos, 1e-7)
        test("rv_loglikelihood", lr-loglike(rv[:, 1]-vel, np.diag(rv[:, 2]**2+np.exp(2*q[14]))), 1e-6)
        cov = np.diag(ast[:, 2]**2+np.exp(2*q[18]))+same*np.exp(2*q[19])+ast[:, 6:] @ ast[:, 6:].T
        for j, like in enumerate([u, v]):
            test("astrometric_loglikelihood", like-loglike(ast[:, 1]-ast[:, 5]*q[9]-pos[:, j], cov), .003)
        filt = m.photometry(q, phot, ix, model)
        test("ou_window_loglikelihood", filt-dense_phot(q, model, phot, ix), 1e-6)
        test("tess_loglikelihood", filt.sum()-dense_phot(q, f, phot, ix).sum(), .01)
    print(worst)
    return dict(draws=len(draws), max_absolute_difference=worst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("draws", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with np.load(a.draws) as posterior:
        q = posterior["q"]
        mid = posterior["midpoint"] if "midpoint" in posterior else q[:, q.shape[1]//2]
    a.output.write_text(json.dumps(check(mid), indent=2)+"\n")

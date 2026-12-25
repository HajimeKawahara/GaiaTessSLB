"""Correlated local OpenOrbit predictions for ranking and timing, not a posterior."""
import csv
from functools import lru_cache
import numpy as np

from scripts.search.selection3_orbits import (
    RSUN_AU, TCB_RATE, conjunction, gaussian_primary, mass_root,
)
from . import RAW

ORDER = ('theta_ra_offset_mas', 'theta_dec_offset_mas', 'parallax_fitted_mas',
         'theta_pmra_masyr', 'theta_pmdec_masyr', 'period_days', 'eccentricity',
         'phi_peri_rad', 'A_mas', 'B_mas', 'F_mas', 'G_mas')
PICK = [2, 5, 6, 7, 8, 9, 10, 11]
REF = 2457936.875
DRAWS = 4096


@lru_cache(maxsize=1)
def precise():
    matrices = {}
    with (RAW / 'covariance_precision.csv').open() as stream:
        for r in csv.DictReader(stream):
            m = matrices.setdefault(int(r['source_id']), np.full((12, 12), np.nan))
            i, j = (ORDER.index(r[k]) for k in ['parameter_1', 'parameter_2'])
            m[i, j] = m[j, i] = float(r['covariance'])
    assert len(matrices) == 9
    return matrices


def covariance(r):
    """Marginalize position, proper motion and any additional template amplitude."""
    sid = int(r['source_id'])
    if sid in precise():
        c = precise()[sid]
    else:
        rho = np.eye(12)
        rho[np.tril_indices(12, -1)] = r['corr_vec']
        rho += np.tril(rho, -1).T
        errors = np.array([r['sigma_parallax_mas' if j == 2 else 'sigma_'+k]
                           for j,k in enumerate(ORDER)], dtype=float)
        c = rho * np.outer(errors, errors)
    return c[np.ix_(PICK, PICK)]


def regularize(u, delta):
    """First-order errors in eccentricity components and reference-phase sky axes.

    M = n*t - phi. In the circular limit sky displacement is
    (A*cos(phi)-F*sin(phi))*cos(n*t) + (A*sin(phi)+F*cos(phi))*sin(n*t)
    for north and likewise with B,G for east. Rotate each nominal pair by
    +phi and propagate the correlated errors, including derivatives in phi.
    """
    px, p, e, phi, a, b, f, g = u
    dx, dp, de, dphi, da, db, df, dg = delta
    rot = np.exp(1j*phi)
    def rotate(x, y, dx, dy):
        z = complex(x,y)
        return rot * (z + dx + 1j*dy + 1j*z*dphi)
    return (px+dx, p+dp, rotate(e,0,de,0), rotate(a,f,da,df), rotate(b,g,db,dg))


def campbell(north, east):
    plus = (north.real + east.imag) + 1j*(east.real - north.imag)
    minus = (north.real - east.imag) + 1j*(east.real + north.imag)
    axis = .5*(abs(plus) + abs(minus))
    ci = np.divide(.5*(abs(plus) - abs(minus)), axis,
                   out=np.zeros_like(axis), where=axis > 0)
    inc = np.degrees(np.arccos(np.clip(ci, -1, 1)))
    omega = .5*(np.angle(plus) - np.angle(minus))
    return axis, inc, omega


def sample(r, star, n=DRAWS):
    """Use both foreground choices. The label follows the catalogue node locally."""
    rng = np.random.default_rng([int(r['source_id']), 20261223])
    u = np.array([r[ORDER[j]] for j in PICK], dtype=float)
    delta = np.linalg.cholesky(covariance(r)) @ rng.standard_normal((len(PICK),n))
    px, p, ecc, north, east = regularize(u, delta)
    phi = np.angle(ecc)
    e = abs(ecc)
    px -= float(r['parallax_bias_mas'])
    axis, inc, phase0 = campbell(north, east)
    # Recover omega modulo pi. Keep the ascending node near its nominal value
    # even when the periastron phase wraps through +/- pi.
    omega = phase0 + phi
    z = (north.real + east.imag) + 1j*(east.real - north.imag)
    node = np.angle(z) - phase0
    omega += np.pi*(np.cos(node - np.radians(float(r['pos_ascending_node_deg']))) < 0)
    m1 = gaussian_primary(star, 'mass_flame', rng, n)
    radius = gaussian_primary(star, 'radius_flame', rng, n)
    ok = ((p > 0) & (px > 0) & (axis > 0) & (e < 1) & (inc > 0) & (inc < 180)
          & (m1 > 0) & (radius > 0))
    if ok.sum() < 32:
        raise ValueError('Insufficient physical draws for ' + str(r['source_id']))
    px,p,e,phi,axis,inc,omega,m1,radius = [x[ok] for x in
                                          (px,p,e,phi,axis,inc,omega,m1,radius)]
    m2 = mass_root((axis/px)**3/(p/365.25)**2, m1)
    a = ((m1 + m2)*(p/365.25)**2)**(1/3)
    q = np.cbrt(m1/m2)
    roche = a*(1-e)*.49*q**2/(.6*q**2+np.log1p(q))
    detached = radius*RSUN_AU < .9*roche
    ratio = np.clip(m2/1.44,1e-4,.99999)
    occult = (.0112/radius)**2 * (ratio**(-2/3)-ratio**(2/3))
    records = []
    for branch in (0,1):
        t0,b,d,central,_,los = conjunction(p,e,inc,np.degrees(omega),
                                          p*phi/(2*np.pi),a,radius,REF,branch)
        point = .0036505*m2*los/radius**2
        wd = point - occult
        geom = detached & (b < 1)
        white = geom & (m2 >= .3) & (m2 <= 1.4) & (wd > 0)
        massive = geom & (m2 >= 1.2) & (m2 <= 100) & (point > 0)
        records.append(dict(period=p*TCB_RATE,t0=t0,duration=d,duration_central=central,
                            impact=b,detached=detached,m2=m2,branch=np.full(len(p),branch,np.int8),
                            amplitude_point=point,amplitude_wd=wd,usable_wd=white,
                            usable_nsbh=massive,usable=white | massive,
                            amplitude=np.where(massive,point,wd)))
    result = {k:np.concatenate([z[k] for z in records]) for k in records[0]}
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError('Nonfinite predicted orbit ' + str(r['source_id']))
    return result

"""s07_kinematics.py -- Galactic space velocity of TIC 272090787 from the Gaia DR3 NSS (AstroSpectroSB1) astrometry
(position, parallax, proper motion of the barycentre) and the systemic velocity gamma.
UVW right-handed, U towards the Galactic centre; LSR: (U,V,W)_sun = (11.10, 12.24, 7.25) km/s (Schoenrich et al. 2010).
Population membership: kinematic criteria of Bensby et al. (2003, 2014): Gaussian velocity ellipsoids
thin (35,20,16; Vasym -15; X=0.90?), thick (67,38,35; -46; 0.09?), halo (160,90,90; -220; 0.0015) -- the
local fractions X follow Bensby et al. 2014 (0.85 / 0.09 / 0.0015 with 0.06 Hercules omitted here), were not checked
against the paper, and are marked unverified; the TD/D ratio is insensitive to them at the factor-of-two level.
Run: python -I s07_kinematics.py
"""
import os, csv, json
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactic

HERE = os.path.dirname(os.path.abspath(__file__))
n = list(csv.DictReader(open(os.path.join(HERE, 'cache/gaia/nss.csv'))))[0]
ra, dec = float(n['ra']), float(n['dec'])
plx, eplx = float(n['parallax']), float(n['parallax_error'])
pmra, epmra = float(n['pmra']), float(n['pmra_error'])
pmde, epmde = float(n['pmdec']), float(n['pmdec_error'])
gam, egam = float(n['center_of_mass_velocity']), float(n['center_of_mass_velocity_error'])
rng = np.random.default_rng(7)
N = 20000
P = rng.normal(plx, eplx, N); A = rng.normal(pmra, epmra, N); D = rng.normal(pmde, epmde, N); G = rng.normal(gam, egam, N)
c = SkyCoord(ra=np.full(N, ra) * u.deg, dec=np.full(N, dec) * u.deg, distance=(1000.0 / P) * u.pc,
             pm_ra_cosdec=A * u.mas / u.yr, pm_dec=D * u.mas / u.yr, radial_velocity=G * u.km / u.s)
g = c.transform_to(Galactic())
U = g.velocity.d_x.to_value(u.km / u.s); V = g.velocity.d_y.to_value(u.km / u.s); W = g.velocity.d_z.to_value(u.km / u.s)
SUN = (11.10, 12.24, 7.25)
Ul, Vl, Wl = U + SUN[0], V + SUN[1], W + SUN[2]
vt = 4.74047 * np.hypot(pmra, pmde) / plx


def f(u_, v_, w_, s, vas):
    return 1 / ((2 * np.pi) ** 1.5 * s[0] * s[1] * s[2]) * np.exp(-u_ ** 2 / (2 * s[0] ** 2) - (v_ - vas) ** 2 / (2 * s[1] ** 2) - w_ ** 2 / (2 * s[2] ** 2))


fD = f(Ul.mean(), Vl.mean(), Wl.mean(), (35, 20, 16), -15); fTD = f(Ul.mean(), Vl.mean(), Wl.mean(), (67, 38, 35), -46)
fH = f(Ul.mean(), Vl.mean(), Wl.mean(), (160, 90, 90), -220)
XD, XTD, XH = 0.85, 0.09, 0.0015
out = dict(inputs=dict(ra=ra, dec=dec, parallax=[plx, eplx], pmra=[pmra, epmra], pmdec=[pmde, epmde], gamma=[gam, egam]),
           l_deg=float(g.l.deg.mean()), b_deg=float(g.b.deg.mean()),
           UVW_helio=dict(U=[float(U.mean()), float(U.std())], V=[float(V.mean()), float(V.std())], W=[float(W.mean()), float(W.std())]),
           UVW_LSR=dict(U=[float(Ul.mean()), float(Ul.std())], V=[float(Vl.mean()), float(Vl.std())], W=[float(Wl.mean()), float(Wl.std())]),
           v_tot_LSR=float(np.sqrt(Ul.mean() ** 2 + Vl.mean() ** 2 + Wl.mean() ** 2)), v_tan=float(vt),
           TD_over_D=float(XTD / XD * fTD / fD), TD_over_H=float(XTD / XH * fTD / fH), fractions_unverified=True,
           z_pc=float(1000 / plx * np.sin(np.radians(g.b.deg.mean()))),
           note='V_LSR = -39 km/s lags rotation by more than 1.9 sigma_V of the thin disc (sigma_V = 20 km/s); '
                'kinematically thin disc (TD/D << 1) but among its dynamically hotter, i.e. on average older, members')
json.dump(out, open(os.path.join(HERE, 'data/kinematics.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))

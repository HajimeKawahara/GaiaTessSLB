"""Predicted mid-times of every pulse and occultation from 2026-11-15 to 2028-12-31.
Times: BJD_TDB from the posterior samples of the joint fit (configuration b_aRprior); 1-sigma = posterior standard deviation
of the predicted time, with the systematic terms of T0 and P (systematics.json) propagated in quadrature.
UTC: the BJD_TDB instant expressed in UTC at the solar-system barycentre, and the UTC at which the event is seen from the
geocentre (barycentric light-travel time removed with the astropy built-in ephemeris).  No leap second after 2017 is assumed
(TAI-UTC = 37 s); IERS downloads are disabled.
Output: predictions.csv
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
import astropy.units as u
from astropy.utils import iers
iers.conf.auto_download = False
iers.conf.auto_max_age = None
import slb_joint as J
from slb_common import HERE, RA, DEC

CFG = "b_aRprior"
JF = json.load(open(os.path.join(HERE, "joint_fit.json")))[CFG]
SY = json.load(open(os.path.join(HERE, "systematics.json")))["systematic_b"]
with fits.open(os.path.join(HERE, f"chains_{CFG}.fits")) as h:
    d = h[1].data
    Tref = np.array(d["T_ref"], float); P = np.array(d["P"], float)
    rng = np.random.default_rng(3)
    idx = rng.choice(len(Tref), 20000, replace=False)
    der = [J.derived(np.array([d[n][i] for n in J.NAMES], float), "aR") for i in idx]
Tref_s, P_s = Tref[idx], P[idx]
off_s = np.array([x["occ_offset_min"] for x in der]) / 1440.0          # observed occultation offset from phase 0.5 (incl. light-travel term)
sys_T = SY["T_ref"]["total"]; sys_P = SY["P"]["total"]; sys_off = SY["occ_offset_min"]["total"] / 1440.0
t_start = Time("2026-11-15T00:00:00", scale="utc").tdb.jd - 2457000.0
t_end = Time("2028-12-31T23:59:59", scale="utc").tdb.jd - 2457000.0
star = SkyCoord(RA * u.deg, DEC * u.deg)
geo = EarthLocation.from_geocentric(0 * u.m, 0 * u.m, 0 * u.m)
rows = []
for n2 in range(2 * 30, 2 * 50):
    n = n2 / 2.0
    is_occ = (n2 % 2 == 1)
    if is_occ:
        ts = Tref_s + (n - 0.5 - J.N_REF) * P_s + 0.5 * P_s + off_s
        sysv = np.sqrt(sys_T ** 2 + ((n - J.N_REF) * sys_P) ** 2 + sys_off ** 2)
    else:
        ts = Tref_s + (n - J.N_REF) * P_s
        sysv = np.sqrt(sys_T ** 2 + ((n - J.N_REF) * sys_P) ** 2)
    tm = float(np.median(ts))
    if not (t_start <= tm <= t_end):
        continue
    stat = float(np.std(ts))
    tt = Time(tm + 2457000.0, format="jd", scale="tdb")
    ltt = tt.light_travel_time(star, kind="barycentric", location=geo)
    t_geo = (tt - ltt)
    rows.append(dict(event="occultation" if is_occ else "pulse", n=n, bjd_tdb=tm + 2457000.0, btjd=tm, sigma_stat_min=stat * 1440, sigma_sys_min=sysv * 1440,
                     sigma_total_min=float(np.hypot(stat, sysv) * 1440), utc_of_bjd=tt.utc.iso[:19], utc_geocentric=t_geo.utc.iso[:19],
                     bary_minus_geo_min=float(ltt.to_value(u.min))))
df = pd.DataFrame(rows)
_dfw = df.copy()                                    # fixed decimals (%.8g would cut BJD to 0.1 d)
for _c, _nd in (("bjd_tdb", 5), ("btjd", 5), ("sigma_stat_min", 2), ("sigma_sys_min", 2), ("sigma_total_min", 2), ("bary_minus_geo_min", 3)):
    _dfw[_c] = _dfw[_c].map(lambda v, nd=_nd: f"{v:.{nd}f}")
_dfw.to_csv(os.path.join(HERE, "predictions.csv"), index=False)
pd.set_option("display.width", 220)
print(df.to_string(index=False, float_format=lambda v: f"{v:.5f}" if abs(v) > 1000 else f"{v:.2f}"))

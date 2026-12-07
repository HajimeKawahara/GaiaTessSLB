"""Mid-exposure BJD_TDB and barycentric velocity corrections for the three FEROS spectra, recomputed with astropy for
the MPG/ESO 2.2-m at La Silla, and compared with the pipeline header value (ESO DRS BARYCORR).
Output: data/epochs.json.  Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, solar_system_ephemeris
import astropy.units as u
from astropy.utils import iers
iers.conf.auto_download = False; iers.conf.auto_max_age = None
from common import *
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
star = SkyCoord(RA_DEG*u.deg, DEC_DEG*u.deg, pm_ra_cosdec=PMRA*u.mas/u.yr, pm_dec=PMDEC*u.mas/u.yr,
                distance=(1000/PLX_NSS)*u.pc, radial_velocity=49.5*u.km/u.s, obstime=Time(2016.0, format="jyear"))
out = []
for fn in FILES:
    w, f, p = load(fn)
    # header geodetic position of the telescope (ESO TEL GEOLAT/GEOLON/GEOELEV)
    loc = EarthLocation.from_geodetic(lon=p["HIERARCH ESO TEL GEOLON"]*u.deg, lat=p["HIERARCH ESO TEL GEOLAT"]*u.deg, height=p["HIERARCH ESO TEL GEOELEV"]*u.m)
    mjd_start = p["MJD-OBS"]; texp = p["EXPTIME"]
    # cross-check MJD-OBS against DATE-OBS
    t_start = Time(p["DATE-OBS"], format="isot", scale="utc")
    assert abs(t_start.mjd - mjd_start)*86400 < 1.0, (t_start.mjd, mjd_start)
    mjd_mid = mjd_start + 0.5*texp/86400.0
    t = Time(mjd_mid, format="mjd", scale="utc", location=loc)
    c_now = star.apply_space_motion(new_obstime=t)
    c_plain = SkyCoord(c_now.ra, c_now.dec)          # direction only
    ltt = t.light_travel_time(c_plain, kind="barycentric")
    bjd = (t.tdb + ltt).jd
    bc = c_plain.radial_velocity_correction(kind="barycentric", obstime=t).to(u.km/u.s).value
    bc_start = c_plain.radial_velocity_correction(kind="barycentric", obstime=Time(mjd_start, format="mjd", scale="utc", location=loc)).to(u.km/u.s).value
    bc_end = c_plain.radial_velocity_correction(kind="barycentric", obstime=Time(mjd_start + texp/86400, format="mjd", scale="utc", location=loc)).to(u.km/u.s).value
    with solar_system_ephemeris.set("builtin"):
        pass
    # header pointing (encoder) versus the target
    hdr_pos = SkyCoord(p["RA"]*u.deg, p["DEC"]*u.deg)
    ta, td = p["HIERARCH ESO TEL TARG ALPHA"], p["HIERARCH ESO TEL TARG DELTA"]
    def sex(x):
        s = -1 if x < 0 else 1; x = abs(x); d = int(x // 10000); m = int((x - d*10000) // 100); sec = x - d*10000 - m*100
        return s*(d + m/60 + sec/3600)
    targ = SkyCoord(sex(ta)*15*u.deg, sex(td)*u.deg)
    ph = ((bjd - T0_TESS)/P_TESS) % 1.0
    row = dict(file=os.path.basename(fn), date_obs=p["DATE-OBS"], mjd_start_utc=mjd_start, exptime_s=texp, mjd_mid_utc=mjd_mid,
               bjd_tdb_mid=bjd, btjd_mid=bjd - 2457000.0, ltt_s=ltt.to(u.s).value, tdb_minus_utc_s=(t.tdb.jd - t.utc.jd)*86400,
               barycorr_astropy_kms=bc, barycorr_header_kms=p["HIERARCH ESO DRS BARYCORR"], barycorr_diff_kms=p["HIERARCH ESO DRS BARYCORR"] - bc,
               barycorr_change_during_exposure_kms=bc_end - bc_start, phase_tess=ph, tess_cycle=int(np.floor((bjd - T0_TESS)/P_TESS)),
               airmass=p["AIRMASS"], snr_header=p["SNR"], prog=p["PROG_ID"], object=p["OBJECT"], specsys=p["SPECSYS"],
               wlc_rms_A=p["HIERARCH ESO PRO REC1 WLC QC FIB1 LINE RESIDRMS"], wlc_nlines=p["HIERARCH ESO PRO REC1 WLC QC FIB1 NLINSEL"],
               wlc_name=p["HIERARCH ESO PRO REC1 WLC NAME"],
               target_coord_header_deg=[targ.ra.deg, targ.dec.deg], target_minus_gaia_arcsec=targ.separation(c_plain).arcsec,
               encoder_minus_gaia_arcsec=hdr_pos.separation(c_plain).arcsec)
    out.append(row)
    print(json.dumps(row, indent=0)[:2000].replace("\n", " "))
json.dump(out, open(os.path.join(HERE, "data", "epochs.json"), "w"), indent=1)

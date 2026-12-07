"""Fetch an atmospheric transmission + sky emission model from the public ESO SkyCalc web service (Noll et al. 2012,
Jones et al. 2013) for La Silla, airmass 1.5, at R = 300000 in AIR wavelengths, 540-900 nm.
Output cached in cache/skycalc/. Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, requests
from common import HERE
CD = os.path.join(HERE, "cache", "skycalc")
API = "https://etimecalret-002.eso.org/observing/etc/api/skycalc"
TMP = "https://etimecalret-002.eso.org/observing/etc/tmp/"
par = {"airmass": 1.5, "pwv_mode": "pwv", "season": 0, "time": 0, "pwv": 3.5, "msolflux": 130.0, "incl_moon": "N",
       "moon_sun_sep": 90.0, "moon_target_sep": 45.0, "moon_alt": 45.0, "moon_earth_dist": 1.0, "incl_starlight": "N",
       "incl_zodiacal": "N", "ecl_lon": 135.0, "ecl_lat": 90.0, "incl_loweratm": "Y", "incl_upperatm": "Y", "incl_airglow": "Y",
       "incl_therm": "N", "therm_t1": 0.0, "therm_e1": 0.0, "therm_t2": 0.0, "therm_e2": 0.0, "therm_t3": 0.0, "therm_e3": 0.0,
       "vacair": "air", "wmin": 540.0, "wmax": 900.0, "wgrid_mode": "fixed_spectral_resolution", "wdelta": 0.1, "wres": 300000,
       "lsf_type": "none", "lsf_gauss_fwhm": 5.0, "lsf_boxcar_fwhm": 5.0, "observatory": "lasilla"}
out = os.path.join(CD, "skytable_lasilla_am1.5_pwv3.5_air_R300000.fits")
if os.path.exists(out):
    print("cached"); sys.exit(0)
r = requests.post(API, data=json.dumps(par), timeout=180, headers={"User-Agent": "python-requests (research data fetch)"})
print(r.status_code, r.text[:500])
res = r.json()
if res.get("status") != "success": sys.exit("SkyCalc failed: " + str(res)[:500])
r2 = requests.get(TMP + res["tmpdir"] + "/skytable.fits", timeout=300, stream=True)
print(r2.status_code, r2.headers.get("Content-Length"))
open(out, "wb").write(r2.content)
json.dump(par, open(os.path.join(CD, "skycalc_params.json"), "w"), indent=1)
print("saved", out, os.path.getsize(out))

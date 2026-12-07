"""Fetch the full Gaia DR3 NSS row and gaia_source row for the candidate from the ARI TAP mirror.
Caches raw VOTable/CSV in data/."""
import os, sys, json, time
import requests

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TAP = "https://gaia.ari.uni-heidelberg.de/tap/sync"
SID = 5213080743808714112

def run(query, name, fmt="csv"):
    path = os.path.join(OUT, name)
    if os.path.exists(path) and os.path.getsize(path) > 50:
        print("cached", path)
        return path
    r = requests.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": fmt, "QUERY": query},
                      timeout=120, headers={"User-Agent": "python-requests (astro research script)"})
    print(name, r.status_code, len(r.content))
    if r.status_code != 200:
        print(r.text[:2000])
        return None
    with open(path, "wb") as f:
        f.write(r.content)
    return path

run(f"SELECT * FROM gaiadr3.nss_two_body_orbit WHERE source_id = {SID}", "nss_two_body_orbit.csv")
time.sleep(1)
run(f"SELECT * FROM gaiadr3.gaia_source WHERE source_id = {SID}", "gaia_source.csv")
time.sleep(1)
# other NSS tables that might hold a second solution for the same source
for t in ["nss_acceleration_astro", "nss_non_linear_spectro", "nss_vim_fl"]:
    run(f"SELECT * FROM gaiadr3.{t} WHERE source_id = {SID}", f"{t}.csv")
    time.sleep(1)
run(f"SELECT * FROM gaiadr3.astrophysical_parameters WHERE source_id = {SID}", "astrophysical_parameters.csv")
time.sleep(1)
run(f"SELECT * FROM gaiadr3.binary_masses WHERE source_id = {SID}", "binary_masses.csv")
time.sleep(1)
# neighbours within 30 arcsec
run("SELECT source_id, ra, dec, parallax, parallax_error, pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe, radial_velocity, non_single_star, "
    "DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', 115.74719, -77.18865))*3600 AS sep_arcsec "
    "FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 115.74719, -77.18865, 0.0167)) ORDER BY sep_arcsec",
    "neighbours_60as.csv")

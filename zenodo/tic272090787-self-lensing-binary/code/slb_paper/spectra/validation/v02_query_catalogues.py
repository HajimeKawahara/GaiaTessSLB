"""Anonymous catalogue queries for the comparison stars: Gaia DR3 (gaia_source + nss_two_body_orbit) for the programme stars
observed on more than one of the three nights, SIMBAD identifiers / Gaia source for the two velocity standards, and the Gaia
RV-standard catalogue (Soubiran et al. 2018, J/A+A/616/A7) for tau Cet (HD 10700) and HD 72673.
All responses are written to data/cat/.   Run with python -I."""
import os, sys, json, warnings
import pyvo
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data", "cat"); os.makedirs(D, exist_ok=True)
IDS = [5693000492552356480, 661148268907314432, 5523561142200458752, 3084940906956714368, 5213080743808714112]
gaia = pyvo.dal.TAPService("https://gaia.ari.uni-heidelberg.de/tap")
ids = ",".join(str(i) for i in IDS)
t = gaia.search(f"""SELECT source_id, ra, dec, parallax, pmra, pmdec, phot_g_mean_mag, bp_rp, radial_velocity, radial_velocity_error,
                    rv_nb_transits, teff_gspphot, logg_gspphot, mh_gspphot, vbroad, non_single_star, ruwe FROM gaiadr3.gaia_source WHERE source_id IN ({ids})""").to_table()
t.write(os.path.join(D, "gaia_source.csv"), format="ascii.csv", overwrite=True); print(t)
t = gaia.search(f"SELECT * FROM gaiadr3.nss_two_body_orbit WHERE source_id IN ({ids})").to_table()
t.write(os.path.join(D, "gaia_nss_two_body_orbit.ecsv"), format="ascii.ecsv", overwrite=True)
for r in t:
    print({c: (str(r[c])[:200]) for c in t.colnames if str(r[c]) not in ("--", "nan", "")})
t = gaia.search(f"SELECT * FROM gaiadr3.nss_acceleration_astro WHERE source_id IN ({ids})").to_table()
t.write(os.path.join(D, "gaia_nss_accel.ecsv"), format="ascii.ecsv", overwrite=True); print("acceleration solutions:", len(t), list(t["source_id"]))
# standards: positions -> Gaia DR3 source rows by cone (bright stars; proper motion of tau Cet is large, use a generous cone and magnitude cut)
for name, ra, dec, rad in (("tauCet", 26.0170, -15.9375, 0.02), ("HD72673", 128.2145, -31.5009, 0.01)):
    t = gaia.search(f"""SELECT source_id, ra, dec, parallax, pmra, pmdec, phot_g_mean_mag, bp_rp, radial_velocity, radial_velocity_error, rv_nb_transits,
                        teff_gspphot, logg_gspphot, mh_gspphot FROM gaiadr3.gaia_source
                        WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {rad})) AND phot_g_mean_mag < 8""").to_table()
    t.write(os.path.join(D, f"gaia_{name}.csv"), format="ascii.csv", overwrite=True); print(name); print(t)
viz = pyvo.dal.TAPService("https://tapvizier.cds.unistra.fr/TAPVizieR/tap")
for tab in ('"J/A+A/616/A7/tablea1"',):
    try:
        cols = viz.search(f"SELECT TOP 1 * FROM {tab}").to_table(); print(tab, cols.colnames)
        t = viz.search(f"SELECT * FROM {tab} WHERE HD IN ('10700', '72673', '010700', '072673')").to_table() if "HD" in cols.colnames else None
        if t is None or len(t) == 0:
            t = viz.search(f"SELECT * FROM {tab} WHERE (RAJ2000 BETWEEN 25.9 AND 26.1 AND DEJ2000 BETWEEN -16.0 AND -15.85) OR (RAJ2000 BETWEEN 128.15 AND 128.28 AND DEJ2000 BETWEEN -31.55 AND -31.45)").to_table()
        t.write(os.path.join(D, "soubiran2018_standards.ecsv"), format="ascii.ecsv", overwrite=True)
        for r in t: print({c: str(r[c]) for c in t.colnames})
    except Exception as ex:
        print("VizieR query failed for", tab, repr(ex)[:300])

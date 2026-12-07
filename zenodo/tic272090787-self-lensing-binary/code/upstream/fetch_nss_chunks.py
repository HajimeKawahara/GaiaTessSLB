import numpy as np, os, time
from astroquery.utils.tap.core import TapPlus
from astropy.table import Table, vstack
T = TapPlus(url="https://gaia.ari.uni-heidelberg.de/tap")
cols = """n.source_id, n.nss_solution_type, n.ra, n.dec, n.parallax, n.parallax_error, n.pmra, n.pmdec,
 n.a_thiele_innes, n.a_thiele_innes_error, n.b_thiele_innes, n.b_thiele_innes_error,
 n.f_thiele_innes, n.f_thiele_innes_error, n.g_thiele_innes, n.g_thiele_innes_error,
 n.c_thiele_innes, n.h_thiele_innes, n.period, n.period_error, n.t_periastron, n.t_periastron_error,
 n.eccentricity, n.eccentricity_error, n.center_of_mass_velocity, n.semi_amplitude_primary, n.semi_amplitude_primary_error,
 n.arg_periastron, n.arg_periastron_error, n.inclination, n.inclination_error, n.mass_ratio, n.goodness_of_fit, n.significance, n.flags,
 g.phot_g_mean_mag, g.bp_rp, g.phot_rp_mean_mag, g.ruwe, g.radial_velocity, g.teff_gspphot, g.logg_gspphot"""
edges = np.linspace(0, 6.92e18, 15).astype(np.int64)
parts = []
for i in range(len(edges)-1):
    fn = f'nss_chunk_{i:02d}.fits'
    if not os.path.exists(fn):
        q = f"SELECT {cols} FROM gaiadr3.nss_two_body_orbit AS n JOIN gaiadr3.gaia_source AS g ON n.source_id = g.source_id WHERE n.source_id >= {edges[i]} AND n.source_id < {edges[i+1]}"
        for attempt in range(3):
            try:
                job = T.launch_job_async(q); r = job.get_results()
                for c in r.colnames:
                    if r[c].dtype == object or r[c].dtype.kind in 'OU':
                        r[c] = [str(v) for v in r[c]]
                r.write(fn, overwrite=True); break
            except Exception as e:
                print('retry', i, str(e)[:100], flush=True); time.sleep(10)
    t = Table.read(fn); print(i, len(t), flush=True); parts.append(t)
full = vstack(parts); full.write('nss_full.fits', overwrite=True); print('TOTAL', len(full))

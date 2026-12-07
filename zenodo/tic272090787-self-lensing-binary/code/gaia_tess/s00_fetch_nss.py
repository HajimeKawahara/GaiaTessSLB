"""Stage 0 (DR4-ready): fetch <schema>.nss_two_body_orbit JOIN <schema>.gaia_source in source_id chunks.

Not needed for DR3 in this project (the table was fetched by ../fetch_nss_chunks.py); provided so
that the chain can be rerun on Gaia DR4 with only environment variables changed:

    GT_RELEASE=dr4 GT_REF_EPOCH=2017.5 GT_TAP_SCHEMA=gaiadr4 \
    GT_NSS_GLOB="$PWD/nss_dr4/nss_chunk_*.fits" python -u s00_fetch_nss.py [N_CHUNKS] [--astro-only]

Async TAP jobs on the ARI mirror return at most 100,000 rows: choose N_CHUNKS so that no chunk
exceeds that (DR3: 14 chunks for 443k rows; for DR4 start with 80 and check the log for chunks
that return exactly 100000 rows - the script splits those automatically).
--astro-only restricts to the astrometric solution types (recommended for DR4: far fewer rows).
Resumable: existing chunk files are skipped.
"""
import os, sys, time, glob
import numpy as np
from astropy.table import Table
from astroquery.utils.tap.core import TapPlus
import config as cfg

args = [a for a in sys.argv[1:] if not a.startswith('--')]
NCH = int(args[0]) if args else 14
ASTRO_ONLY = '--astro-only' in sys.argv
outdir = os.path.dirname(cfg.NSS_GLOB) or '.'
os.makedirs(outdir, exist_ok=True)
T = TapPlus(url=cfg.TAP_URL)
COLS = """n.source_id, n.nss_solution_type, n.ra, n.dec, n.parallax, n.parallax_error, n.pmra, n.pmdec,
 n.a_thiele_innes, n.a_thiele_innes_error, n.b_thiele_innes, n.b_thiele_innes_error,
 n.f_thiele_innes, n.f_thiele_innes_error, n.g_thiele_innes, n.g_thiele_innes_error,
 n.c_thiele_innes, n.h_thiele_innes, n.period, n.period_error, n.t_periastron, n.t_periastron_error,
 n.eccentricity, n.eccentricity_error, n.center_of_mass_velocity, n.semi_amplitude_primary, n.semi_amplitude_primary_error,
 n.arg_periastron, n.arg_periastron_error, n.inclination, n.inclination_error, n.mass_ratio, n.goodness_of_fit,
 n.significance, n.flags,
 g.phot_g_mean_mag, g.bp_rp, g.phot_rp_mean_mag, g.ruwe, g.radial_velocity, g.teff_gspphot, g.logg_gspphot"""
where_type = ''
if ASTRO_ONLY:
    where_type = " AND (n.nss_solution_type LIKE 'Orbital%' OR n.nss_solution_type = 'AstroSpectroSB1')"


def fetch(lo, hi, fn, depth=0):
    q = (f"SELECT {COLS} FROM {cfg.TAP_SCHEMA}.nss_two_body_orbit AS n JOIN {cfg.TAP_SCHEMA}.gaia_source AS g "
         f"ON n.source_id = g.source_id WHERE n.source_id >= {lo} AND n.source_id < {hi}{where_type}")
    for attempt in range(4):
        try:
            r = T.launch_job_async(q).get_results()
            break
        except Exception as e:
            print('retry', fn, str(e)[:120], flush=True); time.sleep(20)
    else:
        raise RuntimeError('failed ' + fn)
    if len(r) >= 100000 and depth < 6:            # row cap hit: split the range
        mid = (lo + hi) // 2
        fetch(lo, mid, fn.replace('.fits', 'a.fits'), depth + 1)
        fetch(mid, hi, fn.replace('.fits', 'b.fits'), depth + 1)
        return
    for c in r.colnames:
        if r[c].dtype == object or r[c].dtype.kind in 'OU':
            r[c] = [str(v) for v in r[c]]
    r.write(fn, overwrite=True)
    print(os.path.basename(fn), len(r), flush=True)


edges = np.linspace(0, 6.92e18, NCH + 1).astype(np.int64)
for i in range(NCH):
    fn = os.path.join(outdir, f'nss_chunk_{i:03d}.fits')
    if glob.glob(fn.replace('.fits', '*.fits')):
        continue
    fetch(int(edges[i]), int(edges[i + 1]), fn)
print('done; chunks in', outdir)

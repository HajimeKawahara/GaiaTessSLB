"""Shared configuration for the Gaia-NSS x TESS conjunction search.

Everything that changes between Gaia DR3 and DR4 is a parameter here (or an
environment variable), so that the whole chain can be rerun on DR4 by setting

    GT_RELEASE=dr4  GT_REF_EPOCH=2017.5  GT_NSS_GLOB='/path/to/dr4_nss_chunk_*.fits'
"""
import os

BASE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.environ.get('GT_RELEASE', 'dr3')          # tag used in output file names
REF_EPOCH = float(os.environ.get('GT_REF_EPOCH', '2016.0'))   # Julian year of t_periastron zero point
#   Gaia DR3: J2016.0 (JD 2457389.0);  Gaia DR4: J2017.5 (JD 2457936.875)
NSS_GLOB = os.environ.get('GT_NSS_GLOB', os.path.join(BASE, '..', 'nss_chunk_*.fits'))
TAP_URL = os.environ.get('GT_TAP_URL', 'https://gaia.ari.uni-heidelberg.de/tap')
TAP_SCHEMA = os.environ.get('GT_TAP_SCHEMA', 'gaia' + RELEASE)   # gaiadr3 / gaiadr4

CACHE = os.path.join(BASE, 'cache')
LCDIR = os.path.join(BASE, 'lc')
PLOTS = os.path.join(BASE, 'plots')
LOGS = os.path.join(BASE, 'logs')
AUX = os.path.join(BASE, 'aux')
for d in (CACHE, LCDIR, PLOTS, LOGS, AUX):
    os.makedirs(d, exist_ok=True)

def out(name):
    """Release-tagged product path, e.g. out('pool.fits') -> cache/dr3_pool.fits"""
    return os.path.join(CACHE, f'{RELEASE}_{name}')

# ---- selection -------------------------------------------------------------
ASTRO_TYPES = ('Orbital', 'AstroSpectroSB1', 'OrbitalTargetedSearch',
               'OrbitalTargetedSearchValidated', 'OrbitalAlternative',
               'OrbitalAlternativeValidated')
P_MIN, P_MAX = 50.0, 1500.0          # days
TMAG_MAX = 13.6                      # estimated TESS magnitude limit of the pool
COSI_ABS = 0.10                      # |cos i| < COSI_ABS  OR  |cos i| < COSI_NSIG * sigma
COSI_NSIG = 2.0

# ---- TESS / QLP ------------------------------------------------------------
QLP_MAX_SECTOR = int(os.environ.get('GT_QLP_MAX_SECTOR', '105'))
# Bandwidth policy (shared link saturated on 2026-11-15): <= 2 connections,
# <= ~0.25 MB/s in total, no single file > 1 MB, initial sample = top ~600 targets.
# Raise these (GT_NCONN=5 GT_RATE_KBPS=0 GT_NTARGETS=4000 GT_BUDGET_MB=4300) when bandwidth is free.
DOWNLOAD_BUDGET_MB = float(os.environ.get('GT_BUDGET_MB', '2200'))
N_CONN = int(os.environ.get('GT_NCONN', '2'))
RATE_KBPS = float(os.environ.get('GT_RATE_KBPS', '115'))     # per-connection cap [kB/s]; 0 = unlimited
MAX_FILE_MB = float(os.environ.get('GT_MAX_FILE_MB', '1.0'))
N_TARGETS = int(os.environ.get('GT_NTARGETS', '600'))

# ---- search ----------------------------------------------------------------
DUR_GRID_H = (2.0, 3.0, 4.5, 6.5, 9.0, 13.0, 18.0, 26.0, 40.0)   # trial durations [h]
SNR_THRESH = 7.0

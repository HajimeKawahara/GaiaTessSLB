"""Shared helpers for the ApJ "data behind the figures" export (apj_data).

Reads the light-curve analysis in ../lightcurve strictly read-only:
  * no byte code is written (sys.dont_write_bytecode),
  * every FITS write is blocked while the project modules are in use (the pulse-table cache of slb_fit.table() would be
    rewritten if it failed to load; here that raises instead),
  * the analysis folders are fingerprinted before and after (sizes and modification times).
Run:  /PROJECT_ROOT/.venv/bin/python -I <script>.py
"""
import sys, os, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
LC = "/PROJECT_ROOT/discovery/slb_paper/lightcurve"
LC2 = "/PROJECT_ROOT/discovery/slb_paper/lightcurve_v2"
RVJSON = "/PROJECT_ROOT/discovery/slb_paper/joint_v4/v02_results.json"
OUT = "/PROJECT_ROOT/ms/slb_apj/data"

# ---- values adopted in the manuscript ---------------------------------------------------------------------------------
T0_BJD = 2458488.7591          # mid-pulse, BJD_TDB, n = 0
T0_BTJD = 1488.7591            # the same minus 2457000
P_D = 79.60302                 # d
H_ADOPT_PPM = 1064.0           # pulse height
D_ADOPT_PPM = 513.0            # occultation depth
OCC_OFFSET_ADOPT_MIN = 27.588046456938855   # lc_results.json adopted.occultation.offset_from_phase_half_min ("28 +- 14 min")
SECTORS_MS = [6, 11, 12, 27, 30, 33, 34, 36, 37, 39, 65, 66, 87, 88, 90, 93, 94, 97]
COMPROMISED = (27, 88)         # pulse epochs kept in the fit but compromised
EXCLUDED = (87,)               # occultation epoch shown but not in the fit


def fingerprint(dirs=(LC, LC2, os.path.dirname(RVJSON))):
    """{path: (size, mtime_ns)} of every file below the analysis folders"""
    out = {}
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                fn = os.path.join(root, f)
                st = os.stat(fn)
                out[fn] = (st.st_size, st.st_mtime_ns)
    return out


def compare_fingerprints(a, b):
    changed = [k for k in a if k in b and a[k] != b[k]]
    new = [k for k in b if k not in a]
    gone = [k for k in a if k not in b]
    return changed, new, gone


def block_fits_writes():
    from astropy.io import fits

    def _blocked(self, *a, **k):
        raise RuntimeError("FITS write blocked: the export must not change the analysis folders")
    fits.HDUList.writeto = _blocked
    fits.PrimaryHDU.writeto = _blocked
    fits.ImageHDU.writeto = _blocked


def flag_of(kind, sector):
    """0 = in the joint fit; 1 = in the fit, compromised epoch; 2 = shown but not in the fit"""
    if kind in ("occ", "occultation") and sector in EXCLUDED:
        return 2
    if kind == "pulse" and sector in COMPROMISED:
        return 1
    return 0


def t_ephem_btjd(n):
    """adopted linear ephemeris of mid-pulse; half-integral n = phase 0.5 (no occultation offset)"""
    return T0_BTJD + P_D * n

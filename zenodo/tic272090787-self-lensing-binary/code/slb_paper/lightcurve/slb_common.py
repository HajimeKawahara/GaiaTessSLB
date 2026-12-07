"""Shared constants, paths and loaders for the light-curve analysis of TIC 272090787.
The FITS array container (save_arrays/load_arrays) and the layout of the own-photometry files are taken from
harden/refute_A_systematics/common.py (checked, reused unchanged so that both sets of phot files read the same way).
All times are BTJD = BJD_TDB - 2457000.
"""
import os, glob, json
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/PROJECT_ROOT/discovery"
QLP_DIR = os.path.join(ROOT, "gaia_tess/lc/787")
SPOC_DIRS = [os.path.join(ROOT, "gaia_tess/cand"), os.path.join(ROOT, "harden/refute_A_astrophysics/cache/spoc"),
             os.path.join(ROOT, "harden/extend_followup_coverage/dl/mast")]
OWN_PULSE_DIR = os.path.join(ROOT, "harden/refute_A_systematics/phot")
CUT_PULSE_DIR = os.path.join(ROOT, "harden/refute_A_systematics/cutouts")
OWN_OCC_DIR = os.path.join(HERE, "phot")
CUT_OCC_DIR = os.path.join(HERE, "cache", "tesscut")
S2MIN_DIRS = [os.path.join(HERE, "cache", "spoc2min"), os.path.join(ROOT, "harden/extend_followup_coverage/dl/mast")]
NEIGH_CSV = os.path.join(ROOT, "harden/refute_A_systematics/gaia_neighbours_240as.csv")

RA, DEC = 115.74719, -77.18865
T0_INI, P_INI = 1488.7630, 79.60280          # provisional ephemeris (BTJD, d)
PULSE = {0: 6, 2: 12, 7: 27, 8: 30, 9: 33, 10: 36, 11: 39, 20: 65, 28: 88, 30: 94, 31: 97}      # epoch n -> sector
OCC = {1.5: 11, 9.5: 34, 10.5: 37, 20.5: 66, 27.5: 87, 28.5: 90, 29.5: 93}                         # epoch n+0.5 -> sector
EXPTIME = {}                                                                                     # filled by loaders

# provisional physical values used ONLY for the fixed light-travel-time term and the WD-disc radius in the pulse shape
M1_PROV, M2_PROV, A_AU_PROV, R1_PROV = 0.94, 0.610, 0.419, 0.905
RWD_RSUN_PROV = 0.0125                      # cool 0.61 Msun CO white dwarf (order-of-magnitude; only shapes the ingress)
AU_LIGHT_S = 499.004784
# The *_PROV values above are kept ONLY for the nominal templates of the local fits and null scans (slb_fit.NOM), whose outputs
# (s05, s07, s11, s12, s16) were made with them.  The joint model (slb_joint) uses the final values of 15 Nov 2026 below.

# final stellar and orbital values (star_wd/star_wd_results.json, spectra/spec_results.json; 15 Nov 2026)
M1_FIN, M1_FIN_SIG = 1.00, 0.04             # Msun (MIST, [Fe/H] = +0.30)
R1_FIN, R1_FIN_SIG = 0.903, 0.014           # Rsun
FM_FIN, FM_FIN_SIG = 0.08997, 0.00075       # spectroscopic mass function [Msun] (FEROS, conjunction tied to the pulses)
RWD_RSUN_FIN, RWD_RSUN_FIN_SIG = 0.01256, 0.00041   # white-dwarf radius [Rsun]
ESINW_RV, ESINW_RV_SIG = 0.0022, 0.0045     # e sin(omega) from the FEROS velocities (external to the photometry)
RSUN_PER_AU = 215.032


def companion_mass(m1, fm, sini=1.0):
    """M2 from the mass function  M2^3 sin^3 i = fm (M1 + M2)^2  (fixed-point iteration; works on arrays)."""
    m1 = np.asarray(m1, float); fm = np.asarray(fm, float)
    m2 = np.full(np.broadcast(m1, fm).shape, 0.6)
    for _ in range(60):
        m2 = np.cbrt(fm * (m1 + m2) ** 2) / sini
    return m2


def system_scale(n=400000, seed=11):
    """Monte-Carlo propagation of (M1, f(M), R1) -> M2, a [AU], a/R1.  Kepler III with P = P_INI (its error is negligible),
    sin i = 1 (cos i = b R1/a = 0.006).  Returns dict of (mean, sd)."""
    rng = np.random.default_rng(seed)
    m1 = M1_FIN + M1_FIN_SIG * rng.normal(size=n); fm = FM_FIN + FM_FIN_SIG * rng.normal(size=n)
    r1 = R1_FIN + R1_FIN_SIG * rng.normal(size=n)
    m2 = companion_mass(m1, fm)
    a = np.cbrt((m1 + m2) * (P_INI / 365.25) ** 2)
    aR = a * RSUN_PER_AU / r1
    # lensing amplitude expected from these dynamical values (drawn after the quantities above so that they are unchanged):
    # R_E^2 = 4 G M2 a / c^2,  K = (2 R_E^2 - R_WD^2) / R1^2
    rwd = RWD_RSUN_FIN + RWD_RSUN_FIN_SIG * rng.normal(size=n)
    GM_SUN, C_LIGHT, AU_M, RSUN_M = 1.32712440018e20, 299792458.0, 1.495978707e11, 6.957e8
    re2 = 4 * GM_SUN * m2 * a * AU_M / C_LIGHT ** 2 / RSUN_M ** 2          # R_E^2 [Rsun^2]
    kpred = (2 * re2 - rwd ** 2) / r1 ** 2 * 1e6
    return dict(M2=(float(m2.mean()), float(m2.std())), a_AU=(float(a.mean()), float(a.std())), aR=(float(aR.mean()), float(aR.std())),
                M1=(M1_FIN, M1_FIN_SIG), R1=(R1_FIN, R1_FIN_SIG), fm=(FM_FIN, FM_FIN_SIG),
                R_E_Rsun=(float(np.sqrt(re2).mean()), float(np.sqrt(re2).std())), K_pred_ppm=(float(kpred.mean()), float(kpred.std())))


_SCALE = None


def scale():
    global _SCALE
    if _SCALE is None:
        _SCALE = system_scale()
    return _SCALE


def save_arrays(fn, **arrs):
    hdus = [fits.PrimaryHDU()]
    for k, v in arrs.items():
        hd = fits.Header()
        if isinstance(v, str):
            a = np.frombuffer(v.encode("utf-8"), dtype=np.uint8).copy(); hd["ISSTR"] = True
        else:
            a = np.asarray(v)
            if a.dtype == bool:
                a = a.astype(np.uint8); hd["ISBOOL"] = True
            if a.ndim == 0:
                a = a.reshape(1); hd["ISSCAL"] = True
        h = fits.ImageHDU(a, header=hd); h.header["KEYNAME"] = k
        hdus.append(h)
    fits.HDUList(hdus).writeto(fn, overwrite=True)


def load_arrays(fn):
    out = {}
    with fits.open(fn) as h:
        for hdu in h[1:]:
            k = hdu.header["KEYNAME"]
            a = np.array(hdu.data); a = a.astype(a.dtype.newbyteorder("="))
            if hdu.header.get("ISSTR"):
                out[k] = bytes(a.astype(np.uint8)).decode("utf-8")
            elif hdu.header.get("ISBOOL"):
                out[k] = a.astype(bool)
            elif hdu.header.get("ISSCAL"):
                out[k] = a[0]
            else:
                out[k] = a
    return out


def _native(a, dtype=float):
    return np.array(a, dtype=dtype)


def load_qlp(sector):
    """QLP: SAP_FLUX is normalised flux in the BESTAP circular aperture. Returns dict or None."""
    fn = os.path.join(QLP_DIR, f"qlp_s{sector:04d}_272090787.fits")
    if not os.path.exists(fn):
        return None
    with fits.open(fn) as h:
        d = h[1].data; hd0 = h[0].header; hd1 = h[1].header
        out = dict(t=_native(d["TIME"]), f=_native(d["SAP_FLUX"]), q=_native(d["QUALITY"], int),
                   bkg=_native(d["SAP_BKG"]), x=_native(d["SAP_X"]), y=_native(d["SAP_Y"]), orbit=_native(d["ORBITID"], int),
                   sector=sector, camera=int(hd0["CAMERA"]), ccd=int(hd0["CCD"]), bestap=str(hd1.get("BESTAP")),
                   calib=str(hd0.get("CALIB")))
        for alt in ("KSPSAP_FLUX", "DET_FLUX"):
            if alt in d.names:
                out["det"] = _native(d[alt])
    return out


def spoc_ffi_path(sector):
    cands = []
    for dd in SPOC_DIRS:
        cands += glob.glob(os.path.join(dd, f"spoc_s{sector}.fits")) + glob.glob(os.path.join(dd, f"spoc_s{sector:04d}.fits"))
        cands += glob.glob(os.path.join(dd, f"hlsp_tess-spoc_tess_phot_0000000272090787-s{sector:04d}_tess_v1_lc.fits"))
    return cands[0] if cands else None


def _load_spoc_file(fn):
    with fits.open(fn) as h:
        d = h[1].data; hd0 = h[0].header; hd1 = h[1].header
        ap = np.array(h[2].data)
        out = dict(t=_native(d["TIME"]), sap=_native(d["SAP_FLUX"]), pdc=_native(d["PDCSAP_FLUX"]),
                   sap_err=_native(d["SAP_FLUX_ERR"]), q=_native(d["QUALITY"], int), bkg=_native(d["SAP_BKG"]),
                   cx=_native(d["MOM_CENTR1"]), cy=_native(d["MOM_CENTR2"]), timecorr=_native(d["TIMECORR"]),
                   crowdsap=float(hd1.get("CROWDSAP")), flfrcsap=float(hd1.get("FLFRCSAP")),
                   camera=int(hd0["CAMERA"]), ccd=int(hd0["CCD"]), sector=int(hd0["SECTOR"]),
                   npix=int(((ap & 2) > 0).sum()), exptime_s=float(hd1.get("FRAMETIM", 2.0)) * float(hd1.get("NUM_FRM", 1)),
                   file=fn)
    return out


def load_spoc_ffi(sector):
    fn = spoc_ffi_path(sector)
    return _load_spoc_file(fn) if fn else None


def load_spoc_2min(sector):
    for dd in S2MIN_DIRS:
        g = glob.glob(os.path.join(dd, f"tess*-s{sector:04d}-0000000272090787-*-s_lc.fits"))
        if g:
            return _load_spoc_file(g[0])
    return None


def own_path(sector):
    for dd in (OWN_OCC_DIR, OWN_PULSE_DIR):
        fn = os.path.join(dd, f"phot_s{sector:04d}.fits")
        if os.path.exists(fn):
            return fn
    return None


def load_own(sector, cube=False):
    fn = own_path(sector)
    if fn is None:
        return None
    a = load_arrays(fn)
    a["meta"] = json.loads(a["meta"])
    if not cube:
        a.pop("Fs", None)
    a["file"] = fn
    return a


def cadence_days(t):
    dt = np.diff(t[np.isfinite(t)])
    return float(np.nanmedian(dt))

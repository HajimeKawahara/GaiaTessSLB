"""Shared helpers for the systematics tests of TIC 272090787 (independent of the search pipeline)."""
import os, glob
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
CUT = os.path.join(HERE, "cutouts")
QLP_DIR = "/PROJECT_ROOT/discovery/gaia_tess/lc/787"
SPOC_DIR = "/PROJECT_ROOT/discovery/gaia_tess/cand"

RA, DEC = 115.74719, -77.18865
T0, P = 1488.7630, 79.60280          # ephemeris (BTJD)
TC_H = 4.76                          # chord (h)
B_IMP = 0.33
U1, U2 = 0.45, 0.20                  # K0 V, TESS band (approximate quadratic limb darkening)
# n=19 (BTJD 3001.216, sector 62) is NOT observable: the star falls on CCD column ~16, outside the imaging area (cols 45-2092)
PULSE_SECTORS = {0: 6, 2: 12, 7: 27, 8: 30, 9: 33, 10: 36, 11: 39, 20: 65, 28: 88, 30: 94, 31: 97}


def tpred(n):
    return T0 + n * P


def template(t, t0, tc_h=TC_H, b=B_IMP, u1=U1, u2=U2, texp_d=0.0, nsub=9):
    """Self-lensing pulse for R_E << R1: A * I(mu)/<I> while the lens is on the disc. Returns shape for A=1.
    tc_h = chord duration (first to last contact) in hours. Exposure-averaged over texp_d."""
    t = np.atleast_1d(np.asarray(t, float))
    if texp_d > 0:
        off = (np.arange(nsub) + 0.5) / nsub - 0.5
        tt = t[:, None] + off[None, :] * texp_d
    else:
        tt = t[:, None]
    half = tc_h / 24.0 / 2.0
    x = (tt - t0) / half * np.sqrt(max(1 - b * b, 1e-6))
    r2 = x * x + b * b
    mu = np.sqrt(np.clip(1 - r2, 0, None))
    inten = (1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / (1 - u1 / 3 - u2 / 6)
    inten = np.where(r2 < 1, inten, 0.0)
    return inten.mean(axis=1)


PEAK_FACTOR = float(template([0.0], 0.0)[0])   # peak = PEAK_FACTOR * A


def local_fit(t, f, t0, tc_h=TC_H, win=1.0, order=2, texp_d=0.0, b=B_IMP, extra=None, minpts=12, need_both_sides=True,
              return_model=False):
    """Linear least squares: f = poly(order) + A * template in |t - t0| < win. Unweighted; error from residual rms.
    Returns dict(A, eA, rms, n, nin) or None."""
    m = np.isfinite(t) & np.isfinite(f) & (np.abs(t - t0) < win)
    if m.sum() < minpts:
        return None
    tt = t[m] - t0
    ff = f[m]
    tm = template(t[m], t0, tc_h, b=b, texp_d=texp_d)
    nin = int((tm > 0.5).sum())
    half = tc_h / 48.0
    if need_both_sides:
        nb = int((tt < -half).sum())
        na = int((tt > half).sum())
        if nin < 3 or nb < 4 or na < 4:
            return None
    cols = [tt ** k for k in range(order + 1)] + [tm]
    if extra is not None:
        for e in extra:
            cols.append(e[m] - np.nanmean(e[m]))
    X = np.vstack(cols).T
    try:
        coef, res, rk, sv = np.linalg.lstsq(X, ff, rcond=None)
    except np.linalg.LinAlgError:
        return None
    model = X @ coef
    r = ff - model
    dof = max(len(ff) - X.shape[1], 1)
    s2 = np.sum(r * r) / dof
    try:
        cov = np.linalg.inv(X.T @ X) * s2
    except np.linalg.LinAlgError:
        return None
    out = dict(A=float(coef[order + 1]), eA=float(np.sqrt(cov[order + 1, order + 1])), rms=float(np.sqrt(s2)),
               n=int(len(ff)), nin=nin, coef=coef)
    if return_model:
        base = X[:, :order + 1] @ coef[:order + 1]
        if extra is not None:
            base = base + X[:, order + 2:] @ coef[order + 2:]
        out.update(tt=tt, ff=ff, base=base, tm=tm, mask=m)
    return out


def load_qlp(sector):
    fn = os.path.join(QLP_DIR, f"qlp_s{sector:04d}_272090787.fits")
    with fits.open(fn) as h:
        d = h[1].data
        hd = h[0].header
        out = {k: np.array(d[k]) for k in d.names}
    out["sector"] = sector
    out["camera"] = hd.get("CAMERA")
    out["ccd"] = hd.get("CCD")
    return out


def qlp_sectors():
    return sorted(int(os.path.basename(f)[5:9]) for f in glob.glob(os.path.join(QLP_DIR, "qlp_s*_272090787.fits")))


def cutout_path(sector):
    g = glob.glob(os.path.join(CUT, f"tess-s{sector:04d}-*_astrocut.fits"))
    return g[0] if g else None


def load_cutout(sector):
    fn = cutout_path(sector)
    if fn is None:
        return None
    with fits.open(fn) as h:
        d = h[1].data
        out = dict(time=np.array(d["TIME"], float), flux=np.array(d["FLUX"], float), ferr=np.array(d["FLUX_ERR"], float),
                   qual=np.array(d["QUALITY"]), cad=np.arange(len(d)), hdr1=h[1].header.copy(), hdr0=h[0].header.copy(),
                   hdr2=h[2].header.copy(), ffi=np.array(d["FFI_FILE"]))
        try:
            out["raw"] = np.array(d["RAW_CNTS"], float)
        except Exception:
            pass
    out["sector"] = sector
    return out


def cadence_days(t):
    dt = np.diff(t[np.isfinite(t)])
    return float(np.nanmedian(dt))


# ---- array containers stored as FITS (one image extension per array; strings as byte arrays)
def save_arrays(fn, **arrs):
    hdus = [fits.PrimaryHDU()]
    for k, v in arrs.items():
        hd = fits.Header()
        if isinstance(v, str):
            a = np.frombuffer(v.encode("utf-8"), dtype=np.uint8).copy()
            hd["ISSTR"] = True
        else:
            a = np.asarray(v)
            if a.dtype == bool:
                a = a.astype(np.uint8); hd["ISBOOL"] = True
            if a.ndim == 0:
                a = a.reshape(1); hd["ISSCAL"] = True
        h = fits.ImageHDU(a, header=hd)
        h.header["KEYNAME"] = k
        hdus.append(h)
    fits.HDUList(hdus).writeto(fn, overwrite=True)


def load_arrays(fn):
    out = {}
    with fits.open(fn) as h:
        for hdu in h[1:]:
            k = hdu.header["KEYNAME"]
            a = np.array(hdu.data)
            a = a.astype(a.dtype.newbyteorder("="))
            if hdu.header.get("ISSTR"):
                out[k] = bytes(a.astype(np.uint8)).decode("utf-8")
            elif hdu.header.get("ISBOOL"):
                out[k] = a.astype(bool)
            elif hdu.header.get("ISSCAL"):
                out[k] = a[0]
            else:
                out[k] = a
    return out

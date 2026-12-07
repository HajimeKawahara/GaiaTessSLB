"""QLP light-curve access: URL construction, resumable download, reading/cleaning."""
import os, time
import numpy as np
import requests
from astropy.io import fits
import config as cfg

UA = {'User-Agent': 'python-requests (research script)'}


VERSIONS = ('v01', 'v02')     # sectors 74-79 were delivered as v02 only (found 2026-11-15)


def qlp_url(tic, sector, version='v01'):
    t = f'{int(tic):016d}'
    return (f'https://archive.stsci.edu/hlsps/qlp/s{sector:04d}/{t[0:4]}/{t[4:8]}/{t[8:12]}/{t[12:16]}/'
            f'hlsp_qlp_tess_ffi_s{sector:04d}-{t}_tess_{version}_llc.fits')


def lc_path(tic, sector):
    d = os.path.join(cfg.LCDIR, f'{int(tic) % 1000:03d}')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'qlp_s{sector:04d}_{int(tic)}.fits')


def miss_path(tic, sector):
    return lc_path(tic, sector).replace('.fits', '.404')


def fetch(tic, sector, session=None, timeout=90, retries=3):
    """Download one QLP light curve. Returns (status, nbytes): 'have','ok','404','err'."""
    p = lc_path(tic, sector)
    if os.path.exists(p) and os.path.getsize(p) > 5000:
        return 'have', 0
    if os.path.exists(miss_path(tic, sector)):
        return '404', 0
    s = session or requests
    vi = 0
    url = qlp_url(tic, sector, VERSIONS[vi])
    for k in range(retries + len(VERSIONS) - 1):
        try:
            r = s.get(url, timeout=timeout, headers=UA, stream=True)
            if r.status_code == 404:
                r.close()
                if vi + 1 < len(VERSIONS):            # try the next file version before recording a miss
                    vi += 1
                    url = qlp_url(tic, sector, VERSIONS[vi])
                    continue
                open(miss_path(tic, sector), 'w').close()
                return '404', 200
            if r.status_code == 200:
                clen = int(r.headers.get('Content-Length', 0))
                if clen > cfg.MAX_FILE_MB * 1e6:      # bandwidth policy: skip big files
                    r.close()
                    return 'big', 0
                buf = bytearray(); t0 = time.time()
                for chunk in r.iter_content(16384):
                    buf.extend(chunk)
                    if cfg.RATE_KBPS > 0:              # per-connection throttle
                        ahead = len(buf) / (cfg.RATE_KBPS * 1000.0) - (time.time() - t0)
                        if ahead > 0:
                            time.sleep(ahead)
                if len(buf) > 5000 and len(buf) % 2880 == 0:
                    tmp = p + '.part'
                    with open(tmp, 'wb') as f:
                        f.write(buf)
                    os.replace(tmp, p)
                    return 'ok', len(buf)
        except Exception:
            pass
        time.sleep(2 + 3 * k)
    return 'err', 0


def read_lc(path, flux='sap', good_only=True):
    """Read a QLP light curve.

    Returns dict with time (BTJD), sap (normalised raw SAP), det (QLP detrended: KSPSAP or DET),
    bkg, x, y, quality, orbit, plus header info.  good_only keeps QUALITY == 0 points with finite flux.
    """
    with fits.open(path, memmap=False) as f:
        h0 = f[0].header
        d = f[1].data
        names = [n.upper() for n in d.columns.names]
        t = np.array(d['TIME'], float)
        sap = np.array(d['SAP_FLUX'], float)
        detname = 'KSPSAP_FLUX' if 'KSPSAP_FLUX' in names else 'DET_FLUX'
        det = np.array(d[detname], float)
        sysrm = np.array(d['SYS_RM_FLUX'], float) if 'SYS_RM_FLUX' in names else np.full(len(t), np.nan)
        q = np.array(d['QUALITY'], np.int64)
        orb = np.array(d['ORBITID'], int)
        bkg = np.array(d['SAP_BKG'], float) if 'SAP_BKG' in names else np.full(len(t), np.nan)
        x = np.array(d['SAP_X'], float) if 'SAP_X' in names else np.full(len(t), np.nan)
        y = np.array(d['SAP_Y'], float) if 'SAP_Y' in names else np.full(len(t), np.nan)
        cad = np.array(d['CADENCENO'], int)
        info = dict(tic=h0.get('TICID'), sector=h0.get('SECTOR'), camera=h0.get('CAMERA'), ccd=h0.get('CCD'),
                    tmag=h0.get('TESSMAG'), ra=h0.get('RA_OBJ'), dec=h0.get('DEC_OBJ'))
    ok = np.isfinite(t) & np.isfinite(sap)
    if good_only:
        ok &= (q == 0)
    med = np.nanmedian(sap[ok]) if ok.any() else np.nan
    out = dict(time=t[ok], sap=sap[ok] / med, det=det[ok], sysrm=sysrm[ok], bkg=bkg[ok], x=x[ok], y=y[ok],
               quality=q[ok], orbit=orb[ok], cadence=cad[ok], sap_median=med, n_all=len(t), **info)
    if len(out['time']) > 3:
        out['dt'] = float(np.nanmedian(np.diff(out['time'])))
    else:
        out['dt'] = np.nan
    return out

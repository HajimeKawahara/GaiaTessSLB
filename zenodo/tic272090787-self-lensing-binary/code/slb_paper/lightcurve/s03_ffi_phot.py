"""Own FFI aperture photometry for the occultation sectors (11, 34, 37, 66, 87, 90, 93) from 15x15 TESScut cutouts.
Same approach as harden/refute_A_systematics/s02_photometry.py (checked and adapted; background = per-cadence plane fitted
to the time-variable part of the faintest 30 % of pixels more than 4 px from the target; square apertures of 1 px, 3x3, 5x5,
7x7 centred on the brightest pixel), so that the pulse-sector files made there and these files are homogeneous.
Output: phot/phot_sNNNN.fits (container readable with slb_common.load_own).
The TESScut TIME column carries the barycentric correction of the FFI (CCD reference), not of the target; the offset to the
target-specific SPOC time stamps is measured in s04_assemble.py.
"""
import sys, os, json, glob
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # needed under python -I
from slb_common import HERE, CUT_OCC_DIR, OWN_OCC_DIR, RA, DEC, save_arrays, cadence_days, OCC

os.makedirs(OWN_OCC_DIR, exist_ok=True)


def load_cutout(sector):
    g = glob.glob(os.path.join(CUT_OCC_DIR, f"tess-s{sector:04d}-*_15x15_astrocut.fits"))
    if not g:
        return None
    with fits.open(g[0]) as h:
        d = h[1].data
        out = dict(time=np.array(d["TIME"], float), flux=np.array(d["FLUX"], float), qual=np.array(d["QUALITY"]),
                   hdr0=h[0].header.copy(), hdr1=h[1].header.copy(), hdr2=h[2].header.copy(), file=g[0])
        out["timecorr"] = np.array(d["TIMECORR"], float) if "TIMECORR" in d.names else np.zeros(len(d))
    return out


def run(sector):
    c = load_cutout(sector)
    if c is None:
        print("no cutout", sector); return
    t, F, q = c["time"], c["flux"], c["qual"]
    nt, ny, nx = F.shape
    finite = np.isfinite(t) & np.isfinite(F).all(axis=(1, 2)) & (np.abs(F).sum(axis=(1, 2)) > 0)
    cadno = np.arange(nt)[finite]
    t, F, q, tcorr = t[finite], F[finite], q[finite], c["timecorr"][finite]
    w = WCS(c["hdr2"])
    xt, yt = w.all_world2pix([[RA, DEC]], 0)[0]
    med = np.nanmedian(F, axis=0)
    iy0, ix0 = int(round(yt)), int(round(xt))
    sub = med[iy0 - 1:iy0 + 2, ix0 - 1:ix0 + 2]
    dy, dx = np.unravel_index(np.argmax(sub), sub.shape)
    iy, ix = iy0 - 1 + dy, ix0 - 1 + dx
    yy, xx = np.mgrid[0:ny, 0:nx]
    rt = np.hypot(yy - iy, xx - ix)
    cand = rt > 4.0
    thr = np.percentile(med[cand], 30)
    sky = cand & (med <= thr)
    S0 = float(np.median(med[sky]))
    D = F[:, sky] - med[sky][None, :]
    Xs = np.vstack([np.ones(sky.sum()), xx[sky] - ix, yy[sky] - iy]).T
    pinv = np.linalg.pinv(Xs)
    coef0 = D @ pinv.T
    res = D - coef0 @ Xs.T
    sig = 1.4826 * np.median(np.abs(res - np.median(res, axis=1)[:, None]), axis=1)
    coef = coef0.copy()
    for i in range(len(t)):
        ok = np.abs(res[i]) < 4 * max(sig[i], 1e-6)
        if 10 < ok.sum() < len(ok):
            coef[i] = np.linalg.lstsq(Xs[ok], D[i, ok], rcond=None)[0]
    bkg_plane = coef[:, 0][:, None, None] + coef[:, 1][:, None, None] * (xx - ix)[None] + coef[:, 2][:, None, None] * (yy - iy)[None]
    bkg_flat = np.median(D, axis=1)
    Fs = F - S0 - bkg_plane
    Fs_flat = F - S0 - bkg_flat[:, None, None]

    def box(cy, cx, h):
        m = np.zeros((ny, nx), bool)
        m[max(cy - h, 0):cy + h + 1, max(cx - h, 0):cx + h + 1] = True
        return m

    aps = {"ap1": box(iy, ix, 0), "ap3": box(iy, ix, 1), "ap5": box(iy, ix, 2), "ap7": box(iy, ix, 3)}
    lc = {k: Fs[:, m].sum(axis=1) for k, m in aps.items()}
    lc_flat = {k: Fs_flat[:, m].sum(axis=1) for k, m in aps.items()}
    m5 = aps["ap5"]
    tot = Fs[:, m5].sum(axis=1)
    cenx = (Fs[:, m5] * xx[m5][None]).sum(axis=1) / tot
    ceny = (Fs[:, m5] * yy[m5][None]).sum(axis=1) / tot
    h1 = c["hdr1"]
    meta = dict(sector=sector, camera=int(c["hdr0"]["CAMERA"]), ccd=int(c["hdr0"]["CCD"]), nx=nx, ny=ny, xt=float(xt), yt=float(yt),
                ix=int(ix), iy=int(iy), S0=S0, nsky=int(sky.sum()), cad_d=cadence_days(t), nt=int(len(t)),
                cutout=os.path.basename(c["file"]), wcs={k: (float(v) if isinstance(v, (int, float)) else str(v))
                                                          for k, v in c["hdr2"].items() if k[:2] in ("CR", "CD", "CT", "PC") or k.startswith("CDELT")})
    save_arrays(os.path.join(OWN_OCC_DIR, f"phot_s{sector:04d}.fits"), t=t, q=q, cadno=cadno, timecorr=tcorr, med=med, sky=sky,
                bkg0=coef[:, 0] + S0, bkgx=coef[:, 1], bkgy=coef[:, 2], bkg_flat=bkg_flat + S0, cenx=cenx, ceny=ceny,
                Fs=Fs.astype(np.float32), **{"lc_" + k: v for k, v in lc.items()}, **{"lcflat_" + k: v for k, v in lc_flat.items()},
                **{"apmask_" + k: v for k, v in aps.items()}, meta=json.dumps(meta))
    print(f"S{sector}: cam {meta['camera']} ccd {meta['ccd']} nt={len(t)} cad={meta['cad_d']*1440:.2f} min target pix=({ix},{iy}) "
          f"wcs=({xt:.2f},{yt:.2f}) S0={S0:.1f} F1={np.median(lc['ap1']):.0f} F3={np.median(lc['ap3']):.0f} F5={np.median(lc['ap5']):.0f} "
          f"F7={np.median(lc['ap7']):.0f} e/s  flagged={int((q != 0).sum())}", flush=True)


if __name__ == "__main__":
    secs = [int(s) for s in sys.argv[1:]] or sorted(set(OCC.values()))
    for s in secs:
        run(s)

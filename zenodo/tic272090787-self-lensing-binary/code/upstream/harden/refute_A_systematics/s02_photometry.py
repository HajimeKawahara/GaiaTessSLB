"""Own aperture photometry from TESScut FFI cutouts with own local background.
Saves per-sector FITS container (phot/phot_sNNNN.fits): time, quality, background-subtracted cube, backgrounds, aperture light curves for the target,
>=10 neighbour stars / bright pixel groups and >=10 blank-sky apertures."""
import sys, os, json
import numpy as np
from scipy import ndimage
from astropy.wcs import WCS
from common import *

OUTD = os.path.join(HERE, "phot")
os.makedirs(OUTD, exist_ok=True)


def run(sector):
    c = load_cutout(sector)
    if c is None:
        print("no cutout", sector)
        return
    if np.nanmedian(np.abs(c["flux"])) < 1.0:
        print(f"S{sector}: cutout contains no science pixels (target off the imaging area) - skipped")
        return
    t, F, q = c["time"], c["flux"], c["qual"]
    nt, ny, nx = F.shape
    finite = np.isfinite(t) & np.isfinite(F).all(axis=(1, 2)) & (np.abs(F).sum(axis=(1, 2)) > 0)
    t, F, q = t[finite], F[finite], q[finite]
    cadno = c["cad"][finite]
    w = WCS(c["hdr2"])
    xt, yt = w.all_world2pix([[RA, DEC]], 0)[0]
    med = np.nanmedian(F, axis=0)
    # brightest pixel near the WCS position
    iy0, ix0 = int(round(yt)), int(round(xt))
    sub = med[iy0 - 1:iy0 + 2, ix0 - 1:ix0 + 2]
    dy, dx = np.unravel_index(np.argmax(sub), sub.shape)
    iy, ix = iy0 - 1 + dy, ix0 - 1 + dx
    yy, xx = np.mgrid[0:ny, 0:nx]
    rt = np.hypot(yy - iy, xx - ix)

    # ---- own background: faintest 30% of pixels that are > 4 px from the target; plane fit per cadence
    cand = rt > 4.0
    thr = np.percentile(med[cand], 30)
    sky = cand & (med <= thr)
    S0 = float(np.median(med[sky]))
    D = F[:, sky] - med[sky][None, :]          # time-variable part at the sky pixels
    Xs = np.vstack([np.ones(sky.sum()), xx[sky] - ix, yy[sky] - iy]).T
    # robust plane: two-pass sigma-clipped least squares
    coef = np.zeros((len(t), 3))
    pinv = np.linalg.pinv(Xs)
    coef0 = D @ pinv.T
    res = D - coef0 @ Xs.T
    sig = 1.4826 * np.median(np.abs(res - np.median(res, axis=1)[:, None]), axis=1)
    for i in range(len(t)):
        ok = np.abs(res[i]) < 4 * max(sig[i], 1e-6)
        if ok.sum() > 10:
            coef[i] = np.linalg.lstsq(Xs[ok], D[i, ok], rcond=None)[0]
        else:
            coef[i] = coef0[i]
    bkg_plane = coef[:, 0][:, None, None] + coef[:, 1][:, None, None] * (xx - ix)[None] + coef[:, 2][:, None, None] * (yy - iy)[None]
    bkg_flat = np.median(D, axis=1)            # simple median alternative
    Fs = F - S0 - bkg_plane                     # background-subtracted cube (plane)
    Fs_flat = F - S0 - bkg_flat[:, None, None]

    def box(cy, cx, h):
        m = np.zeros((ny, nx), bool)
        m[max(cy - h, 0):cy + h + 1, max(cx - h, 0):cx + h + 1] = True
        return m

    aps = {"ap1": box(iy, ix, 0), "ap3": box(iy, ix, 1), "ap5": box(iy, ix, 2)}
    aps["ring"] = aps["ap5"] & ~aps["ap3"]
    aps["ap7"] = box(iy, ix, 3)
    lc = {k: Fs[:, m].sum(axis=1) for k, m in aps.items()}
    lc_flat = {k: Fs_flat[:, m].sum(axis=1) for k, m in aps.items()}
    lc_raw = {k: F[:, m].sum(axis=1) for k, m in aps.items()}       # no background subtraction at all

    # flux-weighted centroid of the target in 5x5 (bkg-subtracted)
    m5 = aps["ap5"]
    tot = Fs[:, m5].sum(axis=1)
    cenx = (Fs[:, m5] * xx[m5][None]).sum(axis=1) / tot
    ceny = (Fs[:, m5] * yy[m5][None]).sum(axis=1) / tot

    # ---- neighbour stars: local maxima of the median image, >= 3.5 px from target, >= 1 px from the edge
    small = nx < 21
    nstar_max = 10 if small else 14
    bh = 0 if small else 1                      # blank half-size: 2x2 boxes in 15x15 cutouts, 3x3 otherwise

    def bbox(cy, cx):
        m = np.zeros((ny, nx), bool)
        if small:
            m[cy:cy + 2, cx:cx + 2] = True
        else:
            m[cy - 1:cy + 2, cx - 1:cx + 2] = True
        return m

    mx = ndimage.maximum_filter(med, size=3)
    peaks = (med == mx) & (rt >= 3.5) & (yy >= 1) & (yy <= ny - 2) & (xx >= 1) & (xx <= nx - 2) & (med - S0 > 0)
    py, px = np.where(peaks)
    order = np.argsort(-med[py, px])
    nb = []
    used = np.zeros((ny, nx), bool) | box(iy, ix, 2)
    for j in order:
        m = box(py[j], px[j], 1)
        if (m & used).any():
            continue
        used |= m
        nb.append((int(py[j]), int(px[j])))
        if len(nb) >= nstar_max:
            break
    # if fewer than 10 isolated maxima, add bright non-overlapping 3x3 pixel groups
    if len(nb) < 10:
        sm = ndimage.uniform_filter(med, size=3)
        cand_idx = np.argsort(-sm.ravel())
        for k in cand_idx:
            cy, cx = divmod(int(k), nx)
            if cy < 1 or cy > ny - 2 or cx < 1 or cx > nx - 2 or rt[cy, cx] < 3.5:
                continue
            m = box(cy, cx, 1)
            if (m & used).any():
                continue
            used |= m
            nb.append((cy, cx))
            if len(nb) >= 10:
                break
    nb_lc = np.array([Fs[:, box(cy, cx, 1)].sum(axis=1) for cy, cx in nb])
    nb_med = np.array([med[box(cy, cx, 1)].sum() - 9 * S0 for cy, cx in nb])

    # ---- blank apertures: faintest non-overlapping boxes (3x3, or 2x2 in the small cutouts), away from target and stars
    if small:
        sm = (med + np.roll(med, -1, 0) + np.roll(med, -1, 1) + np.roll(np.roll(med, -1, 0), -1, 1)) / 4.0
        sm[-1, :] = np.inf; sm[:, -1] = np.inf
    else:
        sm = ndimage.uniform_filter(med, size=3)
    cand_idx = np.argsort(sm.ravel())
    bl = []
    usedb = used.copy() | box(iy, ix, 3)
    for k in cand_idx:
        cy, cx = divmod(int(k), nx)
        if small:
            if cy > ny - 2 or cx > nx - 2:
                continue
        elif cy < 1 or cy > ny - 2 or cx < 1 or cx > nx - 2:
            continue
        m = bbox(cy, cx)
        if (m & usedb).any():
            continue
        usedb |= m
        bl.append((cy, cx))
        if len(bl) >= 14:
            break
    npb = 4 if small else 9
    bl_lc = np.array([Fs[:, bbox(cy, cx)].sum(axis=1) for cy, cx in bl])
    bl_lc_flat = np.array([Fs_flat[:, bbox(cy, cx)].sum(axis=1) for cy, cx in bl])
    bl_med = np.array([med[bbox(cy, cx)].sum() - npb * S0 for cy, cx in bl])

    h1 = c["hdr1"]
    meta = dict(sector=sector, camera=int(c["hdr0"]["CAMERA"]), ccd=int(c["hdr0"]["CCD"]), nx=nx, ny=ny,
                xt=float(xt), yt=float(yt), ix=int(ix), iy=int(iy), S0=S0, nsky=int(sky.sum()),
                col0=int(h1.get("1CRV4P")), row0=int(h1.get("2CRV4P")),
                ccd_col=float(h1.get("1CRV4P") + xt - (h1.get("1CRPX4", 1) - 1) if False else 0.0),
                cad_d=cadence_days(t), nt=int(len(t)), nb=nb, bl=bl, blank_npix=npb,
                data_rel=c["hdr0"].get("DATA_REL"), procver=str(c["hdr0"].get("PROCVER")))
    save_arrays(os.path.join(OUTD, f"phot_s{sector:04d}.fits"), t=t, q=q, cadno=cadno, med=med, sky=sky,
                        bkg0=coef[:, 0] + S0, bkgx=coef[:, 1], bkgy=coef[:, 2], bkg_flat=bkg_flat + S0,
                        cenx=cenx, ceny=ceny, nb_lc=nb_lc, nb_med=nb_med, bl_lc=bl_lc, bl_lc_flat=bl_lc_flat, bl_med=bl_med,
                        Fs=Fs.astype(np.float32),
                        **{"lc_" + k: v for k, v in lc.items()}, **{"lcflat_" + k: v for k, v in lc_flat.items()},
                        **{"lcraw_" + k: v for k, v in lc_raw.items()},
                        **{"apmask_" + k: v for k, v in aps.items()}, meta=json.dumps(meta))
    print(f"S{sector}: nt={len(t)} cad={meta['cad_d']*1440:.2f} min target pix=({ix},{iy}) wcs=({xt:.2f},{yt:.2f}) "
          f"S0={S0:.1f} F1={np.median(lc['ap1']):.0f} F3={np.median(lc['ap3']):.0f} F5={np.median(lc['ap5']):.0f} "
          f"nstars={len(nb)} nblank={len(bl)} flagged={int((q != 0).sum())}", flush=True)


if __name__ == "__main__":
    secs = [int(s) for s in sys.argv[1:]] or sorted(set(PULSE_SECTORS.values()))
    for s in secs:
        run(s)

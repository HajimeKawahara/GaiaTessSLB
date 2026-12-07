"""Dilution (crowding) of every photometric product, per sector.
(A) Own FFI apertures: scene model = Gaia DR3 sources within 240 arcsec (TESS magnitudes from G, BP-RP with the Stassun et al.
    2019 relation) convolved with a pixel-integrated double-Gaussian PRF fitted to the median cutout image of each sector
    (free: target flux and position, core widths, halo fraction and width, constant background, flux ratio of the G = 13.65
    neighbour 26.7 arcsec away).  share(ap) = target flux in aperture / total stellar flux in aperture.
    The flux ratio of that neighbour is FIXED to the Gaia-based value (T = 13.03, 6.4 % of the target): leaving it free is
    unstable with a double-Gaussian PRF at 1.27 px separation (fitted ratios scatter from 0 to 0.19) and is only reported.
(B) Validation: the same scene model evaluated in the SPOC photometric aperture is compared with the SPOC CROWDSAP keyword
    (an independent PRF-based estimate) for every sector that has a TESS-SPOC light curve.
(C) Adopted shares: own apertures -> scene model; SPOC SAP -> CROWDSAP; SPOC PDCSAP -> 1 (already corrected);
    QLP -> 1 for the circular r = 3 px aperture sectors (QLP adds the TIC-predicted target flux to a difference-image flux, so
    it is deblended by construction); QLP S94/S97 (new 3x3 square aperture, method undocumented here) -> unknown, cross-check only.
    A calibration of the relative flux scales on the star's rotational modulation was tried and abandoned: in 3-h bins the
    product-to-product slopes scatter between 0.2 and 6, i.e. the slow variations are dominated by product-specific systematics.
Output: dilution.json
"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.special import erf
from scipy.optimize import least_squares
from astropy.io import fits
from astropy.wcs import WCS
from slb_common import *

nb = pd.read_csv(NEIGH_CSV)
c = nb.phot_bp_mean_mag - nb.phot_rp_mean_mag
nb["T"] = np.where(np.isfinite(c), nb.phot_g_mean_mag - 0.00522555 * c ** 3 + 0.0891337 * c ** 2 - 0.633923 * c + 0.0324473,
                   nb.phot_g_mean_mag - 0.430)
nb["frac"] = 10 ** (-0.4 * (nb["T"] - nb["T"].iloc[0]))
JN = int(np.argmin(np.abs(nb.sep_arcsec - 26.72)))          # the G = 13.65 neighbour
SECTORS = sorted(set(PULSE.values()) | set(OCC.values()))


def cutout_wcs(sector):
    g = glob.glob(os.path.join(CUT_OCC_DIR, f"tess-s{sector:04d}-*_astrocut.fits")) + \
        glob.glob(os.path.join(CUT_PULSE_DIR, f"tess-s{sector:04d}-*_astrocut.fits"))
    with fits.open(g[0]) as h:
        return WCS(h[2].header), g[0]


def gpix(xc, yc, sx, sy, yy, xx):
    """pixel-integrated separable Gaussian with unit total flux"""
    fx = 0.5 * (erf((xx + 0.5 - xc) / (np.sqrt(2) * sx)) - erf((xx - 0.5 - xc) / (np.sqrt(2) * sx)))
    fy = 0.5 * (erf((yy + 0.5 - yc) / (np.sqrt(2) * sy)) - erf((yy - 0.5 - yc) / (np.sqrt(2) * sy)))
    return fx * fy


def prf(xc, yc, p, yy, xx):
    sx, sy, fh, sh = p
    return (1 - fh) * gpix(xc, yc, sx, sy, yy, xx) + fh * gpix(xc, yc, sh, sh, yy, xx)


def scene(sector):
    o = load_own(sector)
    med = o["med"]; ny, nx = med.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    w, fn = cutout_wcs(sector)
    xy = w.all_world2pix(np.column_stack([nb.ra.values, nb.dec.values]), 0)
    # proper motion of the target between Gaia epoch 2016.0 and the sector is < 0.5 arcsec: ignored
    dxy = xy - xy[0]
    inside = (np.abs(dxy[:, 0]) < nx) & (np.abs(dxy[:, 1]) < ny)
    idx = np.where(inside)[0]
    iy, ix = o["meta"]["iy"], o["meta"]["ix"]
    fitmask = (np.abs(yy - iy) <= 4) & (np.abs(xx - ix) <= 4)

    def model(p, full=False):
        F, x0, y0, sx, sy, fh, sh, bkg, rn = p
        shp = (sx, sy, fh, sh)
        tgt = F * prf(x0, y0, shp, yy, xx)
        oth = np.zeros_like(tgt)
        for j in idx[1:]:
            fr = rn if j == JN else nb.frac.values[j]
            oth += F * fr * prf(x0 + dxy[j, 0], y0 + dxy[j, 1], shp, yy, xx)
        if full:
            return tgt, oth, bkg
        return tgt + oth + bkg

    def resid(p):
        m = model(p)
        return ((m - med) / np.sqrt(np.abs(med) + 25.0))[fitmask]        # ~Poisson weighting of the mean image

    p0 = [med[fitmask].sum() * 1.05, o["meta"]["xt"], o["meta"]["yt"], 0.75, 0.75, 0.15, 2.0, np.percentile(med, 10), nb.frac.values[JN]]
    lo = [0, ix - 1.5, iy - 1.5, 0.3, 0.3, 0.0, 1.2, -500, 0.0]
    hi = [np.inf, ix + 1.5, iy + 1.5, 1.5, 1.5, 0.6, 5.0, 2000, 0.3]
    r = least_squares(resid, p0, bounds=(lo, hi))
    out = {}
    for label, pp in (("free_nbr", r.x), ("gaia_nbr", np.r_[r.x[:8], nb.frac.values[JN]])):
        tgt, oth, bkg = model(pp, full=True)
        sh = {}
        for ap in ("ap1", "ap3", "ap5", "ap7"):
            m = o["apmask_" + ap]
            sh[ap] = float(tgt[m].sum() / (tgt[m].sum() + oth[m].sum()))
        out[label] = sh
    # data-based alternative: target model flux / observed (own-background-subtracted) flux in the aperture
    tgt, oth, bkg = model(r.x, full=True)
    out["data_denominator"] = {ap: float(tgt[o["apmask_" + ap]].sum() / np.median(o["lc_" + ap])) for ap in ("ap1", "ap3", "ap5", "ap7")}
    out["encircled"] = {ap: float(tgt[o["apmask_" + ap]].sum() / r.x[0]) for ap in ("ap1", "ap3", "ap5", "ap7")}
    out["fit"] = dict(F=float(r.x[0]), x0=float(r.x[1]), y0=float(r.x[2]), sx=float(r.x[3]), sy=float(r.x[4]), fhalo=float(r.x[5]),
                      shalo=float(r.x[6]), bkg=float(r.x[7]), nbr_ratio_fit=float(r.x[8]), nbr_ratio_gaia=float(nb.frac.values[JN]),
                      nbr_dx=float(dxy[JN, 0]), nbr_dy=float(dxy[JN, 1]), S0_own=float(o["meta"]["S0"]),
                      rms_rel=float(np.std(((model(r.x) - med) / med)[fitmask & (med > 300)])))
    return out, o


def spoc_aperture_share(sector, sc_fit, o):
    """scene-model share inside the SPOC aperture (mapped onto the cutout grid through both WCS)"""
    fn = spoc_ffi_path(sector)
    if fn is None:
        return None
    with fits.open(fn) as h:
        ap = np.array(h[2].data); ws = WCS(h[2].header); crowd = float(h[1].header["CROWDSAP"])
    wc, _ = cutout_wcs(sector)
    py, px = np.where((ap & 2) > 0)
    sky = ws.all_pix2world(np.column_stack([px, py]), 0)
    xy = wc.all_world2pix(sky, 0)
    ix = np.rint(xy[:, 0]).astype(int); iy = np.rint(xy[:, 1]).astype(int)
    off = float(np.max(np.hypot(xy[:, 0] - ix, xy[:, 1] - iy)))
    ny, nx = o["med"].shape
    m = np.zeros((ny, nx), bool)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    m[iy[ok], ix[ok]] = True
    return m, crowd, off, int(ok.sum()), int(len(ix))


def main():
    res = {}
    cmp_rows = []
    for sec in SECTORS:
        o = load_own(sec)
        med = o["med"]; ny, nx = med.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        w, fn = cutout_wcs(sec)
        xy = w.all_world2pix(np.column_stack([nb.ra.values, nb.dec.values]), 0)
        dxy = xy - xy[0]
        idx = np.where((np.abs(dxy[:, 0]) < nx) & (np.abs(dxy[:, 1]) < ny))[0]
        sc, _ = scene(sec)
        f = sc["fit"]

        def shares(mask_dict, shp, x0, y0, dT=0.0):
            tgt = prf(x0, y0, shp, yy, xx)
            oth = np.zeros_like(tgt)
            for j in idx[1:]:
                oth += nb.frac.values[j] * 10 ** (-0.4 * dT) * prf(x0 + dxy[j, 0], y0 + dxy[j, 1], shp, yy, xx)
            return {k: float(tgt[m].sum() / (tgt[m].sum() + oth[m].sum())) for k, m in mask_dict.items()}

        masks = {ap: o["apmask_" + ap] for ap in ("ap1", "ap3", "ap5", "ap7")}
        sp = spoc_aperture_share(sec, f, o)
        if sp is not None:
            masks["spoc"] = sp[0]
        shp = (f["sx"], f["sy"], f["fhalo"], f["shalo"])
        nom = shares(masks, shp, f["x0"], f["y0"])
        # systematic variants: neighbour fluxes +-0.1 mag; single-Gaussian PRF of the same core; broader halo
        var = [shares(masks, shp, f["x0"], f["y0"], dT=+0.1), shares(masks, shp, f["x0"], f["y0"], dT=-0.1),
               shares(masks, (f["sx"], f["sy"], 0.0, 2.0), f["x0"], f["y0"]),
               shares(masks, (f["sx"], f["sy"], min(f["fhalo"] * 1.5, 0.6), f["shalo"] * 1.3), f["x0"], f["y0"])]
        sig = {k: float(max(abs(v[k] - nom[k]) for v in var)) for k in nom}
        row = dict(own={k: nom[k] for k in ("ap1", "ap3", "ap5", "ap7")}, own_sigma={k: sig[k] for k in ("ap1", "ap3", "ap5", "ap7")},
                   scene_fit=f, free_nbr_shares=sc["free_nbr"], encircled=sc["encircled"])
        s = load_spoc_ffi(sec)
        if s is not None:
            row["spoc_crowdsap"] = s["crowdsap"]; row["spoc_flfrcsap"] = s["flfrcsap"]; row["spoc_npix"] = s["npix"]
            row["scene_in_spoc_aperture"] = nom.get("spoc"); row["scene_in_spoc_aperture_sigma"] = sig.get("spoc")
            row["spoc_aperture_mapping"] = dict(max_offset_px=sp[2], npix_in_cutout=sp[3], npix=sp[4])
            cmp_rows.append((sec, nom["spoc"], s["crowdsap"]))
        m2 = load_spoc_2min(sec)
        if m2 is not None:
            row["s2min_crowdsap"] = m2["crowdsap"]; row["s2min_flfrcsap"] = m2["flfrcsap"]
        q = load_qlp(sec)
        if q is not None:
            row["qlp_bestap"] = q["bestap"]
            if ":" in q["bestap"]:
                row["qlp_share_adopted"] = 1.0
                row["qlp_note"] = "difference-image flux in r = 3 px + TIC flux: deblended by construction; flux scale not verifiable here (few %)"
            else:
                # new QLP product (S94, S97): 3x3 square aperture.  It follows the own 3x3 photometry point by point; the ratio of
                # the high-pass scatter gives the ratio of the normalising fluxes (same pixels, same photon noise).
                from scipy.ndimage import median_filter
                i = np.searchsorted(o["t"], q["t"]).clip(1, len(o["t"]) - 1)
                i = np.where(np.abs(o["t"][i - 1] - q["t"]) < np.abs(o["t"][i] - q["t"]), i - 1, i)      # nearest cadence
                ok = (q["q"] == 0) & np.isfinite(q["f"]) & (np.abs(o["t"][i] - q["t"]) < 0.001) & (o["q"][i] == 0) & np.isfinite(o["lc_ap3"][i])
                a = q["f"][ok] / np.nanmedian(q["f"][ok]); b3 = o["lc_ap3"][i][ok] / np.nanmedian(o["lc_ap3"][i][ok])
                ha = a - median_filter(a, 31); hb = b3 - median_filter(b3, 31)
                ratio = float(np.std(ha) / np.std(hb)); cc = float(np.corrcoef(ha, hb)[0, 1])
                row["qlp_vs_own3_rms_ratio"] = ratio; row["qlp_vs_own3_corr"] = cc
                row["qlp_share_adopted"] = float(nom["ap3"] * ratio)
                row["qlp_note"] = "3x3 aperture normalised by a larger (TIC-based) flux; share = own 3x3 share x high-pass rms ratio"
                print(f"      QLP 3x3 product: correlation with own 3x3 = {cc:.3f}, rms ratio {ratio:.3f} -> effective share {row['qlp_share_adopted']:.3f}")
        res[sec] = row
        print(f"S{sec:3d} share own 1px/3x3/5x5/7x7 = {nom['ap1']:.3f} {nom['ap3']:.3f} {nom['ap5']:.3f} {nom['ap7']:.3f}"
              f"  (+-{sig['ap3']:.3f}, {sig['ap5']:.3f})  PRF sx,sy {f['sx']:.2f},{f['sy']:.2f} halo {f['fhalo']:.2f}/{f['shalo']:.2f}"
              f"  enc3 {sc['encircled']['ap3']:.3f} enc5 {sc['encircled']['ap5']:.3f}  nbr at ({f['nbr_dx']:+.2f},{f['nbr_dy']:+.2f}) px"
              + (f" | scene in SPOC aperture {nom['spoc']:.4f} vs CROWDSAP {s['crowdsap']:.4f} (npix {s['npix']}, map off {sp[2]:.2f} px)" if s is not None else "")
              + (f" | QLP ap {q['bestap']}" if q is not None else ""), flush=True)
    if cmp_rows:
        a = np.array(cmp_rows)
        d = a[:, 1] - a[:, 2]
        print(f"scene model minus CROWDSAP over {len(d)} sectors: mean {d.mean():+.4f}, rms {d.std():.4f}, max |d| {np.abs(d).max():.4f}")
        res["validation"] = dict(n=int(len(d)), mean_diff=float(d.mean()), rms_diff=float(d.std()), max_abs=float(np.abs(d).max()))
    # adopted systematic uncertainty of any share: quadrature of model variants and the scene-vs-CROWDSAP rms (>= 0.01)
    res["share_sys_adopted"] = float(max(0.01, np.hypot(res["validation"]["rms_diff"], abs(res["validation"]["mean_diff"])))) if cmp_rows else 0.015
    json.dump(res, open(os.path.join(HERE, "dilution.json"), "w"), indent=1)
    print("adopted systematic uncertainty of the share:", res["share_sys_adopted"])


if __name__ == "__main__":
    main()

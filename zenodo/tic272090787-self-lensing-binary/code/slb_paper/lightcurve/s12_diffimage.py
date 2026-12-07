"""Difference-image localisation of the occultation dip in the sectors 11, 34, 37, 66, 90, 93 (and 87, reported separately).

Per sector: every pixel light curve of the own background-subtracted cube is fitted in the event window (+-1 d, restricted
to the continuous data segment and to cadences not flagged by QLP, exactly as the aperture light curve) with the same
polynomial order as the aperture light curve plus the occultation template; the coefficient map dF(x, y) [e-/s] is the
"difference image" of the dip (in-occultation minus out-of-occultation, optimally weighted).  The map is fitted with the PRF
of that sector (double Gaussian from the scene fit of s04_dilution.py) with free amplitude and position (+ constant).
Uncertainties are empirical: the same per-pixel fit at event-free trial centres of the sector gives null maps; a synthetic dip
of the measured amplitude centred on the target is added to each null map and its centroid is fitted; the scatter of these
centroids is the centroid error, and the offsets of the real maps are compared with it.
Also: a two-source fit (target and the G = 13.65 neighbour 26.7 arcsec away at fixed positions) of the dip amplitude.
Output: diffimage.json, fig_diag_diffimage.png (diagnostic)
"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from slb_common import *
import slb_data as D, slb_fit as F

DIL = json.load(open(os.path.join(HERE, "dilution.json")))
WIN = 1.0
PIX = 21.0


def gpix(xc, yc, sx, sy, yy, xx):
    fx = 0.5 * (erf((xx + 0.5 - xc) / (np.sqrt(2) * sx)) - erf((xx - 0.5 - xc) / (np.sqrt(2) * sx)))
    fy = 0.5 * (erf((yy + 0.5 - yc) / (np.sqrt(2) * sy)) - erf((yy - 0.5 - yc) / (np.sqrt(2) * sy)))
    return fx * fy


def prf(xc, yc, f, yy, xx):
    return (1 - f["fhalo"]) * gpix(xc, yc, f["sx"], f["sy"], yy, xx) + f["fhalo"] * gpix(xc, yc, f["shalo"], f["shalo"], yy, xx)


def amp_map(t, cube, tc, exp_d, order, good, lo=-WIN, hi=WIN):
    """per-pixel linear fit: returns coefficient map of the (positive = dip) occultation template and the rms map"""
    m = good & (t > tc + lo) & (t < tc + hi)
    if m.sum() < 30:
        return None
    x = t[m] - tc
    tm = -F.occ_template(t[m], tc, exp_d)                      # negative during the occultation
    X = np.column_stack([F.poly_design(x, order), tm])
    Y = cube[m].reshape(m.sum(), -1)
    co, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ co
    s2 = (res ** 2).sum(axis=0) / (m.sum() - X.shape[1])
    cinv = np.linalg.inv(X.T @ X)[-1, -1]
    ny, nx = cube.shape[1:]
    return co[-1].reshape(ny, nx), np.sqrt(s2 * cinv).reshape(ny, nx)        # dip depth in e-/s per pixel (positive = flux lost)


def fit_centroid(dimg, dsig, f, x0, y0, yy, xx, box=2):
    sl = (np.abs(yy - round(y0)) <= box) & (np.abs(xx - round(x0)) <= box)

    def resid(p):
        return ((p[2] * prf(p[0], p[1], f, yy[sl], xx[sl]) + p[3] - dimg[sl]) / dsig[sl]).ravel()

    r = least_squares(resid, [x0, y0, max(dimg[sl].sum(), 1e-3), 0.0], bounds=([x0 - 2.5, y0 - 2.5, -np.inf, -np.inf], [x0 + 2.5, y0 + 2.5, np.inf, np.inf]))
    return r.x


def run(sec, epn):
    o = load_own(sec, cube=True)
    s = D.series(sec, "own_ap5", qlp_mask=(sec != 87))        # sector 87 is entirely flagged by QLP: analysed unmasked, reported separately
    t = s["t"]; good = s["good"]
    cube = o["Fs"].astype(float)
    ny, nx = cube.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    f = DIL[str(sec)]["scene_fit"]
    x0, y0 = f["x0"], f["y0"]
    xn, yn = x0 + f["nbr_dx"], y0 + f["nbr_dy"]
    tc = T0_INI + epn * P_INI + F.NOM["occ_off_d"]
    import pandas as pd
    ep = pd.read_csv(os.path.join(HERE, "epoch_products.csv"))
    sel = ep[(ep.kind == "occ") & (np.abs(ep.epoch - epn) < 1e-6) & (ep["product"] == "own_ap5")]
    order = int(sel.order.iloc[0]) if len(sel) else 2
    lo, hi = F.segment_limits(t[good], tc, WIN)               # same continuous segment as the light-curve fit
    am = amp_map(t, cube, tc, s["exp_d"], order, good, lo, hi)
    dimg, dsig = am
    p = fit_centroid(dimg, dsig, f, x0, y0, yy, xx)
    Ftot = f["F"]                                              # total target flux of the scene model (e-/s)
    # two-source linear fit at fixed positions (target, neighbour) + constant, 5x5 box
    sl = (np.abs(yy - round(y0)) <= 2) & (np.abs(xx - round(x0)) <= 2)
    A = np.column_stack([prf(x0, y0, f, yy[sl], xx[sl]).ravel(), prf(xn, yn, f, yy[sl], xx[sl]).ravel(), np.ones(sl.sum())]) / dsig[sl].ravel()[:, None]
    co2, *_ = np.linalg.lstsq(A, (dimg[sl] / dsig[sl]).ravel(), rcond=None)
    # empirical null maps
    centres = F.all_event_centres()
    nulls = []
    for c in np.arange(t[good].min() + WIN, t[good].max() - WIN, 0.25):
        if np.min(np.abs(centres - c)) < 0.5 or not F.coverage_ok(t[good], c, lo, hi, F.NOM["chord_h"] / 24):
            continue
        a = amp_map(t, cube, c, s["exp_d"], order, good, lo, hi)
        if a is not None:
            nulls.append(a[0])
    nulls = np.array(nulls)
    synth = p[2] * prf(x0, y0, f, yy, xx)
    cen, two = [], []
    for nm in nulls:
        q = fit_centroid(nm + synth, dsig, f, x0, y0, yy, xx)
        cen.append(q[:2])
        c2, *_ = np.linalg.lstsq(A, ((nm + synth)[sl] / dsig[sl]).ravel(), rcond=None)
        two.append(c2[:2])
    cen = np.array(cen); two = np.array(two)
    ex, ey = np.std(cen[:, 0]), np.std(cen[:, 1])
    # sky offsets (arcsec) of the fitted dip position from the target, through the cutout WCS
    g = glob.glob(os.path.join(CUT_OCC_DIR, f"tess-s{sec:04d}-*_15x15_astrocut.fits"))
    with fits.open(g[0]) as h:
        w = WCS(h[2].header)
    sky = w.all_pix2world([[p[0], p[1]], [x0, y0], [xn, yn]], 0)
    cosd = np.cos(np.radians(sky[1, 1]))
    off = ((sky[0, 0] - sky[1, 0]) * cosd * 3600, (sky[0, 1] - sky[1, 1]) * 3600)
    # Jacobian pixel -> sky for the error ellipse
    eps = 0.01
    jx = (w.all_pix2world([[x0 + eps, y0]], 0)[0] - sky[1]) / eps; jy = (w.all_pix2world([[x0, y0 + eps]], 0)[0] - sky[1]) / eps
    Jm = np.array([[jx[0] * cosd * 3600, jy[0] * cosd * 3600], [jx[1] * 3600, jy[1] * 3600]])
    covpix = np.cov((cen - cen.mean(axis=0)).T)
    covsky = Jm @ covpix @ Jm.T
    out = dict(sector=sec, epoch=epn, order=order, n_null=int(len(nulls)), dx_px=float(p[0] - x0), dy_px=float(p[1] - y0), ex_px=float(ex), ey_px=float(ey),
               dist_px=float(np.hypot(p[0] - x0, p[1] - y0)), nbr_dx_px=float(f["nbr_dx"]), nbr_dy_px=float(f["nbr_dy"]),
               dist_to_nbr_px=float(np.hypot(p[0] - xn, p[1] - yn)),
               nsig_from_target=float(np.sqrt(np.array([p[0] - x0, p[1] - y0]) @ np.linalg.inv(covpix) @ np.array([p[0] - x0, p[1] - y0]))),
               nsig_from_nbr=float(np.sqrt(np.array([p[0] - xn, p[1] - yn]) @ np.linalg.inv(covpix) @ np.array([p[0] - xn, p[1] - yn]))),
               dip_flux_e_s=float(p[2]), dip_ppm_of_target=float(1e6 * p[2] / Ftot),
               dra_arcsec=float(off[0]), ddec_arcsec=float(off[1]), cov_sky_arcsec2=covsky.tolist(),
               two_source_target_e_s=float(co2[0]), two_source_nbr_e_s=float(co2[1]), two_source_target_err=float(np.std(two[:, 0])),
               two_source_nbr_err=float(np.std(two[:, 1])), two_source_null_bias_nbr=float(np.mean(two[:, 1])),
               target_flux_e_s=float(Ftot), nbr_sky_offset_arcsec=[float((sky[2, 0] - sky[1, 0]) * cosd * 3600), float((sky[2, 1] - sky[1, 1]) * 3600)])
    return out, dimg, dsig, (x0, y0, xn, yn)


if __name__ == "__main__":
    res = []
    fig, axs = plt.subplots(2, 7, figsize=(17, 5.2))
    for j, (epn, sec) in enumerate(sorted(OCC.items())):
        out, dimg, dsig, pos = run(sec, epn)
        res.append(out)
        print(f"S{sec} (n={epn}): dip centroid offset from target ({out['dx_px']:+.2f} +- {out['ex_px']:.2f}, {out['dy_px']:+.2f} +- {out['ey_px']:.2f}) px"
              f" = {out['nsig_from_target']:.1f} sigma from the target, {out['nsig_from_nbr']:.1f} sigma from the neighbour; dip {out['dip_ppm_of_target']:.0f} ppm of the target flux;"
              f" two-source: target {out['two_source_target_e_s']:.2f} +- {out['two_source_target_err']:.2f}, neighbour {out['two_source_nbr_e_s']:+.2f} +- {out['two_source_nbr_err']:.2f} e/s  ({out['n_null']} null maps)", flush=True)
        x0, y0, xn, yn = pos
        for k, (img, ttl) in enumerate(((dimg, f"S{sec} dip map (e/s)"), (dimg / dsig, "S/N"))):
            ax = axs[k, j]
            im = ax.imshow(img, origin="lower", cmap="viridis"); ax.plot(x0, y0, "r+", ms=10); ax.plot(xn, yn, "wx", ms=8)
            ax.plot(x0 + out["dx_px"], y0 + out["dy_px"], "o", mfc="none", mec="orange")
            ax.set_xlim(x0 - 4.5, x0 + 4.5); ax.set_ylim(y0 - 4.5, y0 + 4.5); ax.set_title(ttl, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "diag", "diffimage_occultations.png"), dpi=80)
    # combination over the six main epochs in sky coordinates (inverse-covariance weighted)
    main = [r for r in res if r["sector"] != 87]
    Wsum = np.zeros((2, 2)); v = np.zeros(2)
    for r in main:
        ic = np.linalg.inv(np.array(r["cov_sky_arcsec2"]))
        Wsum += ic; v += ic @ np.array([r["dra_arcsec"], r["ddec_arcsec"]])
    C = np.linalg.inv(Wsum); mean = C @ v
    nb = np.mean([r["nbr_sky_offset_arcsec"] for r in main], axis=0)
    chi_t = float(mean @ Wsum @ mean); chi_n = float((mean - nb) @ Wsum @ (mean - nb))
    tt = np.array([r["two_source_target_e_s"] for r in main]); te = np.array([r["two_source_target_err"] for r in main])
    nn = np.array([r["two_source_nbr_e_s"] for r in main]); ne = np.array([r["two_source_nbr_err"] for r in main])
    ft = np.array([r["target_flux_e_s"] for r in main])
    # fractions of the target flux
    wt = 1 / (te / ft) ** 2; wn = 1 / (ne / ft) ** 2
    comb = dict(n_epochs=len(main), mean_offset_arcsec=[float(mean[0]), float(mean[1])], err_arcsec=[float(np.sqrt(C[0, 0])), float(np.sqrt(C[1, 1]))],
                dist_arcsec=float(np.hypot(*mean)), nsig_from_target=float(np.sqrt(chi_t)), nsig_from_neighbour=float(np.sqrt(chi_n)),
                neighbour_offset_arcsec=[float(nb[0]), float(nb[1])],
                two_source_target_ppm=float(1e6 * np.sum(wt * tt / ft) / np.sum(wt)), two_source_target_ppm_err=float(1e6 / np.sqrt(np.sum(wt))),
                two_source_nbr_ppm_of_target=float(1e6 * np.sum(wn * nn / ft) / np.sum(wn)), two_source_nbr_ppm_err=float(1e6 / np.sqrt(np.sum(wn))))
    print(f"\ncombined (6 epochs): dip centroid offset from the target = ({mean[0]:+.2f} +- {np.sqrt(C[0,0]):.2f}, {mean[1]:+.2f} +- {np.sqrt(C[1,1]):.2f}) arcsec (RA, Dec)"
          f" -> {np.sqrt(chi_t):.1f} sigma from the target, {np.sqrt(chi_n):.1f} sigma from the neighbour at ({nb[0]:+.1f}, {nb[1]:+.1f}) arcsec")
    print(f"two-source fit: dip on the target {comb['two_source_target_ppm']:.0f} +- {comb['two_source_target_ppm_err']:.0f} ppm of the target flux; "
          f"on the neighbour {comb['two_source_nbr_ppm_of_target']:+.0f} +- {comb['two_source_nbr_ppm_err']:.0f} ppm of the target flux")
    json.dump(dict(per_epoch=res, combined=comb), open(os.path.join(HERE, "diffimage.json"), "w"), indent=1)

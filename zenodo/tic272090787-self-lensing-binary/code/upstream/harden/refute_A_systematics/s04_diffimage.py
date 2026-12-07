"""Test 3: per-pixel pulse-amplitude ("difference") image per epoch, centroid with uncertainty, comparison with the
target and every Gaia DR3 source within 80 arcsec (and a bit beyond). Also a PRF-weighted amplitude that is immune to
a spatially smooth background residual (constant + plane fitted simultaneously)."""
import os, json
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf
from astropy.wcs import WCS
from astropy.table import Table
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

PH = os.path.join(HERE, "phot")
WIN, ORDER = 1.0, 2
HB = 3            # half-size of the fitting box (7x7)
gaia = Table.read(os.path.join(HERE, "gaia_neighbours_240as.csv"))


def tmag(g, bp, rp):
    br = bp - rp
    if np.ma.is_masked(br) or not np.isfinite(br):
        return g - 0.430
    return g - 0.00522555 * br ** 3 + 0.0891337 * br ** 2 - 0.633923 * br + 0.0324473


def pixfit_maps(t, cube, t0, texp, good, one_sided=False):
    """Per-pixel linear fit: poly + A*template. Returns A map, sigma map, direct (baseline at t0) map."""
    m = good & (np.abs(t - t0) < WIN)
    tt = t[m] - t0
    tm = template(t[m], t0, texp_d=texp)
    order = 1 if one_sided else ORDER
    X = np.vstack([tt ** k for k in range(order + 1)] + [tm]).T
    Y = cube[m].reshape(m.sum(), -1)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ coef
    s2 = (res ** 2).sum(axis=0) / (len(tt) - X.shape[1])
    cov = np.linalg.inv(X.T @ X)
    sh = cube.shape[1:]
    return coef[order + 1].reshape(sh), np.sqrt(s2 * cov[order + 1, order + 1]).reshape(sh), coef[0].reshape(sh), int((tm > 0.5).sum())


def gauss_pix(xc, yc, sx, sy, yy, xx):
    """pixel-integrated separable Gaussian (unit total flux)"""
    gx = 0.5 * (erf((xx + 0.5 - xc) / (np.sqrt(2) * sx)) - erf((xx - 0.5 - xc) / (np.sqrt(2) * sx)))
    gy = 0.5 * (erf((yy + 0.5 - yc) / (np.sqrt(2) * sy)) - erf((yy - 0.5 - yc) / (np.sqrt(2) * sy)))
    return gx * gy


def fit_direct(img, yy, xx, x0, y0, nbr_off=None):
    """fit target (+ fixed-offset neighbour) Gaussian + plane to the direct image. returns pars"""
    def model(p):
        mod = p[0] * gauss_pix(p[1], p[2], p[3], p[4], yy, xx) + p[5] + p[6] * (xx - x0) + p[7] * (yy - y0)
        if nbr_off is not None:
            mod = mod + p[8] * gauss_pix(p[1] + nbr_off[0], p[2] + nbr_off[1], p[3], p[4], yy, xx)
        return mod
    p0 = [img.sum(), x0, y0, 0.8, 0.8, 0, 0, 0] + ([0.05 * img.sum()] if nbr_off is not None else [])
    r = least_squares(lambda p: (model(p) - img).ravel(), p0)
    return r.x, model(r.x)


def fit_diff(dimg, dsig, yy, xx, x0, y0, sx, sy):
    """free-position single source + constant on the difference image; returns (x, y, flux, const), cov"""
    def resid(p):
        return ((p[2] * gauss_pix(p[0], p[1], sx, sy, yy, xx) + p[3] - dimg) / dsig).ravel()
    best = None
    for dx0 in (0, -1, 1):
        for dy0 in (0, -1, 1):
            r = least_squares(resid, [x0 + dx0, y0 + dy0, max(dimg.sum(), 1.0), 0.0])
            if best is None or r.cost < best.cost:
                best = r
    J = best.jac
    cov = np.linalg.inv(J.T @ J)
    chi2 = 2 * best.cost
    return best.x, cov, chi2


def main():
    rows = []
    nbr_rows = []
    figs = []
    keys = sorted(PULSE_SECTORS.items())
    fig, axes = plt.subplots(len(keys), 4, figsize=(15, 3.6 * len(keys)))
    k = 0
    for n, sec in keys:
        fn = os.path.join(PH, f"phot_s{sec:04d}.fits")
        if not os.path.exists(fn):
            continue
        z = load_arrays(fn)
        meta = json.loads(str(z["meta"]))
        t, q, Fs = z["t"], z["q"], z["Fs"].astype(float)
        good = q == 0
        t0 = tpred(n)
        texp = meta["cad_d"]
        tm_all = template(t[good], t0, texp_d=texp)
        tt = t[good] - t0
        one_sided = ((tt > TC_H / 48) & (tt < WIN)).sum() < 4 or ((tt < -TC_H / 48) & (tt > -WIN)).sum() < 4
        if (tm_all > 0.5).sum() < 3:
            print(f"n={n} S{sec}: fewer than 3 in-pulse cadences, skipped")
            continue
        A, sA, direct, nin = pixfit_maps(t, Fs, t0, texp, good, one_sided)
        iy, ix = meta["iy"], meta["ix"]
        ny, nx = A.shape
        sl = (slice(iy - HB, iy + HB + 1), slice(ix - HB, ix + HB + 1))
        yy, xx = np.mgrid[0:ny, 0:nx]
        w = WCS(load_cutout(sec)["hdr2"])
        # Gaia positions on the pixel grid (WCS), relative to target
        pix = w.all_world2pix(np.c_[np.array(gaia["ra"]), np.array(gaia["dec"])], 0)
        xt_w, yt_w = pix[0]
        doff = pix - pix[0]                  # pixel offsets of every Gaia source from the target
        # main neighbour (G=13.65 at 26.7")
        jn = int(np.where(gaia["source_id"] == 5213080743809660672)[0][0])
        p, mod = fit_direct(direct[sl], yy[sl], xx[sl], float(ix), float(iy), nbr_off=doff[jn])
        Ft, xc, yc, sx, sy = p[0], p[1], p[2], abs(p[3]), abs(p[4])
        # flux-weighted centroids in 5x5
        s5 = (slice(iy - 2, iy + 3), slice(ix - 2, ix + 3))
        cdx = (direct[s5] * xx[s5]).sum() / direct[s5].sum(); cdy = (direct[s5] * yy[s5]).sum() / direct[s5].sum()
        # difference centroid by PSF fit
        pd, cov, chi2 = fit_diff(A[sl], sA[sl], yy[sl], xx[sl], xc, yc, sx, sy)
        dx, dy = pd[0] - xc, pd[1] - yc
        ex, ey = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
        ndof = A[sl].size - 4
        scale = np.sqrt(max(chi2 / ndof, 1.0))
        ex *= scale; ey *= scale
        # Monte-Carlo check of the centroid error
        rng = np.random.default_rng(100 + n)
        mc = []
        base = pd[2] * gauss_pix(pd[0], pd[1], sx, sy, yy[sl], xx[sl]) + pd[3]
        for _ in range(60):
            sim = base + rng.normal(0, 1, base.shape) * sA[sl] * scale
            ps, _, _ = fit_diff(sim, sA[sl], yy[sl], xx[sl], xc, yc, sx, sy)
            mc.append(ps[:2])
        mc = np.array(mc)
        ex_mc, ey_mc = mc[:, 0].std(), mc[:, 1].std()
        ex, ey = max(ex, ex_mc), max(ey, ey_mc)
        # sky offsets: local Jacobian (arcsec per pixel)
        r0 = w.all_pix2world([[xt_w, yt_w], [xt_w + 1, yt_w], [xt_w, yt_w + 1]], 0)
        cosd = np.cos(np.deg2rad(DEC))
        Jm = np.array([[(r0[1, 0] - r0[0, 0]) * cosd, (r0[2, 0] - r0[0, 0]) * cosd],
                       [(r0[1, 1] - r0[0, 1]), (r0[2, 1] - r0[0, 1])]]) * 3600.0     # [E,N] = J @ [dx,dy]
        dE, dN = Jm @ np.array([dx, dy])
        covpix = np.diag([ex ** 2, ey ** 2])
        covsky = Jm @ covpix @ Jm.T
        # linear two-source decomposition: target + neighbour (fixed positions) + constant + plane, weighted
        gt = gauss_pix(xc, yc, sx, sy, yy[sl], xx[sl]).ravel()
        gn = gauss_pix(xc + doff[jn, 0], yc + doff[jn, 1], sx, sy, yy[sl], xx[sl]).ravel()
        Xl = np.vstack([gt, gn, np.ones(gt.size), (xx[sl] - ix).ravel(), (yy[sl] - iy).ravel()]).T
        wts = 1.0 / sA[sl].ravel()
        cl, *_ = np.linalg.lstsq(Xl * wts[:, None], A[sl].ravel() * wts, rcond=None)
        covl = np.linalg.inv((Xl * wts[:, None]).T @ (Xl * wts[:, None]))
        rl = (A[sl].ravel() - Xl @ cl) * wts
        scl = np.sqrt(max((rl ** 2).sum() / (gt.size - 5), 1.0))
        el = np.sqrt(np.diag(covl)) * scl
        # PRF-weighted amplitude of the target alone (target + const + plane)
        Xp = Xl[:, [0, 2, 3, 4]]
        cp, *_ = np.linalg.lstsq(Xp * wts[:, None], A[sl].ravel() * wts, rcond=None)
        covp = np.linalg.inv((Xp * wts[:, None]).T @ (Xp * wts[:, None]))
        rp = (A[sl].ravel() - Xp @ cp) * wts
        scp = np.sqrt(max((rp ** 2).sum() / (gt.size - 4), 1.0))
        ep = np.sqrt(np.diag(covp)) * scp
        # hypothesis test: all signal on neighbour (neighbour + const + plane) vs target
        Xn = Xl[:, [1, 2, 3, 4]]
        cn, *_ = np.linalg.lstsq(Xn * wts[:, None], A[sl].ravel() * wts, rcond=None)
        chi_t = (rp ** 2).sum(); chi_n = (((A[sl].ravel() - Xn @ cn) * wts) ** 2).sum()
        row = dict(n=n, sector=sec, cam=meta["camera"], ccd=meta["ccd"], nin=nin, one_sided=bool(one_sided),
                   x_direct=xc, y_direct=yc, sx=sx, sy=sy, Ft=Ft, Fn_direct=float(p[8]), wcs_minus_fit=[float(xt_w - xc), float(yt_w - yc)],
                   dx=float(dx), dy=float(dy), ex=float(ex), ey=float(ey), ex_mc=float(ex_mc), ey_mc=float(ey_mc),
                   dE=float(dE), dN=float(dN), covsky=covsky.tolist(), chi2red_diff=float(chi2 / ndof),
                   dF_psf=float(pd[2]), const_free=float(pd[3]),
                   two_dFt=float(cl[0]), two_edFt=float(el[0]), two_dFn=float(cl[1]), two_edFn=float(el[1]),
                   two_const=float(cl[2]), two_econst=float(el[2]),
                   prf_dF=float(cp[0]), prf_edF=float(ep[0]), prf_ppm=float(1e6 * cp[0] / Ft), prf_eppm=float(1e6 * ep[0] / Ft),
                   prf_const=float(cp[1]), prf_econst=float(ep[1]),
                   chi2_target=float(chi_t), chi2_neighbour=float(chi_n), nbr_dx=float(doff[jn, 0]), nbr_dy=float(doff[jn, 1]),
                   fw_dx=float((A[s5] * xx[s5]).sum() / A[s5].sum() - cdx), fw_dy=float((A[s5] * yy[s5]).sum() / A[s5].sum() - cdy),
                   peak_snr_pix=float((A[sl] / sA[sl]).max()))
        rows.append(row)
        # plots
        ax = axes[k]; k += 1
        ext = [ix - HB - 0.5, ix + HB + 0.5, iy - HB - 0.5, iy + HB + 0.5]
        im = ax[0].imshow(direct[sl], origin="lower", extent=ext, cmap="gray_r", norm=matplotlib.colors.LogNorm(vmin=max(direct[sl].max() / 300, 1), vmax=direct[sl].max()))
        ax[0].set_title(f"n={n} S{sec} direct (log)")
        v = np.abs(A[sl]).max()
        ax[1].imshow(A[sl], origin="lower", extent=ext, cmap="RdBu_r", vmin=-v, vmax=v); ax[1].set_title("pulse amplitude per pixel (e-/s)")
        ax[2].imshow(A[sl] / sA[sl], origin="lower", extent=ext, cmap="RdBu_r", vmin=-6, vmax=6); ax[2].set_title("S/N per pixel")
        ax[3].imshow((A[sl] - (Xp @ cp).reshape(A[sl].shape)) / sA[sl], origin="lower", extent=ext, cmap="RdBu_r", vmin=-6, vmax=6)
        ax[3].set_title("residual S/N after target-PRF model")
        for a in ax[:3]:
            a.plot(xc, yc, "g+", ms=12, mew=1.5)
            a.plot(pd[0], pd[1], "kx", ms=9, mew=1.5)
            sel = np.array(gaia["sep_arcsec"]) < 85
            for j in np.where(sel)[0][1:]:
                a.plot(xc + doff[j, 0], yc + doff[j, 1], "o", mfc="none", mec="m", ms=4 + max(0, 18 - float(gaia["phot_g_mean_mag"][j])) * 2, mew=0.8)
            a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3])
        # neighbours table for this epoch
        for j in range(len(gaia)):
            if gaia["sep_arcsec"][j] > 85 or j == 0:
                continue
            v2 = np.array([dx - doff[j, 0], dy - doff[j, 1]])
            d2 = v2 @ np.linalg.inv(covpix) @ v2
            nbr_rows.append(dict(n=n, sector=sec, source_id=int(gaia["source_id"][j]), sep=float(gaia["sep_arcsec"][j]),
                                 G=float(gaia["phot_g_mean_mag"][j]), dpix=[float(doff[j, 0]), float(doff[j, 1])], nsig=float(np.sqrt(d2))))
    for a in axes[k:].ravel():
        a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig3_difference_images.png"), dpi=80); plt.close(fig)

    print("TEST 3: difference-image centroid (PSF fit, 7x7 box). Offsets = difference centroid minus target direct centroid")
    print(" n  sec nin  dx[pix]        dy[pix]        dE[\"]   dN[\"]   |d|/sig  nbr(G13.65) offset[pix]  dist to nbr [sig]  chi2(target) chi2(nbr)  dF_t(2src)   dF_n(2src)  pk S/N")
    for r in rows:
        v = np.array([r["dx"], r["dy"]]); cv = np.diag([r["ex"] ** 2, r["ey"] ** 2])
        ns = np.sqrt(v @ np.linalg.inv(cv) @ v)
        v2 = v - np.array([r["nbr_dx"], r["nbr_dy"]])
        nn = np.sqrt(v2 @ np.linalg.inv(cv) @ v2)
        r["nsig_target"] = float(ns); r["nsig_nbr"] = float(nn)
        print(f"{r['n']:2d} {r['sector']:4d} {r['nin']:3d}  {r['dx']:+.3f}±{r['ex']:.3f}  {r['dy']:+.3f}±{r['ey']:.3f}  {r['dE']:+6.1f}  {r['dN']:+6.1f}   {ns:4.1f}    "
              f"({r['nbr_dx']:+.2f},{r['nbr_dy']:+.2f})          {nn:5.1f}        {r['chi2_target']:7.1f}   {r['chi2_neighbour']:7.1f}   "
              f"{r['two_dFt']:6.1f}±{r['two_edFt']:.1f}  {r['two_dFn']:+6.1f}±{r['two_edFn']:.1f}  {r['peak_snr_pix']:.1f}"
              + ("  [one-sided]" if r["one_sided"] else ""))
    # combined sky offset (inverse-covariance weighted)
    for label, sel in [("all epochs", lambda r: True), ("excluding S27 (background event) and one-sided", lambda r: r["sector"] != 27 and not r["one_sided"])]:
        W = np.zeros((2, 2)); b = np.zeros(2)
        vs = []
        for r in rows:
            if not sel(r):
                continue
            ci = np.linalg.inv(np.array(r["covsky"]))
            W += ci; b += ci @ np.array([r["dE"], r["dN"]]); vs.append([r["dE"], r["dN"]])
        cov = np.linalg.inv(W); mean = cov @ b
        vs = np.array(vs)
        chi2 = sum((np.array([r["dE"], r["dN"]]) - mean) @ np.linalg.inv(np.array(r["covsky"])) @ (np.array([r["dE"], r["dN"]]) - mean) for r in rows if sel(r))
        emp = vs.std(axis=0, ddof=1) / np.sqrt(len(vs))
        print(f"\n  combined offset ({label}, N={len(vs)}): dE={mean[0]:+.2f}±{np.sqrt(cov[0,0]):.2f}\"  dN={mean[1]:+.2f}±{np.sqrt(cov[1,1]):.2f}\"  "
              f"chi2={chi2:.1f}/{2*len(vs)-2}; unweighted mean dE={vs[:,0].mean():+.2f}±{emp[0]:.2f}\" dN={vs[:,1].mean():+.2f}±{emp[1]:.2f}\" (empirical scatter)")
        infl = max(1.0, np.sqrt(chi2 / (2 * len(vs) - 2)))
        covi = cov * infl ** 2
        print(f"    error inflation applied for neighbour test: x{infl:.2f}; |offset| = {np.hypot(*mean):.2f}\" ; 3-sigma radius ~ {3*np.sqrt(np.trace(covi)/2):.2f}\"")
        cosd = np.cos(np.deg2rad(DEC))
        out = []
        for j in range(1, len(gaia)):
            if gaia["sep_arcsec"][j] > 85:
                continue
            oE = (gaia["ra"][j] - gaia["ra"][0]) * cosd * 3600; oN = (gaia["dec"][j] - gaia["dec"][0]) * 3600
            v = mean - np.array([oE, oN])
            ns = np.sqrt(v @ np.linalg.inv(covi) @ v)
            T = tmag(gaia["phot_g_mean_mag"][j], gaia["phot_bp_mean_mag"][j], gaia["phot_rp_mean_mag"][j])
            T0m = tmag(gaia["phot_g_mean_mag"][0], gaia["phot_bp_mean_mag"][0], gaia["phot_rp_mean_mag"][0])
            need = 1084e-6 * 10 ** (0.4 * (T - T0m))
            out.append(dict(source_id=int(gaia["source_id"][j]), sep=float(gaia["sep_arcsec"][j]), G=float(gaia["phot_g_mean_mag"][j]), T=float(T),
                            oE=float(oE), oN=float(oN), nsig=float(ns), required_brightening=float(need)))
        if label == "all epochs":
            json.dump(out, open(os.path.join(HERE, "test3_neighbours_combined.json"), "w"), indent=1)
        print("    Gaia sources within 85\": sep, G, T, exclusion significance (sigma), fractional brightening needed to mimic 1084 ppm")
        for o in out:
            print(f"      {o['source_id']}  sep={o['sep']:5.1f}\"  G={o['G']:.2f} T~{o['T']:.2f}  excluded at {o['nsig']:6.1f} sigma   needs x{1+o['required_brightening']:.3f} ({100*o['required_brightening']:.1f}%)")
    # PRF-weighted amplitude (immune to smooth background residual)
    a = np.array([r["prf_ppm"] for r in rows]); e = np.array([r["prf_eppm"] for r in rows])
    wm = np.sum(a / e ** 2) / np.sum(1 / e ** 2); we = 1 / np.sqrt(np.sum(1 / e ** 2)); chi2 = np.sum(((a - wm) / e) ** 2)
    print("\n  PRF-weighted pulse amplitude per epoch (target PRF + const + plane fitted to the amplitude map):")
    for r in rows:
        print(f"    n={r['n']:2d} S{r['sector']}: {r['prf_ppm']:6.0f} ± {r['prf_eppm']:4.0f} ppm   (S/N {r['prf_ppm']/r['prf_eppm']:.1f}); smooth residual background amplitude {r['prf_const']:+.3f} ± {r['prf_econst']:.3f} e-/s/pix; "
              f"neighbour share dF_n/dF_t = {r['two_dFn']/r['two_dFt']:+.2f} ± {r['two_edFn']/abs(r['two_dFt']):.2f}")
    print(f"    weighted mean {wm:.0f} ± {we:.0f} ppm, chi2 = {chi2:.1f}/{len(a)-1}")
    json.dump(rows, open(os.path.join(HERE, "test3_diffimage.json"), "w"), indent=1)
    json.dump(nbr_rows, open(os.path.join(HERE, "test3_neighbours_per_epoch.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

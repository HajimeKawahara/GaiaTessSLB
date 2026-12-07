"""Activity diagnostics: Ca II H & K core emission (orders 5 and 6, native pixels, rest frame, co-added over the three
epochs) and the H-alpha core, compared with the PHOENIX photospheric model at the fitted parameters and with the Kurucz solar
atlas degraded to the FEROS profile.  Output: data/activity.json, plots/activity.png.     Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from astropy.table import Table
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import templates as T, specfit as SF, lsf, wavecal
raw = json.load(open(HERE + "/data/params_fit_raw.json")); PST = raw["star_joint"]; PSU = raw["sun_joint"]
rv = json.load(open(HERE + "/data/rv_final.json")); R0 = rv["nominal"]
VAPP = [R0["rv3_topo"] + R0["d1"]["wmean"], R0["rv3_topo"] + R0["d2"]["wmean"], R0["rv3_topo"]]
sa = np.loadtxt(HERE + "/cache/solar/solarfluxintwl.asc", skiprows=14); sw = sa[:, 0]*10.0; sf = sa[:, 1]
out = {}
# ---------------- Ca II H & K
GR = np.arange(3895.0, 4012.0, 0.05); K0, H0 = 3933.663, 3968.469
def bin_spec(w, f, s, grid=GR):
    idx = np.round((w - grid[0])/(grid[1] - grid[0])).astype(int); ok = (idx >= 0) & (idx < len(grid)) & np.isfinite(s) & (s > 0) & np.isfinite(f)
    wsum = np.bincount(idx[ok], weights=1/s[ok]**2, minlength=len(grid)); fsum = np.bincount(idx[ok], weights=f[ok]/s[ok]**2, minlength=len(grid))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wsum > 0, fsum/wsum, np.nan), np.where(wsum > 0, 1/np.sqrt(wsum), np.nan)
per = []; allw, allf, alls = [], [], []
for i in range(3):
    ww, ff, ss = [], [], []
    ref = None
    for o in (6, 5):
        w, f, s = wavecal.order(i + 1, o); raw_counts = None
        ok = (np.arange(4096) > 60) & (np.arange(4096) < 4036)          # keep non-positive pixels: dropping them would bias the faint line cores high
        wr = w/(1 + VAPP[i]/C_KMS)
        # noise floor: at these count levels the read-noise term matters; sigma from wavecal already includes it
        m = ok & (wr > 3895) & (wr < 4012)
        from scipy.ndimage import median_filter
        # weights must not follow the pixel noise (inverse-variance weights from the noisy counts bias a low-count mean low):
        # use a running median of the per-pixel sigma (61 px), and clip only strong positive spikes (lamp cross-talk, cosmics)
        s_sm = median_filter(np.where(np.isfinite(s), s, np.nanmedian(s[np.isfinite(s)])), 61)
        f_med = median_filter(f, 31)
        spike = (f - f_med) > 5*s_sm
        from scipy.ndimage import binary_dilation
        s_use = np.where(binary_dilation(spike, iterations=1), np.inf, s_sm)
        w_, f_, s_ = wr[m], f[m], s_use[m]
        c = np.nanmedian(f_[(w_ > 3945) & (w_ < 3960) & np.isfinite(s_)]); f_, s_ = f_/c, s_/c
        ww.append(w_); ff.append(f_); ss.append(s_)
    w_, f_, s_ = np.concatenate(ww), np.concatenate(ff), np.concatenate(ss)
    o_ = np.argsort(w_); w_, f_, s_ = w_[o_], f_[o_], s_[o_]
    b, e = bin_spec(w_, f_, s_); per.append((b, e)); allw.append(w_); allf.append(f_); alls.append(s_)
bc, ec = bin_spec(np.concatenate(allw), np.concatenate(allf), np.concatenate(alls))
# photospheric model and degraded Sun on the same grid, same normalisation
def model_phx(p, fwhm, vmac):
    lg = np.arange(np.log(3890.0), np.log(4016.0), 0.4/C_KMS); wa = np.log(T.wave_air())
    wt = SF._WT(p["teff"]); wg = SF._WG(p["logg"]); wz = SF._WZ(p["mh"]); i0, i1 = np.searchsorted(wa, [lg[0], lg[-1]]); y = np.zeros(i1 - i0 + 4)
    for a, t in enumerate(SF.TEFF):
        for b_, g in enumerate(SF.LOGG):
            for c_, z in enumerate(SF.MH):
                wgt = wt[a]*wg[b_]*wz[c_]
                if abs(wgt) > 1e-6: y += wgt*SF.native(t, g, z)[i0 - 2:i1 + 2]
    y = np.interp(lg, wa[i0 - 2:i1 + 2], y); y = T.conv(y, np.convolve(gauss_kernel_kms(fwhm/2.3548, 0.4), macro_kernel_kms(vmac, 0.4)))
    return np.interp(np.log(GR), lg, y)
fw = float(lsf.fwhm_coadd(3950.0))
mst = model_phx(PST, fw, raw["vmac_star"]); mst_abs_cont = np.nanmedian(mst[(GR > 3945) & (GR < 3960)]); mst = mst/mst_abs_cont
lgs = np.arange(np.log(3890.0), np.log(4016.0), 0.4/C_KMS); ys = T.conv(np.interp(lgs, np.log(sw), sf), gauss_kernel_kms(fw/2.3548, 0.4)); sun = np.interp(np.log(GR), lgs, ys); sun = sun/np.nanmedian(sun[(GR > 3945) & (GR < 3960)])
def band(lam0, half, y, e=None, tri=False):
    m = np.abs(GR - lam0) <= half; wgt = (1 - np.abs(GR[m] - lam0)/half) if tri else np.ones(m.sum())
    v = np.nansum(y[m]*wgt)/np.nansum(wgt*np.isfinite(y[m]))
    if e is None: return float(v)
    return float(v), float(np.sqrt(np.nansum((e[m]*wgt)**2))/np.nansum(wgt*np.isfinite(y[m])))
res = {}
for nm, lam0 in (("K", K0), ("H", H0)):
    o, eo = band(lam0, 0.5, bc, ec); mo = band(lam0, 0.5, mst); so = band(lam0, 0.5, sun)
    # empirical error: scatter of the same statistic between the three epochs
    pe = [band(lam0, 0.5, p[0], p[1])[0] for p in per]
    res[nm] = dict(core_mean_1A=o, err_formal=eo, per_epoch=pe, err_epoch_scatter=float(np.std(pe, ddof=1)/np.sqrt(3)), model_photosphere=mo, sun_degraded=so,
                   excess_over_model=o - mo, excess_over_sun=o - so)
    print(f"Ca II {nm}: mean flux in 1.0 A core / F(3945-3960) = {o:.3f} +- {eo:.3f} (formal), epochs {np.round(pe, 3)} -> sem {res[nm]['err_epoch_scatter']:.3f}; PHOENIX photosphere {mo:.3f}; degraded Sun {so:.3f}")
# The zero level of these blue orders is not reliable (negative mean core fluxes in individual epochs: over-subtracted
# background / contamination by the simultaneous ThAr+Ne lamp), so the epoch-to-epoch scatter is the honest error.
F_cont = mst_abs_cont*1e-8        # erg/s/cm^2/A  (PHOENIX flux is per cm) at the 3945-3960 A pseudo-continuum
sigT4 = 5.670374e-5*PST["teff"]**4
mk = float(np.mean(res["K"]["per_epoch"])); mh = float(np.mean(res["H"]["per_epoch"])); ek = res["K"]["err_epoch_scatter"]; eh = res["H"]["err_epoch_scatter"]
ex = (mk - res["K"]["model_photosphere"]) + (mh - res["H"]["model_photosphere"]); e_ex = float(np.hypot(ek, eh))
ul = ex + 2*e_ex
out["CaHK"] = dict(bands=res, core_flux_K_epoch_mean=mk, core_flux_K_sem=ek, core_flux_H_epoch_mean=mh, core_flux_H_sem=eh,
                   excess_HK_EW_A_rel_3950=float(ex), e_excess=e_ex, excess_upper_limit_2sigma_A=float(ul),
                   F_pseudocont_3950_erg_cm2_s_A=float(F_cont), logR_excess_upper_limit_2sigma=float(np.log10(max(ul, 1e-6)*F_cont/sigT4)),
                   snr_per_0p05A_core=float(np.nanmedian(np.abs(bc/ec)[np.abs(GR - K0) < 0.5])), snr_per_0p05A_cont=float(np.nanmedian((bc/ec)[(GR > 3945) & (GR < 3960)])),
                   usable=False, verdict="zero level uncertain by ~0.2-0.3 of the 3950 A pseudo-continuum; no usable H&K emission measurement")
print(f"Ca II core fluxes (epoch means): K {mk:.2f} +- {ek:.2f}, H {mh:.2f} +- {eh:.2f} (photosphere {res['K']['model_photosphere']:.2f}, {res['H']['model_photosphere']:.2f}); H+K excess {ex:+.2f} +- {e_ex:.2f} A; 2-sigma upper limit {ul:.2f} A -> log R_excess < {out['CaHK']['logR_excess_upper_limit_2sigma']:.2f}")
# ---------------- H-alpha
tab = Table.read(HERE + "/data/coadd_rest.fits"); wl = np.array(tab["wave_air"], float); HA = 6562.808
def ha_index(w, f):
    core = np.nanmean(f[np.abs(w - HA) <= 0.8]); core06 = np.nanmean(f[np.abs(w - HA) <= 0.3])
    r1 = np.nanmean(f[np.abs(w - 6550.87) <= 5.375]); r2 = np.nanmean(f[np.abs(w - 6580.31) <= 4.375])
    return float(core/(0.5*(r1 + r2))), float(core06/(0.5*(r1 + r2))), float(np.nanmin(f[np.abs(w - HA) <= 0.3])/(0.5*(r1 + r2)))
m = (wl > 6540) & (wl < 6590); w_ = wl[m]
fwh = float(lsf.fwhm_coadd(HA)); lg2 = np.arange(np.log(6535.0), np.log(6595.0), 0.4/C_KMS)
sunh = np.interp(np.log(w_), lg2, T.conv(np.interp(lg2, np.log(sw), sf), gauss_kernel_kms(fwh/2.3548, 0.4)))
def phx_ha(p, vm):
    wa = np.log(T.wave_air()); wt = SF._WT(p["teff"]); wg = SF._WG(p["logg"]); wz = SF._WZ(p["mh"]); i0, i1 = np.searchsorted(wa, [lg2[0], lg2[-1]]); y = np.zeros(i1 - i0 + 4)
    for a, t in enumerate(SF.TEFF):
        for b_, g in enumerate(SF.LOGG):
            for c_, z in enumerate(SF.MH):
                wgt = wt[a]*wg[b_]*wz[c_]
                if abs(wgt) > 1e-6: y += wgt*SF.native(t, g, z)[i0 - 2:i1 + 2]
    y = np.interp(lg2, wa[i0 - 2:i1 + 2], y); y = T.conv(y, np.convolve(gauss_kernel_kms(fwh/2.3548, 0.4), macro_kernel_kms(vm, 0.4)))
    y = np.interp(np.log(w_), lg2, y); return y/np.percentile(y, 99)
mha = phx_ha(PST, raw["vmac_star"]); mha_sun = phx_ha(PSU, raw["vmac_sun"])
hres = dict(star_coadd=ha_index(w_, np.array(tab["flux"], float)[m]), sun_degraded=ha_index(w_, sunh), phoenix_star=ha_index(w_, mha), phoenix_sun=ha_index(w_, mha_sun),
            per_epoch=[ha_index(w_, np.array(tab[f"flux_ep{k}"], float)[m]) for k in (1, 2, 3)], telluric_depth_max_core=float(np.max(np.array(tab["telluric_depth"])[m][np.abs(w_ - HA) <= 0.8])),
            definition="index = mean flux in 6562.808 +- 0.8 A (and +- 0.3 A; and minimum) / mean of 6550.87 +- 5.375 and 6580.31 +- 4.375 A")
out["Halpha"] = hres
print("H-alpha index (1.6 A, 0.6 A, core minimum): star", np.round(hres["star_coadd"], 3), " degraded Sun", np.round(hres["sun_degraded"], 3), " PHOENIX star", np.round(hres["phoenix_star"], 3), " PHOENIX Sun", np.round(hres["phoenix_sun"], 3))
print("   per epoch:", [list(np.round(x, 3)) for x in hres["per_epoch"]], " max telluric depth in the core band (model, wet nights):", round(hres["telluric_depth_max_core"], 3))
json.dump(out, open(HERE + "/data/activity.json", "w"), indent=1)
fig, ax = plt.subplots(3, 1, figsize=(13, 11))
for a, lam0, nm in ((ax[0], K0, "Ca II K"), (ax[1], H0, "Ca II H")):
    mm = np.abs(GR - lam0) < 4
    for k, col in enumerate(("C0", "C1", "C2")): a.plot(GR[mm], per[k][0][mm], color=col, lw=0.5, alpha=0.6, label=f"epoch {k+1}")
    a.plot(GR[mm], bc[mm], "k", lw=1.2, label="co-add"); a.plot(GR[mm], mst[mm], "r", lw=1, label="PHOENIX photosphere"); a.plot(GR[mm], sun[mm], color="0.5", lw=1, label="Sun (degraded)")
    a.axvline(lam0, color="0.6", ls=":"); a.set_ylim(-0.1, 0.9); a.set_title(nm + " (flux / F(3945-3960))"); a.legend(fontsize=7, ncol=6)
mm = (w_ > 6556) & (w_ < 6570)
for k, col in enumerate(("C0", "C1", "C2")): ax[2].plot(w_[mm], np.array(tab[f"flux_ep{k+1}"], float)[m][mm], color=col, lw=0.6, label=f"epoch {k+1}")
ax[2].plot(w_[mm], np.array(tab["flux"], float)[m][mm], "k", lw=1.2, label="co-add"); ax[2].plot(w_[mm], sunh[mm], color="0.5", lw=1, label="Sun (degraded)"); ax[2].plot(w_[mm], mha[mm], "r", lw=1, label="PHOENIX (star pars)")
ax[2].legend(fontsize=7, ncol=6); ax[2].set_title("H-alpha")
fig.tight_layout(); fig.savefig(HERE + "/plots/activity.png", dpi=80)

"""Line diagnostics on the co-added rest-frame spectrum, differential to the Sun (Kurucz 2005 atlas degraded to the FEROS
profile): equivalent widths of Ba II, Y II, Fe II and Fe I comparison lines, observed versus PHOENIX solar-scaled models at
the fitted parameters; Li I 6707.8 equivalent width / upper limit.
Output: data/lines.json, plots/lines_ba_y.png, plots/li.png.    Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from numpy.polynomial import legendre as L
from astropy.table import Table
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import templates as T, specfit as SF, lsf
raw = json.load(open(HERE + "/data/params_fit_raw.json")); ERR_INFL = raw["err_inflation"]
tab = Table.read(HERE + "/data/coadd_rest.fits"); wl = np.array(tab["wave_air"], float); LG = np.log(wl)
flux = np.array(tab["flux"], float); err = np.array(tab["err"], float)*ERR_INFL; tell = np.array(tab["telluric"], bool); tdep = np.array(tab["telluric_depth"], float)
sa = np.loadtxt(HERE + "/cache/solar/solarfluxintwl.asc", skiprows=14); sw = sa[:, 0]*10.0; sf = sa[:, 1]
lgs = np.arange(np.log(4400.0), np.log(6850.0), 0.4/C_KMS); sfl = np.interp(lgs, np.log(sw), sf)
PST = raw["star_joint"]; PSU = raw["sun_joint"]
VM_ST, VM_SU = raw["vmac_star"], raw["vmac_sun"]
def local(lam0, half=4.0, hw=0.30, which="star", pars=None, exclude=()):
    """Return dict with normalised observed and model spectra around lam0 and EWs integrated over +-hw (mA)."""
    lo, hi = lam0 - half, lam0 + half; m = (LG >= np.log(lo)) & (LG < np.log(hi)); fw = float(lsf.fwhm_coadd(lam0))
    if which == "star":
        f = flux[m]; e = err[m]; p = dict(PST); vm = VM_ST
    else:
        y = T.conv(sfl, gauss_kernel_kms(fw/2.354820045, 0.4)); f = np.interp(LG[m], lgs, y); e = np.full(m.sum(), 0.003); p = dict(PSU); vm = VM_SU
    if pars: p.update(pars)
    lam = wl[m]
    use = np.isfinite(f) & (np.abs(lam - lam0) > hw + 0.05)
    if which == "star": use &= ~tell[m]
    for c, h in exclude: use &= np.abs(lam - c) > h
    W = SF.Window(lo, hi, LG[m], f, e, use, fw, vm, ndeg=1)
    best = None
    for dv in np.arange(-1.0, 1.01, 0.1):
        c = np.sum(W.resid(p["teff"], p["logg"], p["mh"], p["vsini"], dv)**2)
        if best is None or c < best[0]: best = (c, dv)
    mod, cont = W.model(p["teff"], p["logg"], p["mh"], p["vsini"], best[1], return_cont=True)
    # continuum = polynomial x highest model point in the window; refine so that the model's own pseudo-continuum is at 1
    fn = f/cont; mn = mod/cont; en = e/cont
    k = np.abs(lam - lam0) <= hw; dl = np.gradient(lam)
    ew_o = np.sum((1 - fn[k])*dl[k])*1000; ew_m = np.sum((1 - mn[k])*dl[k])*1000
    e_ew = np.sqrt(np.sum((en[k]*dl[k])**2))*1000*np.sqrt(2.0)        # x sqrt(2): correlated 1 km/s bins (native pixels ~2.5 km/s)
    rms = float(np.std((fn - mn)[use]))
    return dict(lam=lam, fn=fn, mn=mn, en=en, ew_obs=float(ew_o), ew_mod=float(ew_m), e_ew=float(e_ew), dv=best[1], rms=rms, W=W, cont=cont,
                tell_max=float(np.max(tdep[m][k])) if which == "star" else 0.0)
LINES = {  # air wavelengths (A); species; half-width of the integration window (A)
 "Ba II 5853.67": (5853.668, "BaII", 0.28), "Ba II 6141.71": (6141.713, "BaII", 0.33), "Ba II 6496.90": (6496.897, "BaII", 0.30),
 "Y II 4883.68": (4883.684, "YII", 0.22), "Y II 5087.42": (5087.416, "YII", 0.22), "Y II 5200.41": (5200.406, "YII", 0.22), "Y II 5402.77": (5402.774, "YII", 0.20), "Y II 4900.12": (4900.120, "YII", 0.22),
 "Fe II 5234.62": (5234.625, "FeII", 0.25), "Fe II 5425.25": (5425.257, "FeII", 0.22), "Fe II 6084.11": (6084.111, "FeII", 0.22), "Fe II 6149.25": (6149.258, "FeII", 0.22),
 "Fe II 6247.56": (6247.557, "FeII", 0.25), "Fe II 6432.68": (6432.680, "FeII", 0.22), "Fe II 6456.38": (6456.383, "FeII", 0.25), "Fe II 5991.38": (5991.376, "FeII", 0.22),
 "Fe I 5855.08": (5855.077, "FeI", 0.22), "Fe I 5856.09": (5856.088, "FeI", 0.22), "Fe I 6151.62": (6151.617, "FeI", 0.22), "Fe I 6157.73": (6157.728, "FeI", 0.25), "Fe I 6165.36": (6165.360, "FeI", 0.22),
 "Fe I 6173.33": (6173.334, "FeI", 0.25), "Fe I 6498.94": (6498.939, "FeI", 0.22), "Fe I 6703.57": (6703.567, "FeI", 0.22), "Fe I 6705.10": (6705.101, "FeI", 0.22), "Fe I 6726.67": (6726.666, "FeI", 0.22),
 "Fe I 6750.15": (6750.152, "FeI", 0.25), "Fe I 6810.26": (6810.263, "FeI", 0.22), "Ni I 6643.63": (6643.630, "NiI", 0.25), "Ni I 6767.77": (6767.768, "NiI", 0.25), "Ca I 6166.44": (6166.439, "CaI", 0.25),
 "Si I 6142.48": (6142.483, "SiI", 0.18), "Ti I 5866.45": (5866.451, "TiI", 0.22), "Cr I 5787.92": (5787.918, "CrI", 0.20), "Zr II? 5112.27": (5112.270, "ZrII", 0.18),
 "La II 6390.48": (6390.477, "LaII", 0.18), "Ce II 5274.23": (5274.229, "CeII", 0.18), "Nd II 5319.81": (5319.810, "NdII", 0.18),
}
res = {}
print(f"{'line':16s} {'EWobs*':>7s} {'err':>5s} {'EWmod*':>7s} {'EWobsSun':>8s} {'EWmodSun':>8s}  {'R*':>6s} {'Rsun':>6s} {'D=R*/Rsun':>9s}  tell")
for name, (lam0, sp, hw) in LINES.items():
    try:
        a = local(lam0, hw=hw, which="star"); b = local(lam0, hw=hw, which="sun")
    except Exception as ex:
        print(name, "failed", ex); continue
    # sensitivity of the model EW to the stellar parameters
    sens = {}
    for key, dlt in (("teff", 100.0), ("logg", 0.15), ("mh", 0.10)):
        up = local(lam0, hw=hw, which="star", pars={key: PST[key] + dlt}); sens[key] = float(np.log10(up["ew_mod"]/a["ew_mod"])) if a["ew_mod"] > 0 and up["ew_mod"] > 0 else float("nan")
    Rs = a["ew_obs"]/a["ew_mod"]; Ru = b["ew_obs"]/b["ew_mod"]
    res[name] = dict(lam=lam0, species=sp, hw=hw, ew_obs_star=a["ew_obs"], e_ew_star=a["e_ew"], ew_mod_star=a["ew_mod"], ew_obs_sun=b["ew_obs"], ew_mod_sun=b["ew_mod"],
                     R_star=Rs, R_sun=Ru, D=Rs/Ru, e_D=a["e_ew"]/a["ew_obs"]*Rs/Ru, dlogEW_dTeff100=sens["teff"], dlogEW_dlogg015=sens["logg"], dlogEW_dMH01=sens["mh"], telluric_max=a["tell_max"], rms_star=a["rms"])
    print(f"{name:16s} {a['ew_obs']:7.1f} {a['e_ew']:5.1f} {a['ew_mod']:7.1f} {b['ew_obs']:8.1f} {b['ew_mod']:8.1f}  {Rs:6.3f} {Ru:6.3f} {Rs/Ru:9.3f}  {a['tell_max']:.3f}  sens(T+100,g+0.15,M+0.1) {sens['teff']:+.3f} {sens['logg']:+.3f} {sens['mh']:+.3f}")
def stats(sp, sel=lambda r: True):
    v = np.array([r["D"] for r in res.values() if r["species"] == sp and sel(r)]); return (float(np.mean(v)), float(np.std(v, ddof=1)/np.sqrt(len(v))) if len(v) > 1 else float("nan"), int(len(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"))
summ = {sp: stats(sp) for sp in ("BaII", "YII", "FeII", "FeI")}
for sp, s in summ.items(): print(f"species {sp}: mean D = {s[0]:.3f} +- {s[1]:.3f} (n = {s[2]}, sd {s[3]:.3f})")
out = dict(lines=res, summary_D={k: dict(mean=v[0], sem=v[1], n=v[2], sd=v[3]) for k, v in summ.items()}, star_model=PST, sun_model=PSU)
# ---- [Ba/Fe], [Y/Fe] relative to Fe II (same ionisation stage -> gravity sensitivity largely cancels)
S_BA = (0.45, 0.15); S_Y = (0.75, 0.15); S_FE2 = (0.75, 0.15)      # adopted d log EW / d log abundance for saturated Ba II, moderately weak Y II and Fe II lines
def abund(sp, slope):
    d, ed, n, sd = summ[sp]; f, ef, nf, sdf = summ["FeII"]
    ed_use = max(ed if np.isfinite(ed) else 0.0, sd/np.sqrt(max(n, 1)) if np.isfinite(sd) else 0.0, 0.03)
    x = np.log10(d)/slope[0] - np.log10(f)/S_FE2[0]
    e_stat = np.hypot(ed_use/d/np.log(10)/slope[0], max(ef, 0.02)/f/np.log(10)/S_FE2[0])
    e_slope = abs(np.log10(d))/slope[0]*slope[1]/slope[0]
    return float(x), float(np.sqrt(e_stat**2 + e_slope**2 + 0.10**2)), float(e_stat)
out["Ba_Fe"] = dict(zip(("value", "err_total", "err_stat"), abund("BaII", S_BA))); out["Y_Fe"] = dict(zip(("value", "err_total", "err_stat"), abund("YII", S_Y)))
out["slopes_adopted"] = dict(BaII=S_BA, YII=S_Y, FeII=S_FE2, note="curve-of-growth slopes are assumed, not computed; 0.10 dex added in quadrature for model/parameter systematics")
print("[Ba/Fe] = %+.2f +- %.2f (stat %.2f);  [Y/Fe] = %+.2f +- %.2f (stat %.2f)" % (*out["Ba_Fe"].values(), *out["Y_Fe"].values()))
# ---- Li I 6707.8
a = local(6707.81, half=4.5, hw=0.30, which="star", exclude=[(6707.81, 0.9)]); b = local(6707.81, half=4.5, hw=0.30, which="sun", exclude=[(6707.81, 0.9)])
lam = a["lam"]; m = (lam > 6706.9) & (lam < 6708.7)
# empirical blend model: the degraded solar spectrum (Li ~ 2 mA in the Sun) with line strengths scaled to the star via the neighbouring Fe I lines
def tau(x): return -np.log(np.clip(x, 1e-3, None))
sun_fn = np.interp(lam, b["lam"], b["fn"])
k_fe = (np.abs(lam - 6703.57) < 0.22) | (np.abs(lam - 6705.10) < 0.22) | (np.abs(lam - 6710.32) < 0.2)
beta = float(np.sum(tau(a["fn"][k_fe])*tau(sun_fn[k_fe]))/np.sum(tau(sun_fn[k_fe])**2))
blend = np.exp(-beta*tau(sun_fn))
sigL = np.hypot(float(lsf.fwhm_coadd(6707.8))/2.3548/C_KMS*6707.8, 0.065)       # LSF + doublet splitting/thermal (A)
def gl(x, ew): return -ew/1000/(np.sqrt(2*np.pi)*sigL)*np.exp(-0.5*((x - 6707.81)/sigL)**2)
mm = (lam > 6707.2) & (lam < 6708.5)
p, cv = curve_fit(gl, lam[mm], (a["fn"] - blend)[mm], p0=[5.0], sigma=a["en"][mm], absolute_sigma=True)
resid_sd = float(np.std((a["fn"] - blend)[(lam > 6708.6) & (lam < 6711.8) & (np.abs(lam - 6710.32) > 0.35)]))
# empirical uncertainty: fit the same Gaussian at 40 line-free offsets of the (data - blend) residual
offs = []
for c0 in np.arange(6699.5, 6716.0, 0.35):
    if abs(c0 - 6707.81) < 0.8: continue
    q = (lam > c0 - 0.65) & (lam < c0 + 0.65)
    if q.sum() < 20 or not np.all(np.isfinite(a["fn"][q])): continue
    g2 = lambda x, ew: -ew/1000/(np.sqrt(2*np.pi)*sigL)*np.exp(-0.5*((x - c0)/sigL)**2)
    try:
        pp, _ = curve_fit(g2, lam[q], (a["fn"] - blend)[q], p0=[0.0]); offs.append(pp[0])
    except Exception: pass
offs = np.array(offs); emp = float(1.4826*np.median(np.abs(offs - np.median(offs))))
ew_direct = float(np.sum((blend - a["fn"])[np.abs(lam - 6707.81) < 0.25]*np.gradient(lam)[np.abs(lam - 6707.81) < 0.25])*1000)
ew_raw = float(np.sum((1 - a["fn"])[(lam > 6707.25) & (lam < 6708.1)]*np.gradient(lam)[(lam > 6707.25) & (lam < 6708.1)])*1000)
ew_blend = float(np.sum((1 - blend)[(lam > 6707.25) & (lam < 6708.1)]*np.gradient(lam)[(lam > 6707.25) & (lam < 6708.1)])*1000)
out["Li"] = dict(ew_fit_mA=float(p[0]), e_formal_mA=float(np.sqrt(cv[0, 0])), e_empirical_mA=emp, ew_direct_mA=ew_direct, beta_line_scaling=beta, n_offsets=int(len(offs)),
                 ew_total_feature_6707p25_6708p10_mA=ew_raw, ew_blend_model_same_window_mA=ew_blend, upper_limit_3sigma_mA=float(max(p[0], 0) + 3*max(emp, np.sqrt(cv[0, 0]))), resid_sd=resid_sd)
print("Li I 6707.8: EW = %.1f +- %.1f (formal) +- %.1f (empirical, %d offsets) mA; direct %.1f mA; total 6707.25-6708.10 feature %.1f mA of which blend model %.1f mA; beta %.2f; 3-sigma upper limit %.1f mA" %
      (p[0], np.sqrt(cv[0, 0]), emp, len(offs), ew_direct, ew_raw, ew_blend, beta, out["Li"]["upper_limit_3sigma_mA"]))
json.dump(out, open(HERE + "/data/lines.json", "w"), indent=1)
# ---- plots
fig, ax = plt.subplots(2, 4, figsize=(17, 7)); ax = ax.ravel()
for a_, nm in zip(ax, ["Ba II 5853.67", "Ba II 6141.71", "Ba II 6496.90", "Y II 4883.68", "Y II 5087.42", "Y II 5200.41", "Fe II 6432.68", "Fe II 6247.56"]):
    lam0, sp, hw = LINES[nm]; s_ = local(lam0, half=2.2, hw=hw, which="star"); u_ = local(lam0, half=2.2, hw=hw, which="sun")
    a_.plot(s_["lam"], s_["fn"], "k", lw=1, label="star"); a_.plot(s_["lam"], s_["mn"], "r", lw=0.8, label="PHOENIX (star pars)")
    a_.plot(u_["lam"], u_["fn"] + 0.25, color="0.5", lw=1, label="Sun (degraded) +0.25"); a_.plot(u_["lam"], u_["mn"] + 0.25, "C1", lw=0.8, label="PHOENIX (solar pars) +0.25")
    a_.axvspan(lam0 - hw, lam0 + hw, color="C0", alpha=0.12); a_.set_title(nm, fontsize=9); a_.set_ylim(0.2, 1.35)
ax[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(HERE + "/plots/lines_ba_y.png", dpi=80)
fig, a_ = plt.subplots(1, 1, figsize=(9, 4))
a_.plot(lam, a["fn"], "k", lw=1, label="star (co-add)"); a_.plot(lam, blend, "C1", lw=1, label="degraded Sun, lines scaled x%.2f" % beta); a_.plot(lam, a["mn"], "r:", lw=0.8, label="PHOENIX (meteoritic Li)")
a_.plot(lam, a["fn"] - blend + 0.8, "C0", lw=0.8, label="difference + 0.8"); a_.axvline(6707.81, color="0.5", ls=":"); a_.set_xlim(6702.5, 6712.5); a_.set_ylim(0.55, 1.08); a_.legend(fontsize=7); a_.set_xlabel("rest wavelength [A]")
fig.tight_layout(); fig.savefig(HERE + "/plots/li.png", dpi=90)

"""Instrumental profile in the OBJECT fibre from the night-sky [O I] 5577.338 and 6300.304 emission lines (intrinsically
narrow: thermal FWHM ~0.7 and ~1.6 km/s), fitted in native pixels after subtracting a local stellar model; compared with the
lamp-fibre line widths (25th percentile) at the same wavelength and epoch.  Output: data/lsf_skylines.json.  Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from scipy.optimize import curve_fit
from common import *
import templates as T, rvfit, wavecal, lsf
rv = json.load(open(HERE + "/data/rv_final.json")); R0 = rv["nominal"]
VAPP = [R0["rv3_topo"] + R0["d1"]["wmean"], R0["rv3_topo"] + R0["d2"]["wmean"], R0["rv3_topo"]]
lgT, fT = T.phx_broadened(5500, 4.5, 0.5, R=46000, vmac=3, vsini=2)
out = {}; rows = []
for lam0, therm in ((5577.338, 0.74), (6300.304, 1.6)):
    for i in range(3):
        epn = i + 1
        for o in range(39):
            w, f, s = wavecal.order(epn, o)
            if not (w[300] < lam0 < w[-300]): continue
            rr = rvfit.fit_chunk(w, f, lam0 - 6, lam0 + 6, lgT, fT, VAPP[i], ndeg=3, vwide=6, mask_obs=[(lam0, 0.45)], return_model=True, min_pix=120)
            if rr is None: continue
            m = (w > lam0 - 0.9) & (w < lam0 + 0.9)
            tpl = np.interp(np.log(w[m]) - np.log1p(rr["rv"]/C_KMS), lgT, fT)
            ratio = np.interp(w[m], rr["w"], rr["model"]/np.interp(np.log(rr["w"]) - np.log1p(rr["rv"]/C_KMS), lgT, fT))
            resid = f[m] - ratio*tpl; vel = (w[m]/lam0 - 1)*C_KMS; cont = np.median(ratio*tpl)
            g = lambda v, A, mu, sg, c0: c0 + A*np.exp(-0.5*((v - mu)/sg)**2)
            try:
                pg, cv = curve_fit(g, vel, resid, p0=[resid.max(), 0.0, 2.6, 0.0], sigma=s[m], absolute_sigma=True, bounds=([0, -6, 1.2, -np.inf], [np.inf, 6, 5.5, np.inf]))
            except Exception: continue
            eg = np.sqrt(np.diag(cv)); chi = np.sum(((resid - g(vel, *pg))/s[m])**2)/(m.sum() - 4); eg = eg*np.sqrt(max(chi, 1.0))
            snr = pg[0]/eg[0]
            if snr < 8 or abs(pg[1]) > 3: continue
            fw = 2.3548*pg[2]; efw = 2.3548*eg[2]; fw_dec = np.sqrt(max(fw**2 - therm**2, 0.0)); lamp = float(lsf.fwhm_epoch(epn, lam0))
            rows.append(dict(line=lam0, epoch=epn, order=o, fwhm=float(fw), e_fwhm=float(efw), fwhm_deconv=float(fw_dec), lamp_p25=lamp, ratio=float(fw_dec/lamp), e_ratio=float(efw/lamp), snr=float(snr), v=float(pg[1]), amp_over_cont=float(pg[0]/cont)))
            print(f"[O I] {lam0:.1f} epoch {epn} order {o}: FWHM = {fw:.2f} +- {efw:.2f} km/s (thermal-deconvolved {fw_dec:.2f}); lamp-fibre p25 {lamp:.2f}; ratio {fw_dec/lamp:.3f} +- {efw/lamp:.3f}; S/N {snr:.0f}; v {pg[1]:+.2f}")
r = np.array([x["ratio"] for x in rows]); e = np.array([x["e_ratio"] for x in rows])
wm = float(np.sum(r/e**2)/np.sum(1/e**2)); we = float(1/np.sqrt(np.sum(1/e**2))); chi2 = float(np.sum(((r - wm)/e)**2))
we_s = we*np.sqrt(max(chi2/(len(r) - 1), 1.0))
print(f"object-fibre / lamp-fibre LSF width ratio: weighted mean {wm:.3f} +- {we:.3f} (scaled {we_s:.3f}); chi2/dof {chi2:.1f}/{len(r)-1}; unweighted mean {r.mean():.3f} sd {r.std(ddof=1):.3f}")
json.dump(dict(lines=rows, ratio_wmean=wm, ratio_err=we, ratio_err_scaled=we_s, chi2=chi2, n=int(len(r)), ratio_mean=float(r.mean()), ratio_sd=float(r.std(ddof=1))), open(HERE + "/data/lsf_skylines.json", "w"), indent=1)

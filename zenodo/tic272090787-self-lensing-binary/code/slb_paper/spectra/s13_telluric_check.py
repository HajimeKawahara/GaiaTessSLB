"""Zero point and instrumental profile from telluric O2 lines (gamma band in order 27, B band in order 30) and the
night-sky [O I] 5577.338 / 6300.304 emission lines, in the object fibre, for (a) the wavelengths written by the pipeline and
(b) the re-calibrated wavelengths (epoch-3 dispersion relation + lamp-fibre drift).  Telluric features should sit at
0 km/s in the observatory frame.  Output: data/telluric_check.json, plots/telluric_check.png.  Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import templates as T, tellfit, wavecal
ep = json.load(open(HERE + "/data/epochs.json"))
lgT, fT = T.phx_broadened(5600, 4.5, 0.0, R=48000, vmac=3, vsini=4)
VS_TOPO0 = [65.5 - ep[0]["barycorr_header_kms"], 28.5 - ep[1]["barycorr_header_kms"], 49.2 - ep[2]["barycorr_header_kms"]]
WIN = {"O2 gamma (order 27)": (27, 6274.0, 6322.0), "O2 gamma (order 26)": (26, 6274.0, 6228.0+0.0), "O2 B (order 30)": (30, 6864.0, 6956.0), "O2 B (order 31)": (31, 6941.0, 6958.0)}
WIN = {k: v for k, v in WIN.items() if v[2] > v[1]}
out = {}
fig, ax = plt.subplots(3, 2, figsize=(16, 10))
for i in range(3):
    epn = i + 1
    for cal in ("pipeline", "recal"):
        for name, (o, lo, hi) in WIN.items():
            w, f, s = wavecal.order(epn, o)
            if cal == "pipeline": w = wavecal.wave_drs(epn, o)/(1 + ep[i]["barycorr_header_kms"]/C_KMS)
            sky_mask = [(6300.304, 0.5), (6363.776, 0.5)]
            try:
                r = tellfit.fit(w, f, s, lo, hi, lgT, fT, vs0=VS_TOPO0[i], ndeg=4, mask=sky_mask)
            except Exception as ex:
                print("fail", epn, cal, name, ex); continue
            out[f"e{epn}|{cal}|{name}"] = {k: float(r[k]) for k in ("v_s", "v_t", "alpha", "R", "e_v_s", "e_v_t", "e_R", "redchi", "depth")}
            print(f"epoch {epn} {cal:8s} {name:20s}: v_tell = {r['v_t']:+7.3f} +- {r['e_v_t']:.3f} km/s   v_star(topo) = {r['v_s']:7.3f} +- {r['e_v_s']:.3f}   alpha {r['alpha']:.2f}  R = {r['R']:.0f} +- {r['e_R']:.0f}  redchi {r['redchi']:.2f}")
            if cal == "recal" and "order 30" in name:
                ax[i, 0].plot(r["w"], r["f"]/np.median(r["f"]), "k", lw=0.5); ax[i, 0].plot(r["w"], r["model"]/np.median(r["f"]), "r", lw=0.5); ax[i, 0].set_xlim(6866, 6900); ax[i, 0].set_title(f"epoch {epn} O2 B band, re-calibrated")
            if cal == "recal" and "order 27" in name:
                ax[i, 1].plot(r["w"], r["f"]/np.median(r["f"]), "k", lw=0.5); ax[i, 1].plot(r["w"], r["model"]/np.median(r["f"]), "r", lw=0.5); ax[i, 1].set_title(f"epoch {epn} O2 gamma band")
        # sky emission lines: subtract a local stellar model = template fitted in +-6 A around the line, fit a Gaussian
        import rvfit
        for lam0 in (5577.338, 6300.304):
            for o in range(39):
                w, f, s = wavecal.order(epn, o)
                if cal == "pipeline": w = wavecal.wave_drs(epn, o)/(1 + ep[i]["barycorr_header_kms"]/C_KMS)
                if not (w[150] < lam0 < w[-150]): continue
                rr = rvfit.fit_chunk(w, f, lam0 - 7, lam0 + 7, lgT, fT, VS_TOPO0[i], ndeg=3, vwide=25, mask_obs=[(lam0, 0.45)], return_model=True, min_pix=150)
                if rr is None: continue
                # evaluate the model on all pixels including the masked line
                m = (w > lam0 - 1.5) & (w < lam0 + 1.5)
                from numpy.polynomial import legendre as L
                xx = 2*(w[m] - (lam0 - 7))/14 - 1
                # continuum from neighbouring model pixels (interpolate model/template ratio)
                tpl = np.interp(np.log(w[m]) - np.log1p(rr["rv"]/C_KMS), lgT, fT)
                ratio = np.interp(w[m], rr["w"], rr["model"]/np.interp(np.log(rr["w"]) - np.log1p(rr["rv"]/C_KMS), lgT, fT))
                resid = f[m] - ratio*tpl; vel = (w[m]/lam0 - 1)*C_KMS; cont = np.median(ratio*tpl)
                g = lambda v, A, mu, sg: A*np.exp(-0.5*((v - mu)/sg)**2)
                try:
                    pg, cv = curve_fit(g, vel, resid, p0=[resid.max(), 0.0, 2.8], sigma=s[m], absolute_sigma=True, bounds=([0, -12, 1.5], [np.inf, 12, 6]))
                    eg = np.sqrt(np.diag(cv))
                except Exception: continue
                snr = pg[0]/eg[0] if eg[0] > 0 else 0
                out[f"e{epn}|{cal}|[OI]{lam0:.0f} (order {o})"] = dict(v=float(pg[1]), e_v=float(eg[1]), amp_over_cont=float(pg[0]/cont), sigma_kms=float(pg[2]), snr=float(snr))
                print(f"epoch {epn} {cal:8s} [O I] {lam0:.3f} order {o}: v = {pg[1]:+6.2f} +- {eg[1]:.2f} km/s  amp/cont {pg[0]/cont:.3f}  sigma {pg[2]:.2f} km/s  S/N {snr:.1f}")
json.dump(out, open(HERE + "/data/telluric_check.json", "w"), indent=1)
fig.tight_layout(); fig.savefig(HERE + "/plots/telluric_check.png", dpi=80)

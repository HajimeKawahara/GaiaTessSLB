"""Final v sin i: combines the chi^2 scans of s21_vsini.py (instrumental-profile scale x macroturbulence grid) with priors on
(i) the object-fibre profile width relative to the lamp-fibre line widths, from the night-sky [O I] lines and the telluric
bands, and (ii) the macroturbulence (Doyle et al. 2014 calibration, rms 0.73 km/s), by Monte Carlo.
Output: data/vsini.json.     Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from scipy.interpolate import RegularGridInterpolator
from common import *
import lsf, specfit as SF
a = json.load(open(HERE + "/data/vsini_scans.json")); b = json.load(open(HERE + "/data/vsini_scans_narrow.json"))
sc = {**a["scans"], **b["scans"]}
scales = np.array([0.85, 0.90, 0.95, 1.0, 1.05]); zetas = np.array([0.0, 1.5, 2.0, 2.5, 3.0, 3.5])
V = np.array([[sc[f"star|zeta{z}|lsf{s}"]["vsini"] for z in zetas] for s in scales])
UL = np.array([[sc[f"star|zeta{z}|lsf{s}"]["ul95"] for z in zetas] for s in scales])
PW = np.array([[np.median(sc[f"star|zeta{z}|lsf{s}"]["per_window"]) for z in zetas] for s in scales])
PWSD = np.array([[np.std(sc[f"star|zeta{z}|lsf{s}"]["per_window"][:8], ddof=1) for z in zetas] for s in scales])
print("v sin i (km/s) from the joint chi^2 minimum; rows = LSF scale, columns = zeta", zetas)
for s, row in zip(scales, V): print(f"   x{s:.2f}: " + "  ".join(f"{v:5.2f}" for v in row))
# ---- prior on the LSF scale (object fibre / lamp-fibre 25th percentile)
sky = json.load(open(HERE + "/data/lsf_skylines.json")); tz = json.load(open(HERE + "/data/telluric_zero.json"))
CEN = {"O2 gamma": 6298, "O2 B": 6910, "H2O 7200 (o31)": 7180, "H2O 7200 (o32)": 7250, "O2 A (o33)": 7635, "O2 A (o34)": 7682, "H2O 8200 (o35)": 8178, "H2O 8200 (o36)": 8290}
rows = {}
for band, lam in CEN.items():
    r = []
    for e in (1, 2, 3):
        k = f"{band}|e{e}"
        if k in tz and 30000 < tz[k]["R"] < 110000: r.append((C_KMS/tz[k]["R"])/float(lsf.fwhm_epoch(e, lam)))
    if r: rows[band] = float(np.mean(r))
tel = np.array(list(rows.values()))
print("telluric-band profile width / lamp-fibre width:", {k: round(v, 3) for k, v in rows.items()})
allr = np.concatenate([tel, [sky["ratio_wmean"]]])
S_MEAN = float(np.mean(allr)); S_SD = float(np.std(allr, ddof=1)); S_SEM = S_SD/np.sqrt(len(allr))
print(f"object-fibre LSF scale: mean of {len(allr)} indicators {S_MEAN:.3f}, sd {S_SD:.3f}, sem {S_SEM:.3f}; sky lines alone {sky['ratio_wmean']:.3f} +- {sky['ratio_err_scaled']:.3f}")
S_SIG = max(S_SD/np.sqrt(2), 0.05)        # adopted 1-sigma: indicators are few and partly systematic; do not use the sem
pf = json.load(open(HERE + "/data/params_final.json"))["adopted"]
Z_MEAN = float(SF.vmac_doyle(pf["teff"], pf["logg_parallax"])); Z_SIG = 0.73
f = RegularGridInterpolator((scales, zetas), V, bounds_error=False, fill_value=None)
rng = np.random.default_rng(5); N = 200000
s = np.clip(rng.normal(S_MEAN, S_SIG, N), 0.85, 1.05); z = np.clip(rng.normal(Z_MEAN, Z_SIG, N), 0.0, 3.5)
v = np.clip(f(np.stack([s, z], axis=1)), 0, None) + rng.normal(0, 0.25, N)       # 0.25 km/s: statistical width of the chi^2 minimum (95% UL - best ~ 0.25-0.3)
v = np.clip(v, 0, None)
q = np.percentile(v, [2.5, 16, 50, 84, 95, 97.5, 99.7])
R1, ER1 = 0.90, 0.04
veq = {P: 2*np.pi*R1*695700.0/(P*86400.0) for P in (7.4, 14.8)}
res = dict(grid=dict(lsf_scales=scales.tolist(), zetas=zetas.tolist(), vsini=V.tolist(), ul95_stat=UL.tolist(), median_per_window=PW.tolist(), sd_per_window_first8=PWSD.tolist()),
           lsf_scale_indicators=dict(telluric=rows, sky_lines=sky["ratio_wmean"], sky_err=sky["ratio_err_scaled"], mean=S_MEAN, sd=S_SD, adopted_sigma=S_SIG),
           zeta_prior=dict(mean=Z_MEAN, sigma=Z_SIG, source="Doyle et al. 2014"), vsini_median=float(q[2]), vsini_p16=float(q[1]), vsini_p84=float(q[3]), vsini_ul95=float(q[4]), vsini_ul997=float(q[6]),
           frac_zero=float(np.mean(v < 0.3)), max_possible=dict(lsf_scale=0.85, zeta=0.0, vsini=float(V[0, 0]), ul95=float(UL[0, 0])),
           nominal=dict(lsf_scale=1.0, zeta=float(json.load(open(HERE + "/data/params_fit_raw.json"))["vmac_star"]), vsini=float(json.load(open(HERE + "/data/params_fit_raw.json"))["star_joint"]["vsini"])),
           sun_check=dict(true=1.8, recovered_zeta3p2=a["injection"]["0.0"]["recovered"], inj_3p1=a["injection"]["3.1"], inj_6p2=a["injection"]["6.2"], lsf_wrong_by_5pc=[a["injection"]["lsf_data_x0.95"]["recovered"], a["injection"]["lsf_data_x1.05"]["recovered"]]),
           v_eq=dict(P7p4=veq[7.4], P14p8=veq[14.8], R1=R1), p_ge_veq_14p8=float(np.mean(v >= veq[14.8])), p_ge_0p8veq_14p8=float(np.mean(v >= 0.8*veq[14.8])), p_ge_veq_7p4=float(np.mean(v >= veq[7.4])),
           p_ge_half_veq_7p4=float(np.mean(v >= 0.5*veq[7.4])),
           sini_7p4=dict(median=float(q[2]/veq[7.4]), ul95=float(q[4]/veq[7.4]), i_max_deg_95=float(np.degrees(np.arcsin(min(q[4]/veq[7.4], 1.0))))),
           sini_14p8=dict(median=float(min(q[2]/veq[14.8], 1.0)), ul95=float(q[4]/veq[14.8])),
           prot_over_sini_min_95_d=float(2*np.pi*R1*695700.0/(q[4]*86400.0)))
print(f"prior: LSF scale {S_MEAN:.3f} +- {S_SIG:.3f}, zeta {Z_MEAN:.2f} +- {Z_SIG:.2f} km/s  ->  v sin i = {q[2]:.2f} (+{q[3]-q[2]:.2f} -{q[2]-q[1]:.2f}) km/s; 95% upper limit {q[4]:.2f}; 99.7% {q[6]:.2f}; fraction < 0.3 km/s {res['frac_zero']:.2f}")
print(f"v_eq for R1 = 0.90: P = 7.4 d -> {veq[7.4]:.2f} km/s; P = 14.8 d -> {veq[14.8]:.2f} km/s.  P(v sin i >= v_eq): 14.8 d {res['p_ge_veq_14p8']:.3f} (>= 0.8 v_eq: {res['p_ge_0p8veq_14p8']:.3f}); 7.4 d {res['p_ge_veq_7p4']:.4f} (>= half: {res['p_ge_half_veq_7p4']:.3f})")
print(f"7.4 d would need sin i < {res['sini_7p4']['ul95']:.2f} (i < {res['sini_7p4']['i_max_deg_95']:.0f} deg, 95%); P_rot/sin i > {res['prot_over_sini_min_95_d']:.1f} d (95%); hard maximum (LSF x0.85, zeta 0): {V[0,0]:.2f} km/s")
json.dump(res, open(HERE + "/data/vsini.json", "w"), indent=1)

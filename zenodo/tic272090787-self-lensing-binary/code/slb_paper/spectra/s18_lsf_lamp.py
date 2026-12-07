"""Instrumental profile from the simultaneous ThAr+Ne lamp spectra (second fibre, DRS stage 4, native pixels):
Gaussian fits to isolated, unsaturated emission lines; widths converted to km/s with the local dispersion of the
epoch-3 relation.  Thorium lines are intrinsically narrow (< 1 km/s), Ar/Ne lines somewhat broader, so the lower part of the
width distribution traces the spectrograph.  Output: data/lsf_lamp.json, plots/lsf_lamp.png.  Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import drs, wavecal
def g(x, a, mu, s, c): return c + a*np.exp(-0.5*((x - mu)/s)**2)
out = {}; fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for epn in (1, 2, 3):
    lamp, _ = drs.image(epn, "1042"); rows = []
    for o in range(8, 34):
        y = lamp[o]; lam = wavecal.wave_drs(3, o); dvpx = np.gradient(lam)/lam*C_KMS
        pk, pr = find_peaks(y, height=(800, 40000), prominence=600, distance=14)
        for p in pk:
            if p < 30 or p > 4060: continue
            sl = slice(p - 7, p + 8); xx = np.arange(p - 7, p + 8); yy = y[sl]
            bg = np.median(np.r_[y[p-14:p-8], y[p+9:p+15]])
            if bg > 0.15*y[p] or np.max(np.r_[y[p-14:p-8], y[p+9:p+15]]) > 0.25*y[p]: continue      # isolated
            try:
                q, _ = curve_fit(g, xx, yy, p0=[y[p] - bg, p, 1.0, bg])
            except Exception: continue
            if not (0.6 < abs(q[2]) < 2.5): continue
            rr = yy - g(xx, *q)
            if np.sqrt(np.mean(rr**2)) > 0.06*q[0]: continue                                         # clean Gaussian
            rows.append((o, q[1], lam[p], 2.3548*abs(q[2]), 2.3548*abs(q[2])*dvpx[p], q[0]))
    r = np.array(rows); fw = r[:, 4]
    q10, q25, q50 = np.percentile(fw, [10, 25, 50])
    out[f"epoch{epn}"] = dict(n=int(len(r)), fwhm_kms_p10=float(q10), fwhm_kms_p25=float(q25), fwhm_kms_median=float(q50), R_p25=float(C_KMS/q25), R_median=float(C_KMS/q50),
                             fwhm_px_median=float(np.median(r[:, 3])), R_by_range={f"{lo}-{hi}": float(C_KMS/np.median(fw[(r[:, 2] > lo) & (r[:, 2] < hi)])) for lo, hi in ((4100, 5000), (5000, 5800), (5800, 6600), (6600, 7700)) if np.sum((r[:, 2] > lo) & (r[:, 2] < hi)) > 5})
    rng_tab = {}
    for lo, hi in ((4100, 4700), (4700, 5300), (5300, 5900), (5900, 6500), (6500, 7100), (7100, 7700)):
        mm = (r[:, 2] > lo) & (r[:, 2] < hi)
        if mm.sum() > 8:
            a10, a25, a50 = np.percentile(fw[mm], [10, 25, 50]); rng_tab[f"{lo}-{hi}"] = dict(n=int(mm.sum()), fwhm_p10=float(a10), fwhm_p25=float(a25), fwhm_p50=float(a50), fwhm_px_p25=float(np.percentile(r[mm, 3], 25)))
            print(f"   epoch {epn} {lo}-{hi}: n {mm.sum():3d}  FWHM p10 {a10:.2f} p25 {a25:.2f} p50 {a50:.2f} km/s  -> R(p25) {C_KMS/a25:.0f}; FWHM p25 {np.percentile(r[mm, 3], 25):.2f} px")
    out[f"epoch{epn}"]["by_range"] = rng_tab
    print(f"epoch {epn}: {len(r)} lines; FWHM median {q50:.2f} km/s (R = {C_KMS/q50:.0f}), 25th pct {q25:.2f} (R = {C_KMS/q25:.0f}), 10th pct {q10:.2f}; median FWHM {np.median(r[:,3]):.2f} px; by range {out[f'epoch{epn}']['R_by_range']}")
    ax[0].plot(r[:, 2], fw, ".", ms=3, label=f"epoch {epn}"); ax[1].hist(fw, bins=np.arange(4, 10, 0.15), histtype="step", label=f"epoch {epn}")
ax[0].set_ylim(4, 10); ax[0].set_xlabel("wavelength [A]"); ax[0].set_ylabel("lamp-line FWHM [km/s]"); ax[0].legend(); ax[1].set_xlabel("FWHM [km/s]")
fig.tight_layout(); fig.savefig(HERE + "/plots/lsf_lamp.png", dpi=90)
json.dump(out, open(HERE + "/data/lsf_lamp.json", "w"), indent=1)

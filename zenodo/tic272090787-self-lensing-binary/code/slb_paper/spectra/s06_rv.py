"""Radial velocities of the three FEROS spectra against a PHOENIX synthetic template (Teff 5600 K, log g 4.5, [M/H] 0;
broadened to R = 48000, vmac = 3, vsini = 4 km/s) in independent, telluric-free wavelength chunks.
Per chunk: chi^2 template matching with a multiplicative Legendre continuum (degree 5), parabola to the chi^2 minimum;
cross-check with a classical normalised cross-correlation function (Gaussian fit to the peak).
Epoch RV = mean over chunks; error from the chunk scatter.  A two-way decomposition RV[e,c] = mu_e + t_c + eps separates
template-mismatch offsets t_c (common to all epochs) from per-epoch wavelength-calibration noise eps.
Outputs: data/rv_chunks.csv, data/rv_epochs.json, plots/rv_chunks.png.   Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, pandas as pd
from numpy.polynomial import legendre as L
from scipy.optimize import curve_fit
from scipy.ndimage import median_filter, binary_dilation
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import templates as T

os.makedirs(HERE + "/plots", exist_ok=True)
ep = json.load(open(HERE + "/data/epochs.json"))
TPL = dict(teff=5600, logg=4.5, mh=0.0, R=48000.0, vmac=3.0, vsini=4.0)
if len(sys.argv) > 1:        # alternative template for the sensitivity test: teff logg mh tag
    TPL.update(teff=int(sys.argv[1]), logg=float(sys.argv[2]), mh=float(sys.argv[3])); TAG = sys.argv[4]
else: TAG = ""
lgT, fT = T.phx_broadened(**TPL)

# telluric-free chunks (air, Angstrom). Avoided: < 4400 (low S/N), Na D + weak H2O 5860-6000, O2 gamma 6270-6330,
# H2O + H-alpha 6460-6600, O2 B > 6865.  Sky [O I] 5577.3 and 6300.3 +- 0.6 A are masked explicitly.
CHUNKS = [(lo, lo + 100) for lo in range(4400, 5800, 100)] + [(5800, 5860), (6000, 6100), (6100, 6200), (6200, 6270),
          (6330, 6400), (6400, 6460), (6600, 6700), (6700, 6800), (6800, 6862)]
SKY = [5577.338, 6300.304, 6363.776]
NDEG = 5

def design(x, tpl, ndeg=NDEG):
    return np.stack([tpl*L.legval(x, np.eye(ndeg + 1)[k]) for k in range(ndeg + 1)], axis=1)

def chi2_at(v, lw, f, wt, x, ndeg=NDEG):
    tpl = np.interp(lw - np.log1p(v/C_KMS), lgT, fT)
    A = design(x, tpl, ndeg)
    Aw = A*wt[:, None]; coef, *_ = np.linalg.lstsq(Aw, f*wt, rcond=None)
    mod = A @ coef
    return np.sum(((f - mod)*wt)**2), mod, coef, tpl

def fit_chunk(w, f, lo, hi, v0, bc, vhalf=12.0, dv=0.25):
    m = (w >= lo) & (w < hi) & np.isfinite(f) & (f > 0)
    for s in SKY:            # sky emission lines sit at +bc in the delivered (barycentric) frame
        m &= np.abs(w - s*(1 + bc/C_KMS)) > 0.6
    if m.sum() < 500: return None
    ww, ff = w[m], f[m]; lw = np.log(ww); x = 2*(ww - lo)/(hi - lo) - 1
    good = np.ones(len(ww), bool); wt = np.ones(len(ww))
    vbest = v0
    for it in range(4):
        c2, mod, coef, tpl = chi2_at(vbest, lw[good], ff[good], wt[good], x[good])
        modall = design(x, np.interp(lw - np.log1p(vbest/C_KMS), lgT, fT)) @ coef
        r = ff - modall
        # noise ~ sqrt(model flux) (photon-limited); scale from the robust residual scatter
        sc = 1.4826*np.median(np.abs(r[good]/np.sqrt(np.clip(modall[good], 1e-6, None))))
        sig = sc*np.sqrt(np.clip(modall, 1e-6, None)); wt = 1/sig
        bad = (r > 4.5*sig) | (r < -6*sig)                       # emission spikes (lamp cross-talk, cosmics) / dropouts
        bad = binary_dilation(bad, iterations=5)
        good = ~bad
        vs = np.arange(vbest - vhalf, vbest + vhalf + dv/2, dv) if it == 0 else np.arange(vbest - 3, vbest + 3 + dv/2, dv)
        c = np.array([chi2_at(v, lw[good], ff[good], wt[good], x[good])[0] for v in vs])
        i = int(np.argmin(c))
        if i < 2 or i > len(c) - 3: return None
        pp = np.polyfit(vs[i-2:i+3], c[i-2:i+3], 2); vbest = -pp[1]/(2*pp[0])
    ndof = good.sum() - (NDEG + 1) - 1
    redchi = c.min()/ndof
    # formal error: Delta chi2 = 1 after rescaling to reduced chi2 = 1, inflated by sqrt(2) for the ~2x oversampled 0.03 A bins
    eform = np.sqrt(redchi/pp[0])*np.sqrt(2.0)
    # classical CCF on the continuum-normalised chunk
    c2, mod, coef, tpl = chi2_at(vbest, lw[good], ff[good], wt[good], x[good])
    cont = L.legval(x, coef)
    fn = np.where(good, ff/cont/np.median(tpl[...]) if False else ff/cont, np.nan)
    tn_grid = lambda v: np.interp(lw - np.log1p(v/C_KMS), lgT, fT)
    vv = np.arange(vbest - 40, vbest + 40.01, 0.5)
    a = fn[good]; tmed = np.median(tn_grid(vbest))
    a = 1 - a/np.nanpercentile(a, 98)
    cc = []
    for v in vv:
        b = tn_grid(v)[good]; b = 1 - b/np.percentile(b, 98)
        cc.append(np.sum((a - a.mean())*(b - b.mean()))/np.sqrt(np.sum((a - a.mean())**2)*np.sum((b - b.mean())**2)))
    cc = np.array(cc)
    try:
        g = lambda v, A, mu, s, c0: c0 + A*np.exp(-0.5*((v - mu)/s)**2)
        sel = np.abs(vv - vbest) < 9
        pg, _ = curve_fit(g, vv[sel], cc[sel], p0=[cc.max() - np.median(cc), vbest, 5.0, np.median(cc)])
        vccf, sccf = pg[1], abs(pg[2])
    except Exception:
        vccf, sccf = np.nan, np.nan
    return dict(lo=lo, hi=hi, rv=vbest, e_formal=eform, redchi=redchi, npix=int(good.sum()), fbad=float(1 - good.mean()),
                rv_ccf=vccf, ccf_sigma=sccf, ccf_peak=float(cc.max()), snr_resid=float(1/sc/np.sqrt(np.median(modall))*np.median(modall)))

rows = []
for i, fn in enumerate(FILES):
    w, f, p = load(fn)
    bc = ep[i]["barycorr_header_kms"]
    # coarse velocity: chi^2 scan on 5000-5600 A in steps of 2 km/s over +-250 km/s
    m = (w > 5200) & (w < 5500) & (f > 0); lw = np.log(w[m]); x = 2*(w[m] - 5200)/300 - 1
    vs = np.arange(-250, 250.1, 2.0); c = [chi2_at(v, lw, f[m], np.ones(m.sum()), x)[0] for v in vs]
    v0 = vs[int(np.argmin(c))]
    print(f"{ep[i]['date_obs'][:10]}: coarse v0 = {v0:.0f} km/s")
    for lo, hi in CHUNKS:
        r = fit_chunk(w, f, lo, hi, v0, bc)
        if r is None: print("   chunk failed", lo, hi); continue
        r.update(epoch=i, date=ep[i]["date_obs"][:10]); rows.append(r)
        print(f"   {lo}-{hi}: RV = {r['rv']:8.3f} +- {r['e_formal']:.3f}  (CCF {r['rv_ccf']:8.3f}, sigma {r['ccf_sigma']:.2f}, peak {r['ccf_peak']:.2f})  redchi {r['redchi']:.2f} fbad {r['fbad']:.3f}")
df = pd.DataFrame(rows)
df.to_csv(HERE + f"/data/rv_chunks{TAG}.csv", index=False)

# ---------- combine
piv = df.pivot(index="lo", columns="epoch", values="rv").dropna()
pivc = df.pivot(index="lo", columns="epoch", values="rv_ccf").dropna()
nch = len(piv)
tc = piv.sub(piv.mean(axis=0), axis=1).mean(axis=1)            # chunk (template-mismatch) offsets, common to epochs
eps = piv.sub(piv.mean(axis=0), axis=1).sub(tc, axis=0)         # per-epoch residuals
out = dict(template=TPL, chunks=[list(c) for c in CHUNKS], n_chunks=int(nch), epochs=[])
print("\nchunk offsets t_c (template mismatch, common):", np.round(tc.values, 2), " sd", round(float(tc.std(ddof=1)), 3))
for i in range(3):
    v = piv[i].values; lam = piv.index.values + 50.0
    mean = v.mean(); sd = v.std(ddof=1); sem = sd/np.sqrt(nch)
    med = np.median(v); mad = 1.4826*np.median(np.abs(v - med))
    # 3-sigma clipped mean
    k = np.abs(v - med) < 3*max(mad, 0.05); cm = v[k].mean(); csem = v[k].std(ddof=1)/np.sqrt(k.sum())
    e_res = eps[i].std(ddof=1)*np.sqrt(3/2)                     # residual sd corrected for the 2 fitted effects per cell (dof (E-1)(C-1)/(EC))
    slope = np.polyfit(lam - 5500, v, 1)
    # bootstrap over chunks
    rng = np.random.default_rng(42 + i); bs = np.array([v[rng.integers(0, nch, nch)].mean() for _ in range(5000)])
    bcorr = ep[i]["barycorr_astropy_kms"] - ep[i]["barycorr_header_kms"]
    row = dict(epoch=i, date_obs=ep[i]["date_obs"], bjd_tdb_mid=ep[i]["bjd_tdb_mid"], rv_mean_raw=float(mean), chunk_sd=float(sd), sem=float(sem),
               rv_median=float(med), mad_sigma=float(mad), rv_clipped_mean=float(cm), sem_clipped=float(csem), n_clipped=int(k.sum()),
               boot_sd=float(bs.std()), rv_ccf_mean=float(pivc[i].mean()), ccf_sem=float(pivc[i].std(ddof=1)/np.sqrt(len(pivc))),
               resid_sd_after_chunk_offsets=float(e_res), sem_rel=float(e_res/np.sqrt(nch)),
               slope_kms_per_1000A=float(slope[0]*1000), barycorr_fix_kms=float(bcorr), rv_bary=float(mean + bcorr),
               ccf_sigma_median=float(df[df.epoch == i]["ccf_sigma"].median()))
    out["epochs"].append(row)
    print(f"epoch {i} {ep[i]['date_obs'][:10]}: mean {mean:.3f} sd {sd:.3f} sem {sem:.3f} | median {med:.3f} MAD {mad:.3f} | clipped {cm:.3f}+-{csem:.3f} (n={k.sum()}) | CCF {row['rv_ccf_mean']:.3f}+-{row['ccf_sem']:.3f} | resid sd {e_res:.3f} -> rel sem {row['sem_rel']:.3f} | slope {row['slope_kms_per_1000A']:+.2f} km/s/1000A | boot {bs.std():.3f}")
out["chunk_offsets_sd"] = float(tc.std(ddof=1)); out["chunk_offsets_sem"] = float(tc.std(ddof=1)/np.sqrt(nch))
json.dump(out, open(HERE + f"/data/rv_epochs{TAG}.json", "w"), indent=1)

fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for i, col in enumerate(("C0", "C1", "C2")):
    d = df[df.epoch == i]
    ax[0].errorbar(d.lo + 50, d.rv - d.rv.mean(), d.e_formal, fmt="o-", color=col, ms=3, lw=0.6, label=f"{ep[i]['date_obs'][:10]}  <RV> = {d.rv.mean():.2f}")
    ax[1].plot(eps.index + 50, eps[i], "o-", color=col, ms=3, lw=0.6)
ax[0].plot(tc.index + 50, tc.values, "k--", lw=1, label="common chunk offset (template mismatch)")
ax[0].set_ylabel("RV(chunk) - epoch mean [km/s]"); ax[0].legend(fontsize=8); ax[1].set_ylabel("residual after common chunk offsets [km/s]"); ax[1].set_xlabel("wavelength [A]")
fig.tight_layout(); fig.savefig(HERE + f"/plots/rv_chunks{TAG}.png", dpi=110)

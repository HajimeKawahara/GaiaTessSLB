"""Paper figure (single column): radial-velocity curve over orbital phase.  Gaia DR3 orbit (K1, gamma, e, omega from the
validated Monte-Carlo draws, phased so that the companion is in front at the TESS mid-pulse time, phase 0) with its 16-84 per
cent band; the three FEROS velocities; the adopted fit (FEROS + Gaia prior, TESS phase); pulse and occultation phases marked.
Lower panel: residuals from the adopted fit.  Output: fig_rv_orbit.pdf / .png.   Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from astropy.io import fits
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
C_GAIA, C_FIT, INK = "#2a78d6", "#eb6834", "#0b0b0b"          # validated colour-blind-safe pair (dataviz validator: all checks pass)
rv = json.load(open(HERE + "/data/rv_final.json")); orb = json.load(open(HERE + "/data/orbit_fit.json"))
t = np.array([e["bjd_tdb_mid"] for e in rv["epochs"]]); y = np.array([e["rv_bary"] for e in rv["epochs"]])
ey = np.sqrt(np.diag(np.array(orb["inputs"]["cov_rel"])))
ph = ((t - T0_TESS)/P_TESS) % 1.0
def kepler_E(M, e):
    E = M + e*np.sin(M)
    for _ in range(30): E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    return E
def shape(phase, k, h):
    e = np.hypot(k, h); w = np.arctan2(h, k)
    nu_c = np.pi/2 - w; E_c = 2*np.arctan2(np.sqrt(1 - e)*np.sin(nu_c/2), np.sqrt(1 + e)*np.cos(nu_c/2)); M_c = E_c - e*np.sin(E_c)
    E = kepler_E(M_c + 2*np.pi*phase, e); nu = 2*np.arctan2(np.sqrt(1 + e)*np.sin(E/2), np.sqrt(1 - e)*np.cos(E/2))
    return np.cos(nu + w) + e*np.cos(w)
pg = np.linspace(-0.06, 1.06, 561)
D = fits.getdata("/PROJECT_ROOT/discovery/harden/refute_A_orbit/data/mc_draws.fits")
rng = np.random.default_rng(11); idx = rng.choice(len(D), 4000, replace=False)
K = np.array(D["K1"], float)[idx]; g = np.array(D["gam"], float)[idx]; e = np.array(D["e"], float)[idx]; w = np.radians(np.array(D["w_spec"], float))[idx]
curves = np.array([g[i] + K[i]*shape(pg, e[i]*np.cos(w[i]), e[i]*np.sin(w[i])) for i in range(len(idx))])
lo, med, hi = np.percentile(curves, [15.865, 50, 84.135], axis=0)
B = orb["B_feros_gaia_dt0"]; kT = orb["inputs"]["ecosw"]
fit = B["gamma"] + B["K1"]*shape(pg, kT, B["esinw"]); fit_at = B["gamma"] + B["K1"]*shape(ph, kT, B["esinw"])
curves_at = np.array([g[i] + K[i]*shape(ph, e[i]*np.cos(w[i]), e[i]*np.sin(w[i])) for i in range(len(idx))])
fig, (a0, a1) = plt.subplots(2, 1, figsize=(3.5, 3.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.25], hspace=0.06))
for a in (a0, a1):
    for x0 in (0.0, 1.0): a.axvline(x0, color="0.55", lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    a.axvline(0.5, color="0.55", lw=0.6, ls=(0, (4, 2)), zorder=0)
a0.fill_between(pg, lo, hi, color=C_GAIA, alpha=0.28, lw=0, zorder=1)
a0.plot(pg, med, color=C_GAIA, lw=1.0, zorder=2, label=r"$Gaia$ DR3 orbit, TESS phase (1$\sigma$ band)")
a0.plot(pg, fit, color=C_FIT, lw=1.0, ls=(0, (5, 2)), zorder=3, label="fit to FEROS (TESS phase)")
for dx in (0.0, 1.0, -1.0):
    xx = ph + dx; m = (xx > -0.06) & (xx < 1.06)
    a0.errorbar(xx[m], y[m], ey[m], fmt="o", ms=4.2, mfc=INK, mec="white", mew=0.6, ecolor=INK, elinewidth=0.8, zorder=5, label="FEROS" if dx == 0 else None)
    a1.errorbar(xx[m], (y - fit_at)[m], ey[m], fmt="o", ms=4.2, mfc=INK, mec="white", mew=0.6, ecolor=INK, elinewidth=0.8, capsize=1.5, zorder=5)
a1.fill_between(pg, lo - fit, hi - fit, color=C_GAIA, alpha=0.28, lw=0, zorder=1); a1.plot(pg, med - fit, color=C_GAIA, lw=1.0, zorder=2)
a1.axhline(0, color=C_FIT, lw=1.0, ls=(0, (5, 2)), zorder=3)
a0.set_xlim(-0.06, 1.06); a0.set_ylim(22, 92); a1.set_ylim(-2.7, 1.7)
a0.set_ylabel(r"Radial velocity (km s$^{-1}$)"); a1.set_ylabel(r"O $-$ C (km s$^{-1}$)"); a1.set_xlabel("Orbital phase (0 = TESS mid-pulse)")
a0.text(0.012, 23.2, "lensing\npulse", fontsize=7, color="0.25", ha="left", va="bottom", linespacing=0.95)
a0.text(0.512, 23.2, "occultation", fontsize=7, color="0.25", ha="left", va="bottom")
a0.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, handlelength=2.2, borderaxespad=0.25, labelspacing=0.25, borderpad=0.25).set_zorder(6)
a0.tick_params(top=True, right=True); a1.tick_params(top=True, right=True)
a0.set_yticks([30, 40, 50, 60, 70, 80]); a1.set_yticks([-2, -1, 0, 1]); a1.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
fig.subplots_adjust(left=0.155, right=0.975, top=0.985, bottom=0.115)
fig.savefig(HERE + "/fig_rv_orbit.pdf"); fig.savefig(HERE + "/fig_rv_orbit.png", dpi=400)
resid_gaia = y - np.median(curves_at, axis=0)
json.dump(dict(phase=ph.tolist(), rv=y.tolist(), err=ey.tolist(), resid_fit=(y - fit_at).tolist(), gaia_pred_median=np.median(curves_at, axis=0).tolist(),
               gaia_pred_sd=np.std(curves_at, axis=0).tolist(), resid_gaia=resid_gaia.tolist()), open(HERE + "/data/fig_rv_orbit_data.json", "w"), indent=1)
print("phases", np.round(ph, 4), "resid fit", np.round(y - fit_at, 3), "Gaia pred", np.round(np.median(curves_at, axis=0), 2), "+-", np.round(np.std(curves_at, axis=0), 2), "obs - Gaia", np.round(resid_gaia, 2))

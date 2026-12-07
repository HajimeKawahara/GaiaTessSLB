"""Radial-velocity figure for the adopted Gaia-free solution (joint_v4: velocities without telluric correction, error model C).
Same layout as spectra/s22_fig_rv.py.  Dashed curve = exact solution of (gamma, K1, e sin w) through the three FEROS
velocities with P, mid-pulse time and e cos w from TESS (no Gaia information); band = Gaia DR3 orbit (Monte-Carlo draws of
harden/refute_A_orbit) placed on the TESS phase.  Lower panel: differences from the FEROS solution (the three points are at
zero by construction).  Run: python -I v07_fig_rv.py  -> fig_rv_orbit.pdf/.png, v07_fig_rv.json

Optional switches (environment variables; without them the script writes exactly the files named above):
 SLB_STYLE=apj   AAS graphics rules: figure at its printed size (3.30 in), no text below 6 pt (axis labels 9 pt so that the
                 exponents are 6.3 pt), "Gaia" upright.  Writes f3a.pdf/.png (200 dpi) to ms/slb_apj/figs_apj and does not
                 rewrite v07_fig_rv.json.  No plotted number differs from the default style.
 SLB_OUT=<dir>   every file of this run goes to <dir> instead.
"""
import os, json
import numpy as np
from scipy.optimize import fsolve
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H)
R = json.load(open(os.path.join(H, "v02_results.json")))
lc = json.load(open(os.path.join(ROOT, "lightcurve", "lc_results.json")))
T0 = lc["adopted"]["ephemeris"]["T_ref_btjd"]["value"] + 2457000.0; P = lc["adopted"]["ephemeris"]["P_d"]["value"]
t = np.array(R["meta"]["bjd"]); y = np.array(R["meta"]["velocities"]); ey = np.array(R["meta"]["velocity_models"]["C"])
i1 = R["item1"]["C"]; kT = i1["ecw"]["value"] if isinstance(i1["ecw"], dict) else float(i1["ecw"])
ph = ((t - T0) / P) % 1.0

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
C_GAIA, C_FIT, INK = "#2a78d6", "#eb6834", "#0b0b0b"
SLB_STYLE, SLB_OUT = os.environ.get("SLB_STYLE", "aa"), os.environ.get("SLB_OUT", "")
if SLB_STYLE not in ("aa", "apj"):
    raise SystemExit("SLB_STYLE must be 'aa' (default) or 'apj'")
SLB_APJ = SLB_STYLE == "apj"
SLB_FIGDIR = SLB_OUT or ("/PROJECT_ROOT/ms/slb_apj/figs_apj" if SLB_APJ else H)
SLB_TABDIR = SLB_OUT or (None if SLB_APJ else H)             # None: the json is not written
os.makedirs(SLB_FIGDIR, exist_ok=True)
if SLB_APJ:
    plt.rcParams.update({"axes.labelsize": 9})               # exponents are set at 0.7 of the label size: 6.3 pt


def sty(aa, apj):
    """value for the default (A&A) style or for the ApJ style"""
    return apj if SLB_APJ else aa


def kepler_E(M, e):
    E = M + e * np.sin(M)
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def shape(phase, k, h):
    """(v - gamma)/K1 at orbital phase (0 = companion in front) for e cos w = k, e sin w = h"""
    e = np.hypot(k, h); w = np.arctan2(h, k)
    nu_c = np.pi / 2 - w; E_c = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu_c / 2), np.sqrt(1 + e) * np.cos(nu_c / 2)); M_c = E_c - e * np.sin(E_c)
    E = kepler_E(M_c + 2 * np.pi * phase, e); nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return np.cos(nu + w) + e * np.cos(w)


sol = fsolve(lambda p: p[0] + p[1] * shape(ph, kT, p[2]) - y, [i1["gamma"]["value"], i1["K1"]["value"], i1["esw"]["value"]], xtol=1e-13)
gam, K1, h = [float(v) for v in sol]
pg = np.linspace(-0.06, 1.06, 561)
D = fits.getdata("/PROJECT_ROOT/discovery/harden/refute_A_orbit/data/mc_draws.fits")
rng = np.random.default_rng(11); idx = rng.choice(len(D), 4000, replace=False)
K = np.array(D["K1"], float)[idx]; g = np.array(D["gam"], float)[idx]; e = np.array(D["e"], float)[idx]; w = np.radians(np.array(D["w_spec"], float))[idx]
curves = np.array([g[i] + K[i] * shape(pg, e[i] * np.cos(w[i]), e[i] * np.sin(w[i])) for i in range(len(idx))])
lo, med, hi = np.percentile(curves, [15.865, 50, 84.135], axis=0)
fit = gam + K1 * shape(pg, kT, h); fit_at = gam + K1 * shape(ph, kT, h)
curves_at = np.array([g[i] + K[i] * shape(ph, e[i] * np.cos(w[i]), e[i] * np.sin(w[i])) for i in range(len(idx))])

fig, (a0, a1) = plt.subplots(2, 1, figsize=sty((3.5, 3.5), (3.30, 3.30)), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.25], hspace=0.06))
for a in (a0, a1):
    for x0 in (0.0, 1.0):
        a.axvline(x0, color="0.55", lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    a.axvline(0.5, color="0.55", lw=0.6, ls=(0, (4, 2)), zorder=0)
a0.fill_between(pg, lo, hi, color=C_GAIA, alpha=0.28, lw=0, zorder=1)
a0.plot(pg, med, color=C_GAIA, lw=1.0, zorder=2, label=sty(r"$Gaia$ DR3 orbit, TESS phase (1$\sigma$ band)", r"Gaia DR3 orbit, TESS phase (1$\sigma$ band)"))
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
_stem = os.path.join(SLB_FIGDIR, sty("fig_rv_orbit", "f3a"))
fig.savefig(_stem + ".pdf"); fig.savefig(_stem + ".png", dpi=sty(400, 200))
out = dict(T0=T0, P=P, ecosw=kT, phase=ph.tolist(), rv=y.tolist(), err=ey.tolist(), exact_solution=dict(gamma=gam, K1=K1, esinw=h), resid_fit=(y - fit_at).tolist(),
           gaia_pred_median=np.median(curves_at, axis=0).tolist(), gaia_pred_sd=np.std(curves_at, axis=0).tolist(), resid_gaia=(y - np.median(curves_at, axis=0)).tolist(),
           stored_item1=dict(K1=i1["K1"], gamma=i1["gamma"], esw=i1["esw"]))
if SLB_TABDIR:
    json.dump(out, open(os.path.join(SLB_TABDIR, "v07_fig_rv.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

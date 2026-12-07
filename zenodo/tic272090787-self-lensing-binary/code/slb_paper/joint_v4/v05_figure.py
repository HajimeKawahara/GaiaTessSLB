"""Mass-comparison figure for the adopted Gaia-free solution (velocity-error model C, M1 = 0.997 +- 0.060 Msun).
Same layout as joint/j03_finalize.py, with the samples of joint_v3/v02_solve.py.
 (a) posteriors of the dynamical mass (FEROS + TESS + M1), of the lensing mass and of their combination (C0, no Gaia orbit)
 (b) white-dwarf radius implied by the pulse amplitude as a function of the assumed lens mass, the dynamical mass and the
     mass-radius relations for H and He atmospheres.
Run: python -I v05_figure.py   -> fig_mass_comparison.pdf/.png, v05_figure.json

Optional switches (environment variables; without them the script writes exactly the files named above):
 SLB_STYLE=apj   AAS graphics rules: figure at its printed size (3.30 in), no text below 6 pt (axis labels 9 pt so that
                 subscripts and exponents are 6.3 pt; legend masses as "0.615 (+0.020/-0.021)" instead of stacked scripts).
                 Writes f3b.pdf/.png (200 dpi) to ms/slb_apj/figs_apj and does not rewrite v05_figure.json.
                 No plotted number differs from the default style.
 SLB_OUT=<dir>   every file of this run goes to <dir> instead.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v00_lib import *

NAME, VEL = "C_broad", "C"
RES = json.load(open(os.path.join(V2DIR, "v02_results.json")))
S = np.load(os.path.join(V2DIR, "v02_samples_%s.npz" % NAME))
cfg = Cfg(NAME, vel=VEL, m1=(M1_0, M1_S_BROAD))
R = RES["configs"][NAME]
md = R["item3"]["M_dyn"]; ml = R["item4"]["lens_esw_feros"]["ML"]; mc = R["item6"]["C0_no_gaia"]["M2"]
ri = R["item4"]["free"]["R_WD_from_amplitude"]; tw = R["item6"]["C0_no_gaia"]["teff"]["value"]
esw_t = tuple(RES["item1"][VEL]["esw_mean_sd"])
CH = "c_aR_gaiak"

BLUE, VERM, GREEN, INK, MUTE = "#0072B2", "#D55E00", "#009E73", "#1a1a1a", "#6b6b6b"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42})
SLB_STYLE, SLB_OUT = os.environ.get("SLB_STYLE", "aa"), os.environ.get("SLB_OUT", "")
if SLB_STYLE not in ("aa", "apj"):
    raise SystemExit("SLB_STYLE must be 'aa' (default) or 'apj'")
SLB_APJ = SLB_STYLE == "apj"
SLB_FIGDIR = SLB_OUT or ("/PROJECT_ROOT/ms/slb_apj/figs_apj" if SLB_APJ else V2DIR)
SLB_TABDIR = SLB_OUT or (None if SLB_APJ else V2DIR)         # None: the json is not written
os.makedirs(SLB_FIGDIR, exist_ok=True)
if SLB_APJ:
    plt.rcParams.update({"axes.labelsize": 9})               # sub/superscripts are set at 0.7 of the label size: 6.3 pt


def sty(aa, apj):
    """value for the default (A&A) style or for the ApJ style"""
    return apj if SLB_APJ else aa


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=sty((3.35, 4.35), (3.30, 4.285)), sharex=True, gridspec_kw=dict(height_ratios=[1.0, 1.35], hspace=0.06))
xg = np.linspace(0.50, 0.74, 961)


def dens(x, ww, bw=0.002):
    h, ed = np.histogram(x, bins=np.linspace(0.40, 0.90, 2001), weights=ww)
    c = 0.5 * (ed[1:] + ed[:-1]); k = np.exp(-0.5 * ((np.arange(-60, 61) * (c[1] - c[0])) / bw) ** 2)
    y = np.convolve(h, k, mode="same"); return np.interp(xg, c, y / y.max())


def lab(d):
    return sty("%.3f$^{+%.3f}_{-%.3f}$", "%.3f (+%.3f/\u2212%.3f)") % (d["value"], d["plus"], d["minus"])     # ApJ: no 5.6 pt scripts


ax1.fill_between(xg, dens(S["C0_M2"], S["C0_w"]), color=GREEN, alpha=0.22, lw=0)
ax1.plot(xg, dens(S["L_ML"], S["L_w"], 0.004), color=VERM, lw=1.4, ls=(0, (5, 1.5)), label="Lensing  " + lab(ml))
ax1.plot(xg, dens(S["D_M2"], S["D_w"]), color=BLUE, lw=1.4, label="Dynamical  " + lab(md))
ax1.plot(xg, dens(S["C0_M2"], S["C0_w"]), color=GREEN, lw=1.4, ls=(0, (1, 1)), label="Combined  " + lab(mc))
ax1.set_ylim(0, 1.72); ax1.set_yticks([0, 0.5, 1.0]); ax1.set_ylabel("Posterior density\n(peak = 1)")
h_, l_ = ax1.get_legend_handles_labels(); o = [1, 0, 2]
ax1.legend([h_[i] for i in o], [l_[i] for i in o], loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0.3, labelspacing=0.25, labelcolor=INK,
           **sty({}, dict(fontsize=7.5)))                    # ApJ: the longer one-line entries must clear the "(a)" label
ax1.text(0.975, 0.93, "(a)", transform=ax1.transAxes, ha="right", va="top", color=INK)

# (b) R_WD implied by the pulse amplitude for an assumed lens mass m: chain with its priors divided out, e sin w from FEROS,
#     separation from Kepler III with the M1 prior applied to (total mass - m)
rng = np.random.default_rng(SEED2 + 102)
d = prep(CH, rng, cfg, True)
N = len(d["K"]); R1_ = rng.normal(cfg.r1[0], cfg.r1[1], N)
pri = CHPR[CH]
lnb = lnN(d["esw"], *esw_t) - lnN(d["aR"], *pri["aR_prior"]) + 2 * np.log(R1_) - 2 * np.log(d["aR"])
if pri["k_prior"] is not None:
    lnb = lnb - lnN(d["esw"], *pri["k_prior"])
a_ = d["aR"] * R1_ / AU_RSUN; mt = a_ ** 3 / (KEP * d["P"] ** 2)
mgrid = np.linspace(0.50, 0.74, 49); band = np.zeros((len(mgrid), 5)); essb = []
for i, m in enumerate(mgrid):
    lw_ = lnb + np.log(mt) - 0.5 * ((mt - m - cfg.m1[0]) / cfg.m1[1]) ** 2
    ww = np.exp(lw_ - np.nanmax(lw_)); ww[~np.isfinite(ww)] = 0
    band[i] = wq(2 * CE * d["g"] * m * a_ - d["K"] * R1_ ** 2, ww, (0.02275, 0.15865, 0.5, 0.84135, 0.97725)); essb.append(ess(ww))
rb = np.sqrt(np.clip(band, 0, None)) * 100
ax2.fill_between(mgrid, rb[:, 0], rb[:, 4], color=VERM, alpha=0.13, lw=0)
ax2.fill_between(mgrid, rb[:, 1], rb[:, 3], color=VERM, alpha=0.30, lw=0)
ax2.plot(mgrid, rb[:, 2], color=VERM, lw=1.4, ls=(0, (5, 1.5)))
ax2.axvspan(md["value"] - md["minus"], md["value"] + md["plus"], color=BLUE, alpha=0.22, lw=0)
ax2.axvline(md["value"], color=BLUE, lw=1.2)
jt = np.searchsorted(WG["TG"], tw) - 1; ft = (tw - WG["TG"][jt]) / (WG["TG"][jt + 1] - WG["TG"][jt])
for atm, ls_, lw__ in (("H", "-", 1.3), ("He", (0, (1, 1.2)), 1.0)):
    Rm = (1 - ft) * WG["R_" + atm][:, jt] + ft * WG["R_" + atm][:, jt + 1]
    ax2.plot(WG["MG"], Rm * 100, color=INK, lw=lw__, ls=ls_)
ax2.errorbar([md["value"]], [ri["value"] * 100], yerr=[[ri["minus"] * 100], [ri["plus"] * 100]], fmt="o", ms=5.5, mfc="white", mec=INK, mew=1.1, ecolor=INK, elinewidth=1.0, capsize=2.2, zorder=5)
ax2.set_xlim(0.52, 0.72); ax2.set_ylim(0, 2.35)
ax2.set_xlabel(r"White-dwarf mass (M$_\odot$)"); ax2.set_ylabel(r"White-dwarf radius ($10^{-2}$ R$_\odot$)")
ax2.text(0.527, 1.53, "mass–radius\nrelation (H, He)", color=INK, ha="left", va="bottom", linespacing=1.05)
ax2.annotate("pulse\namplitude", xy=(0.690, float(np.interp(0.690, mgrid, rb[:, 1]))), xytext=(0.690, 0.72), color=INK, ha="center", va="center", linespacing=1.05,
             arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.6, shrinkA=1, shrinkB=0))
ax2.text(md["value"] + md["plus"] + 0.004, 2.14, "dynamical\nmass", color=INK, ha="left", va="center", linespacing=1.05)
ax2.text(0.975, 0.95, "(b)", transform=ax2.transAxes, ha="right", va="top", color=INK)
for ax in (ax1, ax2):
    ax.tick_params(top=True, right=True, length=3)
    ax.set_xticks(np.arange(0.52, 0.721, 0.04)); ax.set_xticks(np.arange(0.52, 0.721, 0.01), minor=True); ax.tick_params(which="minor", length=1.6, top=True)
fig.subplots_adjust(left=sty(0.165, 0.175), right=sty(0.96, 0.955), top=0.985, bottom=0.105)     # ApJ: 2 pt of white at the page edges
_stem = os.path.join(SLB_FIGDIR, sty("fig_mass_comparison", "f3b"))
fig.savefig(_stem + ".pdf"); fig.savefig(_stem + ".png", dpi=sty(300, 200))
band_at_dyn = [float(np.interp(md["value"], mgrid, band[:, k])) for k in range(5)]
out = dict(config=cfg.describe(), labels=dict(dynamical=md, lensing=ml, combined=mc), R_WD_from_amplitude=ri, teff_for_MR_curves=tw,
           band_rwd2_at_Mdyn=band_at_dyn, band_rwd_at_Mdyn_1e2Rsun=[float(np.sqrt(max(v, 0)) * 100) for v in band_at_dyn], band_ess_min=float(min(essb)), band_ess_at_centre=float(essb[len(essb) // 2]))
if SLB_TABDIR:
    json.dump(out, open(os.path.join(SLB_TABDIR, "v05_figure.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

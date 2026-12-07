"""Paper figures and data-release tables.
 fig_pulse_gallery.{pdf,png}   double column: the 11 pulse epochs, baseline-subtracted, with the joint model
 fig_folded.{pdf,png}          single column: phase-folded, binned pulse and occultation with model and residuals
 fig_occ_omc.{pdf,png}         single column: the occultation epochs (incl. the excluded sector 87) and the O-C diagram
 folded_pulse_binned.csv, folded_occultation_binned.csv, detrended_points.csv
Model = joint MAP of configuration b_aRprior; baselines = per-epoch polynomials fitted together with that model.

Optional switches (environment variables; without them the script writes exactly the files listed above):
 SLB_STYLE=apj   AAS graphics rules: figures at printed size (f2 7.10 in, f1a and f1b 3.30 in), no text below 6 pt, no stroke
                 below 0.5 pt, units as in the ApJ manuscript (hr, minutes).  Writes f2, f1a, f1b .pdf/.png (200 dpi) to
                 ms/slb_apj/figs_apj and does not rewrite the tables.  No plotted number differs from the default style.
 SLB_OUT=<dir>   every file of this run (figures and tables) goes to <dir> instead.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from slb_common import *
import slb_data as D, slb_fit as F, slb_model as M, slb_joint as J

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.0})
BLUE, ORANGE, VERM, GREEN, SKY, PURPLE, GREY = "#0072B2", "#E69F00", "#D55E00", "#009E73", "#56B4E9", "#CC79A7", "#999999"   # Okabe-Ito
SLB_STYLE, SLB_OUT = os.environ.get("SLB_STYLE", "aa"), os.environ.get("SLB_OUT", "")
if SLB_STYLE not in ("aa", "apj"):
    raise SystemExit("SLB_STYLE must be 'aa' (default) or 'apj'")
SLB_APJ = SLB_STYLE == "apj"
SLB_FIGDIR = SLB_OUT or ("/PROJECT_ROOT/ms/slb_apj/figs_apj" if SLB_APJ else HERE)
SLB_TABDIR = SLB_OUT or (None if SLB_APJ else HERE)          # None: tables are not written
os.makedirs(SLB_FIGDIR, exist_ok=True)


def sty(aa, apj):
    """value for the default (A&A) style or for the ApJ style"""
    return apj if SLB_APJ else aa


def slb_save(fig, aa_name, apj_name):
    stem = os.path.join(SLB_FIGDIR, sty(aa_name, apj_name))
    fig.savefig(stem + ".pdf"); fig.savefig(stem + ".png", dpi=sty(300, 200)); plt.close(fig)


JF = json.load(open(os.path.join(HERE, os.environ.get("SLB_JF", "joint_fit.json"))))
th = np.array([JF["b_aRprior"]["map"][k] for k in J.NAMES])
p = J.unpack(th, "aR")
tab = F.table()
data = J.build(exclude=[])


def tcen(e):
    return p["T_ref"] + (e.epoch - J.N_REF) * p["P"] if e.kind == "pulse" else p["T_ref"] + (e.epoch - 0.5 - J.N_REF) * p["P"] + p["dt_oc"]


def inst_model(kind, dt_d):
    """instantaneous model (fraction) at time offsets dt_d from the event centre"""
    if kind == "pulse":
        z = np.sqrt((dt_d / p["tau_p"]) ** 2 + p["b"] ** 2)
        return p["K"] * tab.shape(z, p["K"], p["u1"], p["u2"])
    z = np.sqrt((dt_d / p["tau_o"]) ** 2 + p["bo"] ** 2)
    return -p["D"] * M.disc_overlap_fraction(z, J.RWD)


def detrend(e):
    """baseline-subtracted flux (fraction), exposure-averaged model, time offset (d)"""
    tc = tcen(e)
    off = M.subsample_offsets(e.exp_d)
    m = inst_model(e.kind, (e.t[:, None] + off[None, :] - tc).ravel()).reshape(len(e.t), -1).mean(axis=1)
    base = e.Q @ (e.Q.T @ (e.y - m))
    return e.t - tc, e.y - base, m


def binned(x, y, w, edges):
    i = np.digitize(x, edges) - 1
    xc, yb, eb, nb = [], [], [], []
    for k in range(len(edges) - 1):
        m = i == k
        if m.sum() < 2:
            continue
        ww = w[m]
        xc.append(0.5 * (edges[k] + edges[k + 1])); yb.append(np.sum(ww * y[m]) / np.sum(ww)); eb.append(1 / np.sqrt(np.sum(ww))); nb.append(int(m.sum()))
    return np.array(xc), np.array(yb), np.array(eb), np.array(nb)


det = {}
rows = []
for e in data:
    dt, yd, m = detrend(e)
    det[(e.kind, e.epoch)] = (dt, yd, m, e)
    for a, b_, c, tt in zip(dt, yd, m, e.t):
        rows.append((e.kind, e.epoch, e.sector, D.LABEL[e.product], tt + 2457000.0, a * 24, 1e6 * b_, 1e6 * e.sig, 1e6 * c))
_dp = pd.DataFrame(rows, columns=["kind", "epoch", "sector", "product", "bjd_tdb", "hours_from_mid_event", "flux_ppm", "err_ppm", "model_ppm"])
_dp["bjd_tdb"] = _dp["bjd_tdb"].map(lambda v: f"{v:.6f}")          # %.9g would cut BJD to 0.01 d
_dp["hours_from_mid_event"] = _dp["hours_from_mid_event"].map(lambda v: f"{v:.5f}")
if SLB_TABDIR:
    _dp.to_csv(os.path.join(SLB_TABDIR, "detrended_points.csv"), index=False, float_format="%.6g")

# ---------------------------------------------------------------------------------------------------- figure 1: gallery
pul = [e for e in data if e.kind == "pulse"]
fig, axs = plt.subplots(3, 4, figsize=(7.1, 5.0), sharex=True, sharey=True)
axs = axs.ravel()
xx = np.linspace(-9, 9, 1500) / 24
for ax, e in zip(axs, pul):
    dt, yd, m, _ = det[("pulse", e.epoch)]
    cad_min = e.exp_d * 1440
    if cad_min < 9:
        xs, ys, es, _ = binned(dt * 24, yd * 1e6, np.ones(len(dt)), np.arange(-9, 9.01, 10 / 60))
        ax.plot(xs, ys, ".", color=GREY, ms=2.0, alpha=0.7, zorder=1, rasterized=False)
    else:
        ax.plot(dt * 24, yd * 1e6, ".", color=GREY, ms=2.5, alpha=0.8, zorder=1)
    xs, ys, es, ns = binned(dt * 24, yd * 1e6, np.ones(len(dt)), np.arange(-9, 9.01, 0.5))
    sc = np.array([np.std(yd[(dt * 24 >= a - 0.25) & (dt * 24 < a + 0.25)]) for a in xs]) * 1e6 / np.sqrt(np.maximum(ns, 1))
    sc = np.where(ns > 1, e.sig * 1e6 / np.sqrt(ns), e.sig * 1e6)
    ax.errorbar(xs, ys, sc, fmt="o", color=BLUE, ms=2.6, lw=0.6, zorder=3, mec="none")
    ax.plot(xx * 24, inst_model("pulse", xx) * 1e6, "-", color=VERM, lw=1.1, zorder=4)
    flag = sty(r"$^\dagger$", "†") if e.sector in (27, 88) else ""          # ApJ: dagger at full size (a superscript is 5.6 pt)
    cadlab = sty("2 min", "2 minute") if cad_min < 3 else (f"{cad_min*60:.0f} s" if cad_min < 9 else f"{cad_min:.0f} " + sty("min", "minute"))
    ax.text(0.04, 0.95, f"$n={int(e.epoch)}${flag}  S{e.sector}", transform=ax.transAxes, va="top", ha="left", fontsize=8, zorder=10,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    ax.text(0.96, 0.95, cadlab, transform=ax.transAxes, va="top", ha="right", fontsize=8, color="0.3", zorder=10,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    ax.axhline(0, color="0.5", lw=sty(0.4, 0.6), ls=":")
    ax.set_xlim(-9, 9); ax.set_ylim(-1500, 3100)
    ax.set_xticks([-6, -3, 0, 3, 6])
# 12th panel: all epochs folded, 20-min bins
ax = axs[11]
X = np.concatenate([det[("pulse", e.epoch)][0] for e in pul]) * 24
Y = np.concatenate([det[("pulse", e.epoch)][1] for e in pul]) * 1e6
Wt = np.concatenate([np.full(e.n, 1 / (e.sig * 1e6) ** 2) for e in pul])
xs, ys, es, ns = binned(X, Y, Wt, np.arange(-9, 9.01, 1 / 3))
ax.errorbar(xs, ys, es, fmt="o", color="k", ms=2.4, lw=0.6, zorder=3, mec="none")
ax.plot(xx * 24, inst_model("pulse", xx) * 1e6, "-", color=VERM, lw=1.1, zorder=4)
ax.axhline(0, color="0.5", lw=sty(0.4, 0.6), ls=":")
ax.text(0.04, 0.95, sty("all epochs, 20-min bins", "all epochs,\n20 minute bins"), transform=ax.transAxes, va="top", ha="left", fontsize=8,
        **sty({}, dict(linespacing=1.25)))                                         # ApJ: two lines, one line would touch the frame
for i, ax in enumerate(axs):
    if i >= 8:
        ax.set_xlabel(sty("Time from mid-pulse (h)", "Time from mid-pulse (hr)"))
    if i % 4 == 0:
        ax.set_ylabel("Relative flux (ppm)")
fig.subplots_adjust(left=sty(0.085, 0.088), right=0.99, top=0.99, bottom=0.085, wspace=0.05, hspace=0.06)     # ApJ: 2 pt of white at the left page edge
slb_save(fig, "fig_pulse_gallery", "f2")

# ---------------------------------------------------------------------------------------------------- figure 2: folded
def folded(kind, width_h, exclude=()):
    evs = [e for e in data if e.kind == kind and (e.kind, e.epoch) not in exclude]
    X = np.concatenate([det[(kind, e.epoch)][0] for e in evs]) * 24
    Y = np.concatenate([det[(kind, e.epoch)][1] for e in evs]) * 1e6
    Mo = np.concatenate([det[(kind, e.epoch)][2] for e in evs]) * 1e6
    Wt = np.concatenate([np.full(e.n, 1 / (e.sig * 1e6) ** 2) for e in evs])
    edges = np.arange(-12 - width_h / 2, 12 + width_h, width_h)
    xs, ys, es, ns = binned(X, Y, Wt, edges)
    _, ms, _, _ = binned(X, Mo, Wt, edges)
    return xs, ys, es, ns, ms, len(evs)


fig, axs = plt.subplots(4, 1, figsize=sty((3.5, 5.6), (3.30, 5.28)), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.25, 3, 1.25]))
xx = np.linspace(-12, 12, 4000) / 24
for kind, a0, a1, wh, col, lab in (("pulse", axs[0], axs[1], 1 / 3, BLUE, "Pulse"), ("occ", axs[2], axs[3], 0.5, GREEN, "Occultation")):
    xs, ys, es, ns, ms, nev = folded(kind, wh, exclude=(("occ", 27.5),))
    a0.errorbar(xs, ys, es, fmt="o", color=col, ms=2.8, lw=0.7, mec="none", zorder=3)
    a0.plot(xx * 24, inst_model(kind, xx) * 1e6, "-", color=VERM, lw=1.1, zorder=4)
    a0.axhline(0, color="0.5", lw=sty(0.4, 0.6), ls=":")
    a1.errorbar(xs, ys - ms, es, fmt="o", color=col, ms=2.8, lw=0.7, mec="none")
    a1.axhline(0, color=VERM, lw=0.8)
    a0.set_ylabel("Relative flux (ppm)"); a1.set_ylabel("O$-$C (ppm)")
    a0.text(0.03, 0.95 if kind == "pulse" else 0.36, f"{lab}\n{nev} epochs\n{wh*60:.0f}" + sty("-min bins", " minute bins"), transform=a0.transAxes, va="top", ha="left", fontsize=8,
            linespacing=1.25)
    a1.set_ylim(-330, 330)
    out = pd.DataFrame(dict(hours_from_mid_event=xs, flux_ppm=ys, err_ppm=es, n_points=ns, model_ppm=ms))
    if SLB_TABDIR:
        out.to_csv(os.path.join(SLB_TABDIR, f"folded_{'pulse' if kind == 'pulse' else 'occultation'}_binned.csv"), index=False, float_format="%.6g")
    inb = np.abs(xs) < 9
    print(f"{kind}: folded residual chi2 = {np.sum(((ys-ms)/es)[inb]**2):.1f} for {inb.sum()} bins (|t| < 9 h)")
axs[0].set_ylim(-380, 1520); axs[2].set_ylim(-950, 420)
axs[3].set_xlabel(sty("Time from mid-event (h)", "Time from mid-event (hr)"))
axs[0].set_xlim(-10, 10); axs[0].set_xticks([-8, -4, 0, 4, 8])
fig.subplots_adjust(left=0.19, right=0.985, top=0.99, bottom=0.075, hspace=0.07)
fig.align_ylabels(axs)
slb_save(fig, "fig_folded", "f1a")

# ---------------------------------------------------------------------------------------------------- figure 3: occultations + O-C
ET = pd.read_csv(os.path.join(HERE, "epochs_table.csv"))
TM = json.load(open(os.path.join(HERE, "timing.json")))
fig = plt.figure(figsize=sty((3.5, 6.3), (3.30, 5.94)))
gs = fig.add_gridspec(2, 1, height_ratios=[2.7, 1.0], left=0.2, right=0.985, top=0.99, bottom=0.07, hspace=0.2)
ax = fig.add_subplot(gs[0])
occ = [e for e in data if e.kind == "occ"]
step = 1500
xx = np.linspace(-10, 10, 3000) / 24
yt, yl = [], []
for i, e in enumerate(occ):
    dt, yd, m, _ = det[("occ", e.epoch)]
    xs, ys, es, ns = binned(dt * 24, yd * 1e6, np.ones(len(dt)), np.arange(-10, 10.01, 0.5))
    err = e.sig * 1e6 / np.sqrt(ns)
    excl = e.sector == 87
    col = GREY if excl else GREEN
    ax.errorbar(xs, ys - i * step, err, fmt="o", color=col, ms=2.4, lw=sty(0.5, 0.6), mec="none", zorder=3)
    ax.plot(xx * 24, inst_model("occ", xx) * 1e6 - i * step, color=VERM, lw=1.0, zorder=4, ls="--" if excl else "-")
    yt.append(-i * step); yl.append(f"{e.epoch:.1f}\nS{e.sector}" + ("*" if excl else ""))
ax.set_yticks(yt); ax.set_yticklabels(yl, linespacing=1.1)
ax.tick_params(axis="y", which="both", right=False)
ax.set_xlim(-10, 10); ax.set_ylim(-(len(occ) - 1) * step - 1000, 1900)
ax.set_xticks([-8, -4, 0, 4, 8])
ax.plot([8.6, 8.6], [1250, 1750], color="k", lw=1.2); ax.text(8.3, 1500, "500 ppm", ha="right", va="center", fontsize=8)
ax.set_xlabel(sty("Time from mid-occultation (h)", "Time from mid-occultation (hr)"))
ax.set_ylabel(sty("Orbit number $n+\\frac{1}{2}$ and sector", "Orbit number $n$ and sector"))      # ApJ: no fraction (its digits are 5.95 pt)
ax2 = fig.add_subplot(gs[1])
pu = ET[(ET.kind == "pulse") & ~ET.time_scan_at_edge]; oc = ET[(ET.kind == "occ") & (ET.sector != 87) & ~ET.time_scan_at_edge]
tp = TM["pulse"]
omc_p = (pu.tmid_btjd - (tp["T0"] + pu.epoch * tp["P"])) * 1440
omc_o = (oc.tmid_btjd - (tp["T0"] + oc.epoch * tp["P"])) * 1440
comp = pu.sector.isin([27, 88])
ax2.errorbar(pu.epoch[~comp], omc_p[~comp], pu.tmid_err_min[~comp], fmt="o", color=BLUE, ms=3.2, lw=0.7, label="pulse")
ax2.errorbar(pu.epoch[comp], omc_p[comp], pu.tmid_err_min[comp], fmt="o", color=BLUE, ms=3.2, lw=0.7, mfc="w")
ax2.errorbar(oc.epoch, omc_o, oc.tmid_err_min, fmt="s", color=GREEN, ms=3.0, lw=0.7, label="occultation")
ax2.axhline(0, color=BLUE, lw=0.6)
s = JF["b_aRprior"]["summary"]["occ_offset_min"]
ax2.axhspan(s["median"] - s["minus"], s["median"] + s["plus"], color=GREEN, alpha=0.2, lw=0)
ax2.axhline(s["median"], color=GREEN, lw=0.6)
ax2.set_xlabel("Orbit number"); ax2.set_ylabel(sty("O$-$C (min)", "O$-$C (minutes)"))
ax2.legend(loc="lower right", frameon=False, handletextpad=0.2, borderaxespad=0.2, ncol=2, columnspacing=0.8)
ax2.set_xlim(-1.5, 32.5)
lo = min(omc_p.min() - pu.tmid_err_min.max(), -25); hi = max((omc_o + oc.tmid_err_min).max(), 60)
ax2.set_ylim(lo - 22, hi + 5)
slb_save(fig, "fig_occ_omc", "f1b")
print("figures written")

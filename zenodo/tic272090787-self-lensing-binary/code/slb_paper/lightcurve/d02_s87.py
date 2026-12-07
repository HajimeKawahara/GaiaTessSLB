"""Diagnostic: what is wrong with sector 87 around the predicted occultation n = 27.5 (BTJD 3677.86)?"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from slb_common import *
import slb_data as D, slb_fit as F
tc = T0_INI + 27.5 * P_INI + 35 / 1440
o = load_own(87); q = load_qlp(87)
t = o["t"]
print("S87 own: t range", t.min(), t.max(), "n", len(t), "flagged", (o["q"] != 0).sum(), "unique flags", np.unique(o["q"], return_counts=True))
print("QLP: quality values", np.unique(q["q"], return_counts=True))
gq = q["q"] == 0
print("QLP good time ranges:")
tt = q["t"][gq]; br = np.where(np.diff(tt) > 0.05)[0]
st = np.r_[0, br + 1]; en = np.r_[br, len(tt) - 1]
for a, b in zip(st, en): print("   %.3f - %.3f" % (tt[a], tt[b]))
bad = q["t"][~gq & np.isfinite(q["t"])]
br = np.where(np.diff(bad) > 0.05)[0]; st = np.r_[0, br + 1]; en = np.r_[br, len(bad) - 1]
print("QLP flagged time ranges:")
for a, b in zip(st, en): print("   %.3f - %.3f" % (bad[a], bad[b]))
fig, ax = plt.subplots(5, 1, figsize=(12, 13), sharex=True)
for ap, c in (("ap3", "C0"), ("ap5", "C1"), ("ap7", "C2")):
    ax[0].plot(t, o["lc_" + ap] / np.nanmedian(o["lc_" + ap]), ".", ms=1, color=c, label=ap)
ax[0].plot(q["t"], q["f"] - 0.02, ".", ms=1, color="k", label="QLP SAP (all) - 0.02"); ax[0].plot(q["t"][gq], q["f"][gq] - 0.02, ".", ms=1, color="r", label="QLP good")
ax[0].legend(fontsize=7, ncol=5); ax[0].set_ylim(0.96, 1.02)
ax[1].plot(t, o["bkg0"], ".", ms=1); ax[1].set_ylabel("own bkg (e/s/px)"); ax[1].set_yscale("log")
ax[2].plot(t, o["cenx"] - np.nanmedian(o["cenx"]), ".", ms=1, label="x"); ax[2].plot(t, o["ceny"] - np.nanmedian(o["ceny"]), ".", ms=1, label="y"); ax[2].legend(); ax[2].set_ylim(-0.05, 0.05)
ax[3].plot(t, o["bkgx"], ".", ms=1, label="bkg grad x"); ax[3].plot(t, o["bkgy"], ".", ms=1, label="bkg grad y"); ax[3].legend()
ax[4].plot(q["t"], q["bkg"], ".", ms=1); ax[4].set_ylabel("QLP bkg")
for a in ax: a.axvline(tc, color="m"); a.axvspan(tc - 0.1, tc + 0.1, color="m", alpha=0.2)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "diag", "s87_overview.png"), dpi=70)
m = np.abs(t - tc) < 1.0
for lab, mm in (("window +-1 d", m), ("rest of sector", ~m)):
    print(lab, "bkg median %.1f (p5 %.1f p95 %.1f)" % (np.median(o["bkg0"][mm]), *np.percentile(o["bkg0"][mm], [5, 95])),
          "centroid rms x %.4f y %.4f px" % (np.std(o["cenx"][mm]), np.std(o["ceny"][mm])),
          "p2p rms ap5 %.0f ppm" % (1e6 * np.std(np.diff(o["lc_ap5"][mm])) / np.sqrt(2) / np.median(o["lc_ap5"])))
for sec in (66, 90, 93, 87):
    oo = load_own(sec)
    print(sec, "bkg median %.1f" % np.median(oo["bkg0"]), "p2p rms ap3 %.0f ap5 %.0f ppm" % tuple(1e6 * np.std(np.diff(oo["lc_" + a][oo["q"] == 0])) / np.sqrt(2) / np.median(oo["lc_" + a]) for a in ("ap3", "ap5")),
          "centroid rms %.4f %.4f" % (np.nanstd(oo["cenx"][oo["q"] == 0]), np.nanstd(oo["ceny"][oo["q"] == 0])))

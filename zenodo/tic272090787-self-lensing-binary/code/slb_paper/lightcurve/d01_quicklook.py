"""Diagnostic quick-look (not a paper figure): every epoch, every product, binned to 30 min, with the fixed-shape fit."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from slb_common import *
import slb_data as D, slb_fit as F

ep = pd.read_csv(os.path.join(HERE, "epoch_products.csv"))
ev = F.event_list()
for kind in ("pulse", "occ"):
    evs = [e for e in ev if e[0] == kind]
    fig, axs = plt.subplots(len(evs), 1, figsize=(11, 2.6 * len(evs)))
    for ax, (k, epn, sec, tc) in zip(axs, evs):
        off = 0
        for prod in D.PRODUCTS:
            s = D.series(sec, prod)
            if s is None: continue
            g = s["good"] if s["usable"] else np.isfinite(s["f"])
            t, f = s["t"][g], s["f"][g]
            m = np.abs(t - tc) < 1.0
            if m.sum() < 10: continue
            tm = np.zeros(len(t)); tm[m] = (F.pulse_template if kind == "pulse" else F.occ_template)(t[m], tc, s["exp_d"])
            row = ep[(ep.kind == kind) & (ep.epoch == epn) & (ep["product"] == prod) & (ep.usable)]
            order = int(row.order.iloc[0]) if len(row) else 2
            r = F.local_fit(t, f, tc, tm, -1, 1, order, sign=1 if kind == "pulse" else -1)
            if r is None: continue
            base = F.poly_design(t[m] - tc, order) @ r["coef"][:-1]
            y = (f[m] - base) * 1e6
            nb = max(1, int(round(1800 / (s["exp_d"] * 86400))))
            tt = t[m] - tc
            if nb > 1:
                n = len(tt) // nb
                tb = tt[:n * nb].reshape(n, nb).mean(1); yb = y[:n * nb].reshape(n, nb).mean(1)
            else:
                tb, yb = tt, y
            ax.plot(tb * 24, yb + off, ".", ms=3, label=f"{prod} {1e6*r['A']:.0f}" + ("" if s["usable"] else " (FLAGGED)"))
            xx = np.linspace(-1, 1, 800)
            mod = (F.pulse_template if kind == "pulse" else F.occ_template)(tc + xx, tc, 0.0) * r["A"] * 1e6 * (1 if kind == "pulse" else -1)
            ax.plot(xx * 24, mod + off, "k-", lw=0.6)
            off -= 2500
        ax.set_xlim(-24, 24); ax.legend(fontsize=6, ncol=8, loc="upper center"); ax.set_ylabel(f"{kind} {epn} S{sec}")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "diag", f"quicklook_{kind}.png"), dpi=70); plt.close(fig)

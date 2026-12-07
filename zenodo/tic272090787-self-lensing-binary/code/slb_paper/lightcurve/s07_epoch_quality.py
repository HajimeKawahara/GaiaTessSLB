"""Objective data-quality metrics per epoch, and a dedicated analysis of the occultation epoch n = 27.5 (sector 87).
(1) For every epoch: fraction of in-event cadences flagged by QLP (bit 2^30) and by the SPOC FFI quality word, own
    background level during the event relative to the sector median, background change across the event, centroid shift.
    Rule for the main sample: an epoch is excluded when more than half of its in-event cadences carry the QLP quality flag.
(2) Sector 87: the predicted occultation falls on the peak of a scattered-light episode (background ~6x nominal).  The depth
    statistic (window +-0.5 d, order by BIC) is evaluated (i) at the event, (ii) at event-free trial centres inside the two
    high-background intervals of that sector, (iii) at trial centres in the low-background part; and a 480 ppm occultation is
    injected at the high-background trial centres and recovered.
Output: epoch_quality.csv, s87_epoch.json, diag/s87_event.png
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from slb_common import *
import slb_data as D, slb_fit as F, slb_model as M

chord = F.NOM["chord_h"] / 24
rows = []
for kind, epn, sec, tc in F.event_list():
    o = load_own(sec); q = load_qlp(sec)
    so = D.series(sec, "own_ap5")
    t = so["t"]
    inev = np.abs(t - tc) < chord / 2
    win = np.abs(t - tc) < 1.0
    row = dict(kind=kind, epoch=epn, sector=sec, n_in_event=int(inev.sum()),
               frac_spoc_flag_in_event=float((o["q"][inev] != 0).mean()) if inev.sum() else np.nan,
               bkg_event=float(np.median(o["bkg0"][inev])) if inev.sum() else np.nan, bkg_sector_median=float(np.median(o["bkg0"])),
               bkg_change_event=float(np.ptp(o["bkg0"][inev])) if inev.sum() else np.nan,
               centroid_shift_px=float(np.hypot(np.median(o["cenx"][inev]) - np.median(o["cenx"][win & ~inev]),
                                                np.median(o["ceny"][inev]) - np.median(o["ceny"][win & ~inev]))) if inev.sum() else np.nan,
               data_end_after_event_h=float((np.nanmax(t[win]) - tc) * 24), data_start_before_event_h=float((tc - np.nanmin(t[win])) * 24))
    row["bkg_ratio"] = row["bkg_event"] / row["bkg_sector_median"]
    if q is not None:
        tq = q["t"] + D.QLP_SHIFT_D
        iq = np.abs(tq - tc) < chord / 2
        row["frac_qlp_flag_in_event"] = float((q["q"][iq] != 0).mean()) if iq.sum() else np.nan
        row["n_qlp_in_event"] = int(iq.sum())
    row["main_sample"] = not (row.get("frac_qlp_flag_in_event", 0) > 0.5)
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "epoch_quality.csv"), index=False, float_format="%.5g")
pd.set_option("display.width", 250)
print(df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

# ---------------- sector 87
sec, epn = 87, 27.5
tc = T0_INI + epn * P_INI + F.NOM["occ_off_d"]
o = load_own(sec)
res = {}
W = 0.5
fig, axs = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
for ap, ax in zip(("ap3", "ap5", "ap7"), axs):
    s = D.series(sec, "own_" + ap, qlp_mask=False)          # QLP flags every cadence of this window
    g = s["good"]; t, f = s["t"][g], s["f"][g]; bkg = o["bkg0"][g]
    hib = bkg > 3 * np.median(o["bkg0"])
    def stat(tcen, ff):
        m = np.abs(t - tcen) < W + 0.02
        tm = np.zeros(len(t)); tm[m] = F.occ_template(t[m], tcen, s["exp_d"])
        return F.best_order_fit(t, ff, tcen, tm, -W, W, sign=-1.0)
    r_ev = stat(tc, f)
    trials = np.arange(t.min() + W, t.max() - W, 0.05)
    hi_null, lo_null, hi_inj = [], [], []
    for c in trials:
        if abs(c - tc) < 0.45:
            continue
        m = np.abs(t - c) < W
        if m.sum() < 0.9 * 2 * W / s["exp_d"]:
            continue
        frac_hi = hib[m].mean()
        r = stat(c, f)
        if r is None:
            continue
        if frac_hi > 0.95:
            hi_null.append((c, r["A"], r["eA"]))
            inj = f + M.occ_model(t, c, F.NOM["tau_d"], F.NOM["b"], 480e-6, F.NOM["rwd"], s["exp_d"])
            ri = stat(c, inj)
            hi_inj.append((c, ri["A"], ri["eA"]))
        elif frac_hi < 0.01:
            lo_null.append((c, r["A"], r["eA"]))
    hi_null, lo_null, hi_inj = map(np.array, (hi_null, lo_null, hi_inj))
    res[ap] = dict(depth_event_ppm=1e6 * r_ev["A"], white_err_ppm=1e6 * r_ev["eA"], order=r_ev["order"],
                   n_trials_high_bkg=len(hi_null), null_high_bkg_mean_ppm=1e6 * float(hi_null[:, 1].mean()), null_high_bkg_std_ppm=1e6 * float(hi_null[:, 1].std()),
                   null_high_bkg_min_ppm=1e6 * float(hi_null[:, 1].min()), null_high_bkg_max_ppm=1e6 * float(hi_null[:, 1].max()),
                   n_trials_low_bkg=len(lo_null), null_low_bkg_std_ppm=1e6 * float(lo_null[:, 1].std()),
                   inj480_recovered_mean_ppm=1e6 * float(hi_inj[:, 1].mean()), inj480_recovered_std_ppm=1e6 * float(hi_inj[:, 1].std()),
                   frac_inj_below_event=float((hi_inj[:, 1] <= r_ev["A"]).mean()),
                   independent_high_bkg_windows=float(len(hi_null) * 0.05 / (2 * W)))
    print(f"S87 {ap}: depth at the event {1e6*r_ev['A']:.0f} +- {1e6*r_ev['eA']:.0f} (white, order {r_ev['order']});"
          f" high-background null: {len(hi_null)} trials, mean {1e6*hi_null[:,1].mean():+.0f}, std {1e6*hi_null[:,1].std():.0f}, range {1e6*hi_null[:,1].min():+.0f}..{1e6*hi_null[:,1].max():+.0f};"
          f" low-background null std {1e6*lo_null[:,1].std():.0f} ({len(lo_null)} trials); injected 480 ppm recovered as {1e6*hi_inj[:,1].mean():.0f} +- {1e6*hi_inj[:,1].std():.0f};"
          f" fraction of injected trials at or below the observed depth: {(hi_inj[:,1] <= r_ev['A']).mean():.2f}")
    m = np.abs(t - tc) < 1.2
    nb = 9
    tt = t[m]; yy = f[m]; n = len(tt) // nb
    ax.plot((tt[:n * nb].reshape(n, nb).mean(1) - tc) * 24, (yy[:n * nb].reshape(n, nb).mean(1) - np.median(yy)) * 1e6, ".", ms=3)
    ax.axvspan(-chord * 12, chord * 12, color="0.85"); ax.set_ylabel(f"{ap} (ppm, 30-min bins)")
m = np.abs(o["t"] - tc) < 1.2
axs[3].plot((o["t"][m] - tc) * 24, o["bkg0"][m], ".", ms=2); axs[3].set_ylabel("background (e/s/px)"); axs[3].set_xlabel("hours from predicted occultation")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "diag", "s87_event.png"), dpi=80)
res["tc_pred_btjd"] = tc
res["bkg_event"] = float(df[(df.sector == 87)].bkg_event.iloc[0]); res["bkg_sector_median"] = float(df[(df.sector == 87)].bkg_sector_median.iloc[0])
json.dump(res, open(os.path.join(HERE, "s87_epoch.json"), "w"), indent=1)

"""Part 2 - the sector-11 occultation epoch (n = 1.5): is the depth sensitive to the baseline?
Depth at the MAP time with the MAP shape for baseline orders 0-4 (and the BIC choice, and the order chosen with the event
masked), window half-widths 0.5, 0.75, 1.0 d, every product on disk, with the QLP flags applied (rule of the paper; the window
is then cut 0.19 d before the event) and with the pipeline quality word alone (window symmetric about the event).
Errors: white-noise error x beta (epoch_products.csv), and for the primary product the scatter of the same statistic (same
window geometry and order) at event-free positions of sector 11.
Output: t2_s11.json, t2_s11_grid.csv
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_common import *
import pandas as pd

SEC, EPN = 11, 1.5
TC = t_pred("occ", EPN)
WINS = (0.5, 0.75, 1.0)
ORDERS = (0, 1, 2, 3, 4)
out = dict(tc_map_btjd=TC)
allc = F.all_event_centres()

# ---- what the QLP flags remove before the event
q = C.load_qlp(SEC); tq = q["t"] + D.QLP_SHIFT_D; ok = np.isfinite(tq)
fl = ok & (q["q"] != 0)
tf = tq[fl]
# flagged stretch that ends just before the event
before = tf[tf < TC]
last = before.max()
i = len(before) - 1
while i > 0 and before[i] - before[i - 1] < 0.03:
    i -= 1
first = before[i]
orb = q["orbit"][ok & (np.abs(tq - TC) < 0.3)][0]
t_orb0 = tq[ok & (q["orbit"] == orb)].min()
s2 = D.series(SEC, "s2_sap", qlp_mask=False); S = C.load_spoc_2min(SEC)
g2 = s2["good"]; t2 = s2["t"]
A_ = g2 & (t2 > first) & (t2 < last + 0.01); B_ = g2 & (t2 > last + 0.02) & (t2 < TC + 1.0) & (np.abs(t2 - TC) > 0.12)
def rms_detr(m):
    tt, ff = t2[m], s2["f"][m]
    r = ff - np.polyval(np.polyfit(tt - tt.mean(), ff, 3), tt - tt.mean())
    return float(1e6 * np.std(r))
info = dict(qlp_flag_values=sorted(set(int(v) for v in q["q"][fl & (np.abs(tq - TC) < 1.5)])), flagged_stretch_start_h=float((first - TC) * 24), flagged_stretch_end_h=float((last - TC) * 24),
            flagged_stretch_length_d=float(last - first), orbit_start_before_event_d=float(TC - t_orb0),
            spoc2min_quality_word_nonzero_in_stretch=int(((S["q"] != 0) & (S["t"] > first) & (S["t"] < last)).sum()), n_2min_cadences_in_stretch=int(A_.sum()),
            rms_2min_ppm_in_stretch=rms_detr(A_), rms_2min_ppm_after=rms_detr(B_),
            bkg_in_stretch=float(np.nanmedian(S["bkg"][A_])), bkg_after=float(np.nanmedian(S["bkg"][B_])),
            centroid_shift_px=[float(np.nanmedian(S["cx"][A_]) - np.nanmedian(S["cx"][B_])), float(np.nanmedian(S["cy"][A_]) - np.nanmedian(S["cy"][B_]))],
            centroid_rms_px_in_stretch=[float(np.nanstd(S["cx"][A_])), float(np.nanstd(S["cy"][A_]))], centroid_rms_px_after=[float(np.nanstd(S["cx"][B_])), float(np.nanstd(S["cy"][B_]))])
out["qlp_flagged_stretch_before_event"] = info
print(f"sector 11: MAP mid-occultation BTJD {TC:.5f}.  The orbit started {info['orbit_start_before_event_d']:.2f} d before the event.")
print(f"  QLP flags (values {info['qlp_flag_values']}) a stretch from {info['flagged_stretch_start_h']:.1f} h to {info['flagged_stretch_end_h']:.1f} h relative to mid-event ({info['flagged_stretch_length_d']:.2f} d long);")
print(f"  SPOC 2-min quality word non-zero in that stretch: {info['spoc2min_quality_word_nonzero_in_stretch']} of {info['n_2min_cadences_in_stretch']} cadences;"
      f" 2-min rms (cubic removed) {info['rms_2min_ppm_in_stretch']:.0f} ppm in the stretch vs {info['rms_2min_ppm_after']:.0f} ppm after it; background {info['bkg_in_stretch']:.0f} vs {info['bkg_after']:.0f} e/s;"
      f" centroid shift ({info['centroid_shift_px'][0]:+.4f}, {info['centroid_shift_px'][1]:+.4f}) px, centroid rms {info['centroid_rms_px_in_stretch']} vs {info['centroid_rms_px_after']}")

ep = J.epoch_table()
rows = []
nullstore = {}
for prod in ("s2_sap", "s2_pdc", "spoc_sap", "spoc_pdc", "qlp", "own_ap3", "own_ap5", "own_ap7"):
    for mask in (True, False):
        if prod == "qlp" and not mask:
            continue
        s = D.series(SEC, prod, qlp_mask=mask)
        if s is None or not s["usable"]:
            continue
        g = s["good"]; t, f = s["t"][g], s["f"][g]
        beta = J.beta_of("occ", EPN, prod)
        for W in WINS:
            lo, hi = F.segment_limits(t, TC, W)
            fits = {o: stat("occ", t, f, TC, s["exp_d"], lo, hi, fixed=o) for o in ORDERS}
            valid = {o: r for o, r in fits.items() if r is not None}
            bic_o = min(valid, key=lambda o: valid[o]["bic"])
            mo = masked_order(t, f, TC, lo, hi)
            # empirical null for the primary product only
            nul = {}
            if prod == "s2_sap":
                acc = {o: [] for o in list(ORDERS) + ["bic", "masked"]}
                for c in np.arange(t.min() - lo, t.max() - hi + 1e-9, 0.25):
                    if np.min(np.abs(allc - c)) < 0.5 or not F.coverage_ok(t, c, lo, hi, CHORD):
                        continue
                    rr = {o: stat("occ", t, f, c, s["exp_d"], lo, hi, fixed=o) for o in ORDERS}
                    if any(v is None for v in rr.values()):
                        continue
                    for o in ORDERS:
                        acc[o].append(rr[o]["A"])
                    acc["bic"].append(rr[min(rr, key=lambda o: rr[o]["bic"])]["A"])
                    acc["masked"].append(rr[masked_order(t, f, c, lo, hi)]["A"])
                nul = {k: np.array(v) for k, v in acc.items()}
            for o in list(ORDERS) + ["bic", "masked"]:
                oo = bic_o if o == "bic" else (mo if o == "masked" else o)
                r = fits[oo]
                if r is None:
                    continue
                rows.append(dict(product=prod, qlp_mask=mask, window_d=W, lo=lo, hi=hi, order=str(o), order_used=oo, depth_ppm=1e6 * r["A"], white_err_ppm=1e6 * r["eA"], beta=beta,
                                 err_ppm=1e6 * r["eA"] * beta, dbic=float(r["bic"] - valid[bic_o]["bic"]), n=r["n"], rms_ppm=1e6 * r["rms"],
                                 n_null=int(len(nul[o])) if len(nul) else 0, null_std_ppm=1e6 * float(np.std(nul[o])) if len(nul) and len(nul[o]) > 3 else np.nan,
                                 null_mean_ppm=1e6 * float(np.mean(nul[o])) if len(nul) and len(nul[o]) > 3 else np.nan))
G = pd.DataFrame(rows)
G.to_csv(os.path.join(HERE, "t2_s11_grid.csv"), index=False, float_format="%.5g")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 600)
print("\nSPOC 2-min SAP (primary product):")
print(G[G["product"] == "s2_sap"][["qlp_mask", "window_d", "lo", "hi", "order", "order_used", "depth_ppm", "white_err_ppm", "err_ppm", "dbic", "n_null", "null_mean_ppm", "null_std_ppm"]].to_string(index=False, float_format=lambda v: f"{v:.1f}" if abs(v) > 2 else f"{v:.3f}"))
print("\nall products, compact (depth in ppm for orders 0-4 | BIC order: depth +- white x beta | order with the event masked: depth):")
summ = []
for (prod, mask, W), g in G.groupby(["product", "qlp_mask", "window_d"], sort=False):
    d = {r.order: r for r in g.itertuples()}
    line = dict(product=prod, qlp_mask=bool(mask), window_d=W, lo=float(g.lo.iloc[0]), hi=float(g.hi.iloc[0]), depth_by_order_ppm=[float(d[str(o)].depth_ppm) if str(o) in d else None for o in ORDERS],
                dbic_by_order=[float(d[str(o)].dbic) if str(o) in d else None for o in ORDERS],
                bic_order=int(d["bic"].order_used), depth_bic_ppm=float(d["bic"].depth_ppm), err_bic_ppm=float(d["bic"].err_ppm), masked_order=int(d["masked"].order_used), depth_masked_ppm=float(d["masked"].depth_ppm))
    summ.append(line)
    print(f"  {prod:8s} QLP mask {'on ' if mask else 'off'} W {W:.2f} ({line['lo']:+.2f}..{line['hi']:+.2f}): " + " ".join(f"{x:6.0f}" if x is not None else "   n/a" for x in line["depth_by_order_ppm"])
          + f" | o{line['bic_order']}: {line['depth_bic_ppm']:5.0f} +- {line['err_bic_ppm']:3.0f} | o{line['masked_order']}: {line['depth_masked_ppm']:5.0f}"
          + "   dBIC " + " ".join(f"{x:5.1f}" if x is not None else "  n/a" for x in line["dbic_by_order"]))
out["compact"] = summ

# ---- ranges
def rng_(sel, label, min_order=1):
    """range over orders >= min_order that are not rejected by the data (dBIC < 10)"""
    g = G[sel & G.order.isin([str(o) for o in ORDERS if o >= min_order]) & (G.dbic < 10)]
    r = dict(selection=label, n=int(len(g)), depth_min_ppm=float(g.depth_ppm.min()), depth_max_ppm=float(g.depth_ppm.max()), depth_median_ppm=float(g.depth_ppm.median()),
             depth_std_ppm=float(g.depth_ppm.std()), median_err_ppm=float(g.err_ppm.median()))
    print(f"  range [{label}] (orders with dBIC < 10; n = {r['n']}): {r['depth_min_ppm']:.0f}-{r['depth_max_ppm']:.0f} ppm, median {r['depth_median_ppm']:.0f}, sd {r['depth_std_ppm']:.0f}; median error {r['median_err_ppm']:.0f}")
    return r
print()
prim = G["product"] == "s2_sap"
ranges = [rng_(prim & G.qlp_mask, "SPOC 2-min SAP, QLP mask on (paper rule), windows 0.5-1.0 d"),
          rng_(prim & ~G.qlp_mask, "SPOC 2-min SAP, QLP mask off (symmetric window), windows 0.5-1.0 d"),
          rng_(prim, "SPOC 2-min SAP, both"),
          rng_((G["product"] == "s2_pdc"), "SPOC 2-min PDCSAP, both masks", min_order=0),
          rng_(G["product"].isin(["spoc_sap", "own_ap3", "own_ap5", "own_ap7"]) & G.qlp_mask, "30-min FFI products (TESS-SPOC SAP, own 3x3/5x5/7x7), QLP mask on"),
          rng_(G["product"].isin(["spoc_sap", "own_ap3", "own_ap5", "own_ap7"]) & ~G.qlp_mask, "30-min FFI products, QLP mask off"),
          rng_(G["product"] == "qlp", "QLP"),
          rng_(G["product"].isin(["s2_sap", "spoc_sap", "own_ap3", "own_ap5", "own_ap7", "qlp"]), "all SAP-type products, both masks")]
out["ranges"] = ranges
tab = G[prim & (G.order == "bic")]
adopted = G[prim & G.qlp_mask & (G.window_d == 1.0) & (G.order == "bic")].iloc[0]
out["adopted_configuration"] = dict(depth_ppm=float(adopted.depth_ppm), err_ppm=float(adopted.err_ppm), order=int(adopted.order_used), lo=float(adopted.lo), hi=float(adopted.hi),
                                    null_std_ppm=float(adopted.null_std_ppm), n_null=int(adopted.n_null), tabulated="499 +- 167 (epochs_table.csv)")
print(f"\nadopted configuration (2-min SAP, QLP mask on, +-1 d cut at {adopted.lo:+.2f} d, BIC order {int(adopted.order_used)}): {adopted.depth_ppm:.0f} +- {adopted.err_ppm:.0f} ppm (null scatter {adopted.null_std_ppm:.0f} ppm from {int(adopted.n_null)} trials); epochs_table.csv: 499 +- 167")
out["grid"] = G.to_dict(orient="records")
jdump(out, "t2_s11.json")

# ---- is sector 11 special?  the same baseline test (orders with dBIC < 10, windows 0.5-1.0 d, paper masks) for all six epochs
print("\nbaseline sensitivity of each of the six epochs (primary product, paper masks): depth range over orders 0-4 with dBIC < 10 and windows 0.5, 0.75, 1.0 d")
cmp_rows = []
pm = J.primary_map()
for epn, sec in sorted(C.OCC.items()):
    if sec == 87:
        continue
    prod = pm[("occ", epn)]
    s = D.series(sec, prod); g = s["good"]; t, f = s["t"][g], s["f"][g]
    tc = t_pred("occ", epn); beta = J.beta_of("occ", epn, prod)
    vals, allv, bicv = [], [], []
    for W in WINS:
        lo, hi = F.segment_limits(t, tc, W)
        fits = {o: stat("occ", t, f, tc, s["exp_d"], lo, hi, fixed=o) for o in ORDERS}
        bmin = min(r["bic"] for r in fits.values() if r is not None)
        for o, r in fits.items():
            if r is None:
                continue
            allv.append(1e6 * r["A"])
            if r["bic"] - bmin < 10:
                vals.append(1e6 * r["A"])
            if r["bic"] == bmin:
                bicv.append(1e6 * r["A"])
                if W == 1.0:
                    ad = (1e6 * r["A"], 1e6 * r["eA"] * beta, o, lo)
    row = dict(epoch=epn, sector=sec, product=prod, adopted_depth_ppm=ad[0], adopted_err_ppm=ad[1], adopted_order=ad[2], window_lo=ad[3], n_ok=len(vals), min_ok_ppm=float(min(vals)), max_ok_ppm=float(max(vals)),
               sd_ok_ppm=float(np.std(vals)), half_range_over_err=float(0.5 * (max(vals) - min(vals)) / ad[1]), bic_choice_by_window_ppm=bicv, min_all_ppm=float(min(allv)), max_all_ppm=float(max(allv)))
    cmp_rows.append(row)
    print(f"  S{sec:<3d} n={epn:4.1f} {prod:8s}: adopted {ad[0]:4.0f} +- {ad[1]:3.0f} (order {ad[2]}, window from {ad[3]:+.2f} d); acceptable orders: {row['min_ok_ppm']:4.0f}-{row['max_ok_ppm']:4.0f} (sd {row['sd_ok_ppm']:3.0f}, half-range/error {row['half_range_over_err']:.2f});"
          f" BIC choice at W = 0.5, 0.75, 1.0: " + ", ".join(f"{x:.0f}" for x in bicv) + f"; all orders 0-4: {row['min_all_ppm']:.0f}-{row['max_all_ppm']:.0f}")
out["six_epoch_baseline_comparison"] = cmp_rows
jdump(out, "t2_s11.json")

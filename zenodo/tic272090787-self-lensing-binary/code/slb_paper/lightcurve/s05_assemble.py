"""Assemble every usable product for every pulse and occultation epoch, calibrate the noise empirically and choose the
primary product per epoch.

For each (epoch, product): fixed-shape template + polynomial baseline (order by BIC) in a window of +-1 d restricted to the continuous data
segment around the event (cut at gaps > 0.1 d, 0.1 d of settling dropped; cadences flagged by QLP removed from all products), white-noise error from the residual rms; then the SAME fit at all event-free trial centres of the same sector and
product (step 0.25 d) gives the empirical distribution of the amplitude.  beta = robust sigma of A/eA over the null trials
(>= 1) is the red-noise inflation factor; the per-sector value is averaged in quadrature with the value pooled over all
sectors of the same product (see the code); the calibrated error is eA * beta.
Primary product per epoch: SPOC 2-minute SAP where it exists, own 5x5 FFI photometry elsewhere (rule and reasons in the code).
All amplitudes are dilution corrected (see s04_dilution.py).
Outputs: epoch_products.csv (one row per epoch x product), lc_windows.csv (all windows, long format), assemble.json.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from slb_common import *
import slb_data as D
import slb_fit as F

WIN = 1.0
rows = []
win_rows = []
null_store = {}
centres = F.all_event_centres()
chord = F.NOM["chord_h"] / 24.0

for kind, ep, sec, tc in F.event_list():
    for prod in D.PRODUCTS:
        s = D.series(sec, prod)
        if s is None:
            continue
        qlp_masked = True
        chord_ok = lambda ss: (ss["good"] & (np.abs(ss["t"] - tc) < chord / 2)).sum() * ss["exp_d"] > 0.5 * chord
        if not s["usable"] or not chord_ok(s):
            # every in-event cadence is flagged by QLP (sector 87): the epoch stays OUT of the main sample, but it is measured
            # without the QLP mask so that it can be reported
            s2 = D.series(sec, prod, qlp_mask=False) if prod != "qlp" else None
            if s2 is None or not s2["usable"] or not chord_ok(s2):
                rows.append(dict(kind=kind, epoch=ep, sector=sec, product=prod, usable=False,
                                 note="no unflagged data during the event (" + s["note"] + ")"))
                continue
            s = s2; qlp_masked = False
        t_all, f_all = s["t"], s["f"]
        g = s["good"]
        t, f = t_all[g], f_all[g]
        lo, hi = F.segment_limits(t, tc, WIN)
        tm = np.zeros(len(t))
        mm = np.abs(t - tc) < WIN + 0.02
        tm[mm] = (F.pulse_template if kind == "pulse" else F.occ_template)(t[mm], tc, s["exp_d"])
        sign = +1.0 if kind == "pulse" else -1.0
        r = F.best_order_fit(t, f, tc, tm, lo, hi, sign=sign)
        if r is None:
            continue
        cad = s["exp_d"]
        nin = int(((t > tc - chord / 2) & (t < tc + chord / 2)).sum())
        cov_in = nin * cad / chord
        ns = F.null_scan(t, f, s["exp_d"], kind, centres, lo, hi)
        key = f"{kind}_{sec}_{prod}"
        if len(ns) >= 8:
            zz = ns[:, 1] / ns[:, 2]
            beta = max(1.0, F.robust_sigma(zz)); beta_std = float(np.std(zz))
            semp = F.robust_sigma(ns[:, 1]); nnull = len(ns); bias = float(np.median(ns[:, 1]))
        else:
            beta, beta_std, semp, nnull, bias = np.nan, np.nan, np.nan, len(ns), np.nan
        null_store[key] = ns.tolist()
        rows.append(dict(kind=kind, epoch=ep, sector=sec, product=prod, usable=True, camera=s["camera"], ccd=s["ccd"], cadence_s=round(cad * 86400),
                         share=s["share"], share_known=s["share_known"], qlp_mask_applied=qlp_masked, lo=lo, hi=hi, order=r["order"], n=r["n"], nclip=r["nclip"],
                         cov_in=cov_in, A_ppm=1e6 * r["A"], eA_white_ppm=1e6 * r["eA"], rms_ppm=1e6 * r["rms"],
                         beta=beta, beta_std=beta_std, n_null=nnull, null_sigma_ppm=1e6 * semp if np.isfinite(semp) else np.nan,
                         null_median_ppm=1e6 * bias if np.isfinite(bias) else np.nan,
                         eA_cal_ppm=1e6 * r["eA"] * (beta if np.isfinite(beta) else 1.0), note=s["note"]))
        w = np.isfinite(t_all) & (np.abs(t_all - tc) < 1.5) & np.isfinite(f_all)
        for ti, fi, gi in zip(t_all[w], f_all[w], g[w]):
            win_rows.append((kind, ep, sec, prod, ti, fi, int(gi)))

df = pd.DataFrame(rows)
# ---- red-noise factor.  A sector holds only ~5-12 independent windows, so the per-sector beta is known to ~25-30 %.
# The scatter of the per-sector values about the pooled value of the same product is of that size, so the two are averaged
# in quadrature (per-sector value keeps the information on genuinely bad sectors, the pooled value limits the noise):
#     beta = sqrt( (beta_sector^2 + beta_pooled^2) / 2 ),   both floored at 1.
df["beta_sector"] = df["beta"]
df["beta_pooled"] = np.nan
for prod in df["product"].unique():
    sel = (df["product"] == prod) & df.usable.astype(bool)
    zs = []
    for r in df[sel].itertuples():
        ns = np.array(null_store.get(f"{r.kind}_{r.sector}_{prod}", []))
        if len(ns):
            zs.append(ns[:, 1] / ns[:, 2])
    bp = max(1.0, F.robust_sigma(np.concatenate(zs))) if zs else 1.4
    df.loc[sel, "beta_pooled"] = bp
    bs = df.loc[sel, "beta_sector"].astype(float)
    bs = bs.where(np.isfinite(bs), bp).clip(lower=1.0)
    df.loc[sel, "beta"] = np.sqrt(0.5 * (bs ** 2 + bp ** 2))
    df.loc[sel, "eA_cal_ppm"] = df.loc[sel, "eA_white_ppm"] * df.loc[sel, "beta"]
    print(f"pooled beta {prod:9s}: {bp:.2f} from {sum(len(z) for z in zs)} null trials in {len(zs)} sectors; per-sector range {bs.min():.2f}-{bs.max():.2f}, rms about pooled {np.sqrt(np.mean((bs-bp)**2)):.2f}")

# ---- primary product: a rule fixed before looking at the event amplitudes
#  (1) SPOC 2-minute SAP where it exists (S6, S11, S12): the only data that resolve the limb crossings;
#  (2) otherwise the own 5x5 FFI photometry: the one product available at every epoch, with a modelled dilution, one method
#      and one time base.  Its calibrated errors are within ~10 % of the best product at most epochs (see the table), and the
#      differences between products in beta are within the ~15 % accuracy to which beta is known from 40-90 null trials.
#  QLP is a cross-check only: its flux normalisation is tied to the TIC flux and changed aperture in S94 (s04_dilution.py);
#  PDCSAP is a cross-check only: its beta reaches 2-3 in the 2-minute data.
primary = {}
for (kind, ep), g in df[df.usable.astype(bool)].groupby(["kind", "epoch"]):
    prods = list(g["product"])
    primary[f"{kind}_{ep}"] = "s2_sap" if "s2_sap" in prods else "own_ap5"
df["primary"] = [bool(u) and primary.get(f"{k}_{e}") == p for u, k, e, p in zip(df.usable, df.kind, df.epoch, df["product"])]
df.to_csv(os.path.join(HERE, "epoch_products.csv"), index=False, float_format="%.6g")
pd.DataFrame(win_rows, columns=["kind", "epoch", "sector", "product", "btjd", "flux", "good"]).to_csv(
    os.path.join(HERE, "lc_windows.csv"), index=False, float_format="%.9g")
json.dump(dict(primary=primary, window_d=WIN, nominal=F.NOM, nulls=null_store), open(os.path.join(HERE, "assemble.json"), "w"))

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
cols = ["kind", "epoch", "sector", "product", "cadence_s", "share", "qlp_mask_applied", "lo", "hi", "order", "n", "cov_in", "A_ppm", "eA_white_ppm", "beta_sector", "beta_pooled", "beta", "n_null",
        "null_sigma_ppm", "eA_cal_ppm", "primary"]
print(df[df.usable.astype(bool)][cols].to_string(index=False, float_format=lambda v: f"{v:.3g}" if abs(v) < 10 else f"{v:.0f}"))
print("\nunusable:"); print(df[~df.usable.astype(bool)][["kind", "epoch", "sector", "product", "note"]].to_string(index=False))
print("\nprimary:", primary)

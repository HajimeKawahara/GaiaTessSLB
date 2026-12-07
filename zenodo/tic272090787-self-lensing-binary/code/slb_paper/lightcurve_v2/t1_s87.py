"""Part 1 - the sector-87 occultation epoch (n = 27.5; all in-event cadences flagged by QLP; not in the main sample).
A  reproduce the two numbers in the project files (15 +- 182 ppm, s10_epochs.py; 394 ppm, s07_epoch_quality.py) and change one
   ingredient at a time to find which one makes the difference.
B  depth at the predicted time (MAP ephemeris and MAP shape of the six-epoch joint fit) for window half-widths 0.5, 0.75, 1.0 d,
   baseline orders 0-4 (and the BIC choice) and apertures 3x3, 5x5, 7x7, each with an empirical error: the same statistic at
   event-free trial centres of sector 87 whose window lies at comparable (high) background; in addition the same statistic at
   high-background positions of all other sectors with own photometry (pooled, 5x5 only).
C  joint depth (MAP refit of the 17 main epochs + sector 87) for the reasonable choices.
Output: t1_s87.json, t1_s87_grid.csv, t1_s87.log.txt (stdout)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_common import *
import pandas as pd

SEC, EPN = 87, 27.5
TC = t_pred("occ", EPN)
TC_NOM = C.T0_INI + EPN * C.P_INI + F.NOM["occ_off_d"]
WINS = (0.5, 0.75, 1.0)
ORDERS = (0, 1, 2, 3, 4)
STEP = 0.05
out = dict(tc_map_btjd=TC, tc_nominal_btjd=TC_NOM)


def load(sec, ap, qlp_mask=False):
    o = C.load_own(sec)
    s = D.series(sec, "own_" + ap, qlp_mask=qlp_mask)
    g = s["good"]
    return s["t"][g], s["f"][g], o["bkg0"][g], s["exp_d"], float(np.median(o["bkg0"]))


def all_orders(t, f, tc, exp_d, lo, hi, tmpl="map"):
    """dict order -> fit, plus 'bic' -> the BIC choice (identical to F.best_order_fit)"""
    m = (t > tc + lo - 0.02) & (t < tc + hi + 0.02)
    tm = np.zeros(len(t))
    tm[m] = shape("occ", t[m], tc, exp_d) if tmpl == "map" else F.occ_template(t[m], tc, exp_d)
    res = {}; best = None
    for o in ORDERS:
        r = F.local_fit(t, f, tc, tm, lo, hi, o, sign=-1.0)
        res[o] = r
        if r is not None and (best is None or r["bic"] < best["bic"] - 1e-9):
            best = r
    res["bic"] = best
    return res


# ------------------------------------------------------------------------------------------------ A: the two numbers
t, f, bkg, exp_d, bmed = load(SEC, "ap5")
gaps = [(float(a - TC), float(b - TC)) for a, b in zip(t[:-1], t[1:]) if b - a > 0.05 and abs(a - TC) < 2.5]
print(f"sector 87: predicted mid-occultation BTJD {TC:.5f} (MAP), {TC_NOM:.5f} (provisional ephemeris + 35 min, used by s05/s07): difference {(TC_NOM-TC)*1440:.1f} min")
print(f"  data gaps (> 0.05 d) within 2.5 d of the event, days from the event: {[(round(a,3), round(b,3)) for a,b in gaps]}")
inev = np.abs(t - TC) < CHORD / 2
print(f"  background in event {np.median(bkg[inev]):.0f} e/s/px = {np.median(bkg[inev])/bmed:.1f} x sector median; within +-1 d: {bkg[np.abs(t-TC)<1].min()/bmed:.1f}-{bkg[np.abs(t-TC)<1].max()/bmed:.1f} x median")
A = {}
# (i) s10_epochs.py: J.build (window +-1 d, nominal template for the order choice and clipping), then MAP shape at the MAP time
e87 = [e for e in J.build(exclude=[]) if (e.kind, e.epoch) == ("occ", EPN)][0]
tm = -shape("occ", e87.t, TC, e87.exp_d)
tp = tm - e87.Q @ (e87.Q.T @ tm); yp = e87.y - e87.Q @ (e87.Q.T @ e87.y)
A_s10 = float(tp @ yp / (tp @ tp)); eA_s10 = float(e87.sig / np.sqrt(tp @ tp))
A["s10_reproduced"] = dict(depth_ppm=1e6 * A_s10, err_ppm=1e6 * eA_s10, window=(e87.lo, e87.hi), order=e87.order, beta=e87.beta, n=e87.n,
                           note="s10_epochs.py: +-1 d window, order 2 (BIC), MAP shape at MAP time, error = white x beta")
print(f"A(i)  s10 reproduced: {1e6*A_s10:.1f} +- {1e6*eA_s10:.1f} ppm  (window {e87.lo:+.2f}..{e87.hi:+.2f} d, order {e87.order}, beta {e87.beta:.3f}); file: 15.2 +- 182.0")
# (ii) s07_epoch_quality.py: +-0.5 d, nominal template at the nominal time, BIC
r = all_orders(t, f, TC_NOM, exp_d, -0.5, 0.5, tmpl="nom")["bic"]
A["s07_reproduced"] = dict(depth_ppm=1e6 * r["A"], white_err_ppm=1e6 * r["eA"], order=r["order"], note="s07_epoch_quality.py: +-0.5 d, order by BIC, nominal template at nominal time")
print(f"A(ii) s07 reproduced: {1e6*r['A']:.1f} ppm (white error {1e6*r['eA']:.0f}, order {r['order']}); file: 394.5")
# one ingredient at a time, starting from the s10 configuration
steps = []
for label, W, tmpl, tc in (("s10 configuration: +-1.0 d, MAP shape, MAP time", 1.0, "map", TC),
                           ("template -> nominal (s05/s07 shape)", 1.0, "nom", TC),
                           ("time -> nominal (+1.7 min)", 1.0, "nom", TC_NOM),
                           ("window -> +-0.5 d  [= s07 configuration]", 0.5, "nom", TC_NOM),
                           ("s10 configuration with ONLY the window changed to +-0.5 d", 0.5, "map", TC),
                           ("s10 configuration with ONLY the window changed to +-0.75 d", 0.75, "map", TC)):
    rr = all_orders(t, f, tc, exp_d, -W, W, tmpl=tmpl)
    steps.append(dict(step=label, window=W, template=tmpl, tc=tc, depth_order2_ppm=1e6 * rr[2]["A"], depth_bic_ppm=1e6 * rr["bic"]["A"], bic_order=rr["bic"]["order"],
                      depth_by_order_ppm=[1e6 * rr[o]["A"] for o in ORDERS], bic_by_order=[rr[o]["bic"] for o in ORDERS], rms_by_order_ppm=[1e6 * rr[o]["rms"] for o in ORDERS]))
    print(f"   {label:62s}: order 2 {1e6*rr[2]['A']:7.1f} ppm; BIC -> order {rr['bic']['order']}: {1e6*rr['bic']['A']:7.1f};  orders 0-4: " + " ".join(f"{1e6*rr[o]['A']:6.0f}" for o in ORDERS)
          + "   dBIC: " + " ".join(f"{rr[o]['bic']-rr['bic']['bic']:5.1f}" for o in ORDERS))
A["one_at_a_time"] = steps
# depth as a function of the window half-width (MAP shape, MAP time), and of each side separately
scan = []
for W in np.arange(0.40, 1.2001, 0.05):
    rr = all_orders(t, f, TC, exp_d, -W, W)
    scan.append(dict(W=float(W), bic_order=rr["bic"]["order"], depth_bic_ppm=1e6 * rr["bic"]["A"], **{f"depth_o{o}_ppm": 1e6 * rr[o]["A"] for o in ORDERS},
                     **{f"dbic_o{o}": rr[o]["bic"] - rr["bic"]["bic"] for o in ORDERS}))
A["window_scan"] = scan
print("   depth vs window half-width W (MAP shape and time), 5x5:   W: order-2 depth / BIC order: depth / orders 3, 4")
for s_ in scan:
    print(f"      W {s_['W']:.2f}: o2 {s_['depth_o2_ppm']:7.1f}   BIC o{s_['bic_order']} {s_['depth_bic_ppm']:7.1f}   o3 {s_['depth_o3_ppm']:7.1f}  o4 {s_['depth_o4_ppm']:7.1f}   dBIC(o2,o3,o4) {s_['dbic_o2']:.1f} {s_['dbic_o3']:.1f} {s_['dbic_o4']:.1f}")
sides = []
for lo, hi in ((-1.0, 1.0), (-1.0, 0.5), (-0.5, 1.0), (-0.75, 0.5), (-0.5, 0.75), (-0.5, 0.5)):
    rr = all_orders(t, f, TC, exp_d, lo, hi)
    sides.append(dict(lo=lo, hi=hi, depth_o2_ppm=1e6 * rr[2]["A"], depth_bic_ppm=1e6 * rr["bic"]["A"], bic_order=rr["bic"]["order"], depth_o3_ppm=1e6 * rr[3]["A"], depth_o4_ppm=1e6 * rr[4]["A"]))
    print(f"      window {lo:+.2f}..{hi:+.2f}: o2 {1e6*rr[2]['A']:7.1f}  o3 {1e6*rr[3]['A']:7.1f}  o4 {1e6*rr[4]['A']:7.1f}  BIC o{rr['bic']['order']} {1e6*rr['bic']['A']:7.1f}")
A["one_sided_windows"] = sides
# how well does a quadratic follow the baseline in the +-1 d window?  residuals of the order-2 fit (template included), binned
rr = all_orders(t, f, TC, exp_d, -1.0, 1.0)
x2, r2 = rr[2]["x"], rr[2]["resid"]
edges = np.arange(-1.0, 1.0001, 0.25)
binned = [float(1e6 * np.mean(r2[(x2 >= a) & (x2 < b)])) for a, b in zip(edges[:-1], edges[1:])]
ebin = [float(1e6 * np.std(r2[(x2 >= a) & (x2 < b)]) / np.sqrt(((x2 >= a) & (x2 < b)).sum())) for a, b in zip(edges[:-1], edges[1:])]
A["order2_pm1d_residuals_binned_0p25d_ppm"] = dict(edges=edges.tolist(), mean=binned, err=ebin)
print("   residuals of the order-2 fit in +-1 d, 0.25-d bins (ppm): " + " ".join(f"{b:+.0f}+-{e:.0f}" for b, e in zip(binned, ebin)))
x4, r4 = rr[4]["x"], rr[4]["resid"]
binned4 = [float(1e6 * np.mean(r4[(x4 >= a) & (x4 < b)])) for a, b in zip(edges[:-1], edges[1:])]
print("   residuals of the order-4 fit in +-1 d, 0.25-d bins (ppm): " + " ".join(f"{b:+.0f}" for b in binned4))
A["order4_pm1d_residuals_binned_0p25d_ppm"] = binned4
# background as an additional linear regressor (diagnostic)
dec = []
for W in WINS:
    m = (t > TC - W) & (t < TC + W)
    x = t[m] - TC; tmv = -shape("occ", t[m], TC, exp_d)
    for o in (1, 2, 3):
        X = np.column_stack([F.poly_design(x, o), (bkg[m] - bkg[m].mean()) / bmed, tmv])
        co, *_ = np.linalg.lstsq(X, f[m], rcond=None)
        res = f[m] - X @ co; s2 = np.sum(res ** 2) / (m.sum() - X.shape[1]); cov = np.linalg.inv(X.T @ X) * s2
        dec.append(dict(W=W, order=o, depth_ppm=1e6 * co[-1], white_err_ppm=1e6 * np.sqrt(cov[-1, -1]), bkg_coef_ppm_per_median=1e6 * co[-2]))
        print(f"   with the background as a regressor: W {W:.2f} order {o}: depth {1e6*co[-1]:7.1f} +- {1e6*np.sqrt(cov[-1,-1]):.0f} (white), background coefficient {1e6*co[-2]:+.0f} ppm per sector-median background")
A["background_regressor"] = dec
out["A_two_numbers"] = A

# ------------------------------------------------------------------------------------------------ B: grid + empirical errors
def bkg_fit(t, f, bkg, bmed, tc, exp_d, W, order):
    """polynomial(order) + linear term in the background + MAP template; no clipping; returns (depth, white error)"""
    m = (t > tc - W) & (t < tc + W)
    x = t[m] - tc; tmv = -shape("occ", t[m], tc, exp_d)
    X = np.column_stack([F.poly_design(x, order), (bkg[m] - bkg[m].mean()) / bmed, tmv])
    co, *_ = np.linalg.lstsq(X, f[m], rcond=None)
    res = f[m] - X @ co; s2 = np.sum(res ** 2) / (m.sum() - X.shape[1])
    return float(co[-1]), float(np.sqrt(np.linalg.inv(X.T @ X)[-1, -1] * s2))


BKG_ORD = {"2+bkg": 2, "3+bkg": 3}


def null_trials(sec, ap, centres_excl, W, qlp_mask=False, need_event=None):
    """the statistic at event-free trial centres; returns rows (c, frac_hi_window, chord_bkg_ratio, {order: A})"""
    t, f, bkg, exp_d, bmed = load(sec, ap, qlp_mask)
    hib = bkg > 3 * bmed
    rows = []
    for c in np.arange(t.min() + W, t.max() - W, STEP):
        if np.min(np.abs(centres_excl - c)) < 0.45:
            continue
        m = np.abs(t - c) < W
        if m.sum() < 0.9 * 2 * W / exp_d or np.max(np.diff(np.r_[c - W, t[m], c + W])) > 0.1:
            continue
        ch = np.abs(t - c) < CHORD / 2
        if ch.sum() < 3:
            continue
        chord_ratio = float(np.median(bkg[ch]) / bmed)
        if chord_ratio < 3.0:
            continue
        rr = all_orders(t, f, c, exp_d, -W, W)
        if any(rr[o] is None for o in ORDERS):
            continue
        rows.append((c, float(hib[m].mean()), chord_ratio, {**{o: rr[o]["A"] for o in ORDERS}, "bic": rr["bic"]["A"], "bic_order": rr["bic"]["order"],
                                                           **{k: bkg_fit(t, f, bkg, bmed, c, exp_d, W, v)[0] for k, v in BKG_ORD.items()}}))
    return rows


grid = []
centres87 = np.array([TC])
for ap in ("ap3", "ap5", "ap7"):
    t, f, bkg, exp_d, bmed = load(SEC, ap)
    for W in WINS:
        ev = all_orders(t, f, TC, exp_d, -W, W)
        nul = null_trials(SEC, ap, centres87, W)
        strict = [r for r in nul if r[1] > 0.95]               # whole window at > 3x the sector-median background (as s07)
        for k, v in BKG_ORD.items():
            a_, e_ = bkg_fit(t, f, bkg, bmed, TC, exp_d, W, v)
            ev[k] = dict(A=a_, eA=e_, bic=np.nan)
        for o in list(ORDERS) + ["bic"] + list(BKG_ORD):
            a_s = np.array([r[3][o] for r in strict]); a_l = np.array([r[3][o] for r in nul])
            span_s = len(strict) * STEP / (2 * W)
            row = dict(aperture=ap, window_d=W, order=str(o), bic_order=ev["bic"]["order"], depth_ppm=1e6 * ev[o]["A"], white_err_ppm=1e6 * ev[o]["eA"],
                       dbic=float(ev[o]["bic"] - ev["bic"]["bic"]),
                       n_null_strict=len(strict), n_indep_strict=span_s,
                       null_mean_strict_ppm=1e6 * float(a_s.mean()) if len(a_s) else np.nan, null_std_strict_ppm=1e6 * float(a_s.std()) if len(a_s) > 2 else np.nan,
                       null_min_strict_ppm=1e6 * float(a_s.min()) if len(a_s) else np.nan, null_max_strict_ppm=1e6 * float(a_s.max()) if len(a_s) else np.nan,
                       n_null_loose=len(nul), n_indep_loose=len(nul) * STEP / (2 * W),
                       null_mean_loose_ppm=1e6 * float(a_l.mean()) if len(a_l) else np.nan, null_std_loose_ppm=1e6 * float(a_l.std()) if len(a_l) > 2 else np.nan,
                       null_rms_about_zero_loose_ppm=1e6 * float(np.sqrt(np.mean(a_l ** 2))) if len(a_l) else np.nan,
                       null_rms_about_zero_strict_ppm=1e6 * float(np.sqrt(np.mean(a_s ** 2))) if len(a_s) else np.nan)
            grid.append(row)
G = pd.DataFrame(grid)
# empirical error adopted per cell: rms about zero of the strict null trials (it includes any bias of the statistic at high
# background); the loose set (only the in-chord background required to be high) is listed for comparison
G["emp_err_ppm"] = G["null_rms_about_zero_strict_ppm"]
G["z_vs_zero"] = G.depth_ppm / G.emp_err_ppm
G["z_vs_513"] = (G.depth_ppm - 513.0) / G.emp_err_ppm
G.to_csv(os.path.join(HERE, "t1_s87_grid.csv"), index=False, float_format="%.5g")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print("\nB  grid: depth at the predicted time; empirical error = rms about zero of the same statistic at event-free centres of sector 87 whose whole window is at > 3x the median background (strict);")
print("   loose = only the in-chord background > 3x median.  n_indep = (number of trials x 0.05 d) / window length")
print(G[["aperture", "window_d", "order", "depth_ppm", "white_err_ppm", "dbic", "n_null_strict", "n_indep_strict", "null_mean_strict_ppm", "null_std_strict_ppm", "emp_err_ppm", "z_vs_zero", "z_vs_513",
         "n_null_loose", "null_mean_loose_ppm", "null_std_loose_ppm", "null_rms_about_zero_loose_ppm"]].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
out["B_grid"] = G.to_dict(orient="records")

# pooled high-background null of the other sectors with own photometry (5x5, QLP mask off, SPOC quality word 0)
allc = F.all_event_centres()
pooled = {W: [] for W in WINS}; per_sector = {}; per_sector_rms = {}
for sec in sorted(set(list(C.PULSE.values()) + list(C.OCC.values()))):
    for W in WINS:
        nul = null_trials(sec, "ap5", allc if sec != SEC else centres87, W)
        strict = [r for r in nul if r[1] > 0.95]
        per_sector.setdefault(str(sec), {})[str(W)] = dict(n_strict=len(strict), n_loose=len(nul))
        if len(strict) > 2:
            per_sector_rms.setdefault(str(sec), {})[str(W)] = {str(o): 1e6 * float(np.sqrt(np.mean(np.array([r[3][o] for r in strict]) ** 2))) for o in (2, 4, "bic", "2+bkg")}
        if sec != SEC:
            pooled[W] += strict
print("\n   high-background null trials per sector (5x5; strict/loose) for W = 0.5, 0.75, 1.0: " + "; ".join(f"S{k}: " + ",".join(f"{v[str(W)]['n_strict']}/{v[str(W)]['n_loose']}" for W in WINS) for k, v in per_sector.items()))
pool_res = []
for W in WINS:
    for o in list(ORDERS) + ["bic"] + list(BKG_ORD):
        a = np.array([r[3][o] for r in pooled[W]])
        if len(a) > 2:
            pool_res.append(dict(window_d=W, order=str(o), n=len(a), n_indep=len(a) * STEP / (2 * W), mean_ppm=1e6 * float(a.mean()), std_ppm=1e6 * float(a.std()),
                                 rms_about_zero_ppm=1e6 * float(np.sqrt(np.mean(a ** 2))), robust_sigma_ppm=1e6 * F.robust_sigma(a)))
out["B_pooled_other_sectors"] = dict(per_sector_counts=per_sector, per_sector_rms_about_zero_ppm=per_sector_rms, stats=pool_res)
if pool_res:
    print("   pooled over the other sectors (strict): " + "; ".join(f"W{r['window_d']} o{r['order']}: n={r['n']} rms {r['rms_about_zero_ppm']:.0f} robust {r['robust_sigma_ppm']:.0f}" for r in pool_res))
    print("   per-sector rms about zero (strict), W: {order: rms}: " + "; ".join(f"S{k}: " + ", ".join(f"W{w} " + "/".join(f"{o}:{x:.0f}" for o, x in v.items()) for w, v in d.items()) for k, d in per_sector_rms.items()))
jdump(out, "t1_s87.json")

# ------------------------------------------------------------------------------------------------ C: joint depth
main = J.build(exclude=MAIN_EXCLUDE)


def best_map(data):
    r1 = map_fit(data); r2 = map_fit(data, th_start=TH_MAP)
    l1 = -J.lnprob(r1[0], data, "aR", (AR0, AR0_SIG), None); l2 = -J.lnprob(r2[0], data, "aR", (AR0, AR0_SIG), None)
    return (r1 if l1 <= l2 else r2), (r1, r2)


(th0, d0, c0), (ra, rb) = best_map(main)
occ6 = [e for e in main if e.kind == "occ"]
# fixed-shape combination of the six epochs (MAP shape and time), for the analytic estimate of the shift
A6, s6 = [], []
for e in occ6:
    tmv = -shape("occ", e.t, t_pred("occ", e.epoch), e.exp_d); tp = tmv - e.Q @ (e.Q.T @ tmv); yp = e.y - e.Q @ (e.Q.T @ e.y)
    A6.append(tp @ yp / (tp @ tp)); s6.append(e.sig / np.sqrt(tp @ tp))
D6, E6, X6 = wmean(A6, s6)
print(f"\nC  main sample: MAP depth {d0['D_ppm']:.1f} ppm (best of two starts: {ra[1]['D_ppm']:.1f} from the s09 start, {rb[1]['D_ppm']:.1f} from the MCMC MAP); fixed-shape weighted mean of the six epochs {1e6*D6:.1f} +- {1e6*E6:.1f} ppm")
C_rows = []
ALL_BUT_87 = [(k, n) for k, n, _, _ in F.event_list() if (k, n) != ("occ", EPN)]
t5g = {ap: load(SEC, ap) for ap in ("ap3", "ap5", "ap7")}
for ap in ("ap5", "ap3", "ap7"):
    for W in WINS:
        for o in (("bic", 2, 4, "2+bkg", "3+bkg") if ap == "ap5" else ("bic", "2+bkg")):
            g = G[(G.aperture == ap) & (G.window_d == W) & (G.order == str(o))].iloc[0]
            e87 = J.build(exclude=ALL_BUT_87, window=W, order=(BKG_ORD[o] if o in BKG_ORD else o), product_map={("occ", EPN): "own_" + ap})[0]
            if o in BKG_ORD:                                         # add the background as a baseline column
                tg, _, bg, _, bm = t5g[ap]
                bcol = bg[np.searchsorted(tg, e87.t)]
                X = np.column_stack([F.poly_design(e87.t - e87.tc_nom, e87.order), (bcol - bcol.mean()) / bm])
                e87.Q, _ = np.linalg.qr(X)
                e87.yp = e87.y - e87.Q @ (e87.Q.T @ e87.y); e87.yp2 = float(e87.yp @ e87.yp); e87.Qe = e87.Q[e87.ie]; e87.ype = e87.yp[e87.ie]
            tmv = -shape("occ", e87.t, TC, e87.exp_d); tp = tmv - e87.Q @ (e87.Q.T @ tmv); yp = e87.y - e87.Q @ (e87.Q.T @ e87.y)
            norm = float(np.sqrt(tp @ tp)); A87 = float(tp @ yp / (tp @ tp))
            for wname in ("beta", "empirical"):
                if wname == "empirical":
                    if not np.isfinite(g.emp_err_ppm):
                        continue
                    e87.sig = 1e-6 * g.emp_err_ppm * norm
                else:
                    e87.sig = e87.sw * e87.beta
                err87 = 1e6 * e87.sig / norm
                (th, d, c2), (r1, r2) = best_map(main + [e87])
                w87 = 1 / err87 ** 2; w6 = 1 / (1e6 * E6) ** 2
                ana = w87 * (1e6 * A87 - 1e6 * D6) / (w6 + w87)
                C_rows.append(dict(aperture=ap, window_d=W, order=str(o), order_used=e87.order, weight=wname, s87_depth_ppm=1e6 * A87, s87_err_ppm=err87,
                                   joint_D_start_s09=r1[1]["D_ppm"], joint_D_start_mcmcmap=r2[1]["D_ppm"],
                                   shift_map_start_s09_ppm=r1[1]["D_ppm"] - ra[1]["D_ppm"], shift_map_start_mcmc_ppm=r2[1]["D_ppm"] - rb[1]["D_ppm"],
                                   shift_fixed_shape_ppm=ana, joint_fixed_shape_D_ppm=1e6 * D6 + ana, joint_fixed_shape_err_ppm=1 / np.sqrt(w6 + w87),
                                   dTeff_K=K_PER_PPM * ana))
CR = pd.DataFrame(C_rows)
print("   joint depth with sector 87 included.  MAP refits of 18 epochs from two starting points; shifts are relative to the 17-epoch MAP from the same start")
print("   (the MAP has two near-degenerate optima 10 ppm apart, see above); 'fixed shape' = inverse-variance combination with the six-epoch value for the MAP shape")
print(CR.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
std = CR[(CR.aperture == "ap5") & (CR.window_d == 1.0) & (CR.order == "bic")]
summ = dict(standard_rule_beta_weight=std[std.weight == "beta"].iloc[0].to_dict(), standard_rule_empirical_weight=std[std.weight == "empirical"].iloc[0].to_dict(),
            shift_fixed_shape_min_ppm=float(CR.shift_fixed_shape_ppm.min()), shift_fixed_shape_max_ppm=float(CR.shift_fixed_shape_ppm.max()),
            shift_map_min_ppm=float(min(CR.shift_map_start_s09_ppm.min(), CR.shift_map_start_mcmc_ppm.min())), shift_map_max_ppm=float(max(CR.shift_map_start_s09_ppm.max(), CR.shift_map_start_mcmc_ppm.max())),
            shift_fixed_shape_empirical_weights_min_ppm=float(CR[CR.weight == "empirical"].shift_fixed_shape_ppm.min()),
            shift_fixed_shape_empirical_weights_max_ppm=float(CR[CR.weight == "empirical"].shift_fixed_shape_ppm.max()),
            shift_fixed_shape_empirical_weights_median_ppm=float(CR[CR.weight == "empirical"].shift_fixed_shape_ppm.median()),
            s87_depth_min_ppm=float(CR.s87_depth_ppm.min()), s87_depth_max_ppm=float(CR.s87_depth_ppm.max()), n_variants=int(len(CR)))
print("   summary:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in summ.items() if not isinstance(v, dict)})
out["C_joint"] = dict(main_map_D_ppm=d0["D_ppm"], main_map_D_start_s09=ra[1]["D_ppm"], main_map_D_start_mcmcmap=rb[1]["D_ppm"], six_epoch_weighted_mean_ppm=1e6 * D6,
                      six_epoch_weighted_err_ppm=1e6 * E6, six_epoch_chi2=X6, variants=CR.to_dict(orient="records"), summary=summ)
gg = G[~G.order.isin(["0", "1"])]
out["B_summary"] = dict(note="orders 0 and 1 excluded (dBIC > 30 everywhere: they do not describe the scattered-light baseline)",
                        depth_min_ppm=float(gg.depth_ppm.min()), depth_max_ppm=float(gg.depth_ppm.max()), emp_err_min_ppm=float(gg.emp_err_ppm.min()), emp_err_max_ppm=float(gg.emp_err_ppm.max()),
                        z_vs_zero_min=float(gg.z_vs_zero.min()), z_vs_zero_max=float(gg.z_vs_zero.max()), z_vs_513_min=float(gg.z_vs_513.min()), z_vs_513_max=float(gg.z_vs_513.max()),
                        n_cells=int(len(gg)), n_cells_within_2sigma_of_513=int((np.abs(gg.z_vs_513) < 2).sum()), n_cells_within_2sigma_of_zero=int((np.abs(gg.z_vs_zero) < 2).sum()),
                        ap5=dict(depth_min_ppm=float(gg[gg.aperture == "ap5"].depth_ppm.min()), depth_max_ppm=float(gg[gg.aperture == "ap5"].depth_ppm.max())))
print("   grid summary (orders >= 2):", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out["B_summary"].items()})
jdump(out, "t1_s87.json")

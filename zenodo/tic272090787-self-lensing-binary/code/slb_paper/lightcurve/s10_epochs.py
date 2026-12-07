"""Per-epoch measurements and timing analysis.

For every epoch (primary product) the shape is fixed to the joint maximum-a-posteriori model (configuration b_aRprior) and
three things are measured with the per-epoch polynomial baseline:
  * amplitude (K for pulses, depth for occultations) at the ephemeris time, error = white-noise error x beta;
  * mid-time: chi^2 on a grid of time shifts (amplitude and baseline re-fitted at every shift), 1-sigma from delta chi^2 = 1
    with the beta-inflated noise;  cross-check by injection: the model event is injected at event-free positions of the same
    sector and product with random sub-cadence phase and its time is recovered in the same way (robust scatter = empirical
    timing error); the adopted error is the larger of the two;
  * duration: chord scaled by a free factor at fixed b; error = larger of delta chi^2 = 1 and the injection scatter.
Also: the summed chi^2 of all occultation epochs as a function of a common time shift (the single-epoch chi^2 curves are
flat-bottomed and multi-modal, so the weighted mean of single-epoch times understates the uncertainty of the common offset).
Timing: weighted straight line through the pulse mid-times (independent of the joint fit), O-C, chi^2, a quadratic term
(period derivative), the excess scatter, and the upper limit on a sinusoidal timing variation.
Outputs: epochs_table.csv, timing.json
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from astropy.time import Time
from slb_common import *
import slb_data as D, slb_fit as F, slb_model as M, slb_joint as J

JF = json.load(open(os.path.join(HERE, os.environ.get("SLB_JF", "joint_fit.json"))))
CFG = "b_aRprior"
th = np.array([JF[CFG]["map"][k] for k in J.NAMES])
p = J.unpack(th, "aR")
tab = F.table()
rng = np.random.default_rng(11)
SHIFTS = np.arange(-60, 60.01, 0.5) / 1440.0


def shape(kind, t, tc, exp_d, scale=1.0):
    """unit-amplitude model shape (positive) for the MAP geometry; scale multiplies the chord duration"""
    off = M.subsample_offsets(exp_d)
    if kind == "pulse":
        x = (t[:, None] + off[None, :] - tc) / (p["tau_p"] * scale)
        z = np.sqrt(x * x + p["b"] ** 2)
        return tab.shape(z.ravel(), p["K"], p["u1"], p["u2"]).reshape(z.shape).mean(axis=1)
    x = (t[:, None] + off[None, :] - tc) / (p["tau_o"] * scale)
    z = np.sqrt(x * x + p["bo"] ** 2)
    return M.disc_overlap_fraction(z.ravel(), J.RWD).reshape(z.shape).mean(axis=1)


def t_pred(kind, epn):
    if kind == "pulse":
        return p["T_ref"] + (epn - J.N_REF) * p["P"]
    return p["T_ref"] + (epn - 0.5 - J.N_REF) * p["P"] + p["dt_oc"]


def lin_amp(t, y, Q, tm, sig):
    """amplitude and chi^2 of y = baseline + A*tm with the baseline projected out"""
    tp = tm - Q @ (Q.T @ tm); yp = y - Q @ (Q.T @ y)
    den = tp @ tp
    if den <= 0:
        return np.nan, np.nan, np.inf
    A = (tp @ yp) / den
    return A, sig / np.sqrt(den), float(((yp - A * tp) ** 2).sum() / sig ** 2)


def time_scan(kind, t, y, Q, tc0, exp_d, sig, sign):
    chi = np.array([lin_amp(t, y, Q, sign * shape(kind, t, tc0 + s, exp_d), sig)[2] for s in SHIFTS])
    i = int(np.argmin(chi))
    # parabola through the minimum for sub-grid precision
    if 0 < i < len(chi) - 1:
        a, b_, c = chi[i - 1], chi[i], chi[i + 1]
        d = 0.5 * (a - c) / (a - 2 * b_ + c) if (a - 2 * b_ + c) != 0 else 0.0
    else:
        d = 0.0
    best = SHIFTS[i] + d * (SHIFTS[1] - SHIFTS[0])
    inside = chi < chi.min() + 1.0
    lo = SHIFTS[inside].min(); hi = SHIFTS[inside].max()
    edge = (i < 4) or (i > len(chi) - 5)
    return best, 0.5 * (hi - lo) + 0.25 / 1440, chi.min(), edge, chi


rows = []
CHI = {}
data = J.build(exclude=[])            # all 18 epochs with the primary products
for e in data:
    sign = 1.0 if e.kind == "pulse" else -1.0
    tc0 = t_pred(e.kind, e.epoch)
    A, eA, c0 = lin_amp(e.t, e.y, e.Q, sign * shape(e.kind, e.t, tc0, e.exp_d), e.sig)
    dt, edt, cmin, edge, chi = time_scan(e.kind, e.t, e.y, e.Q, tc0, e.exp_d, e.sig, sign)
    A_free, eA_free, _ = lin_amp(e.t, e.y, e.Q, sign * shape(e.kind, e.t, tc0 + dt, e.exp_d), e.sig)
    # duration scan
    scales = np.arange(0.6, 1.5001, 0.01)
    cs = np.array([lin_amp(e.t, e.y, e.Q, sign * shape(e.kind, e.t, tc0 + dt, e.exp_d, sc), e.sig)[2] for sc in scales])
    js = int(np.argmin(cs)); ins = cs < cs.min() + 1
    chord0 = 2 * (p["tau_p"] if e.kind == "pulse" else p["tau_o"]) * np.sqrt(1 - (p["b"] if e.kind == "pulse" else p["bo"]) ** 2) * 24
    dur, edur = chord0 * scales[js], chord0 * 0.5 * (scales[ins].max() - scales[ins].min() + 0.01)
    # empirical timing error from injections into the same sector and product
    s = D.series(e.sector, e.product, qlp_mask=((e.kind, e.epoch) != ("occ", 27.5)))
    g = s["good"]; ts, fs = s["t"][g], s["f"][g]
    centres = F.all_event_centres()
    amp_inj = (p["K"] if e.kind == "pulse" else p["D"])
    rec, recA, recD = [], [], []
    cand = np.arange(ts.min() - e.lo, ts.max() - e.hi, 0.31)          # 0.31 d: not commensurate with the cadences
    for c in cand:
        if np.min(np.abs(centres - c)) < 0.6 or not F.coverage_ok(ts, c, e.lo, e.hi, F.NOM["chord_h"] / 24):
            continue
        c = c + rng.uniform(-0.5, 0.5) * e.exp_d
        m = (ts > c + e.lo) & (ts < c + e.hi)
        tt = ts[m]; yy = fs[m] + sign * amp_inj * shape(e.kind, tt, c, e.exp_d)
        # baseline order by BIC and 5-sigma clipping exactly as for the real epochs
        r0 = F.best_order_fit(tt, yy, c, shape(e.kind, tt, c, e.exp_d), e.lo, e.hi, sign=sign)
        if r0 is None:
            continue
        tt, yy = tt[r0["idx"]], yy[r0["idx"]]
        Qi, _ = np.linalg.qr(F.poly_design(tt - c, r0["order"]))
        d_, _, _, edg, _ = time_scan(e.kind, tt, yy, Qi, c, e.exp_d, e.sig, sign)
        a_, _, _ = lin_amp(tt, yy, Qi, sign * shape(e.kind, tt, c, e.exp_d), e.sig)
        csd = np.array([lin_amp(tt, yy, Qi, sign * shape(e.kind, tt, c + d_, e.exp_d, sc), e.sig)[2] for sc in scales[::2]])
        rec.append(d_); recA.append(a_); recD.append(scales[::2][int(np.argmin(csd))])
    rec = np.array(rec); recA = np.array(recA); recD = np.array(recD)
    emp = F.robust_sigma(rec) if len(rec) >= 8 else np.nan
    emp_std = float(np.std(rec)) if len(rec) >= 8 else np.nan
    empA = F.robust_sigma(recA) if len(rec) >= 8 else np.nan
    empD = F.robust_sigma(recD) * chord0 if len(rec) >= 8 else np.nan
    if np.isfinite(empD):
        edur = max(edur, empD)
    et = np.nanmax([edt, emp]) if np.isfinite(emp) else edt
    CHI[(e.kind, e.epoch)] = chi - chi.min()
    tmid = tc0 + dt
    rows.append(dict(kind=e.kind, epoch=e.epoch, sector=e.sector, camera=e.camera, ccd=e.ccd, cadence_s=int(round(e.exp_d * 86400)), product=D.LABEL[e.product],
                     n_points=e.n, baseline_order=e.order, rms_ppm=1e6 * e.sw, beta=e.beta, dilution_share=e.share,
                     t_pred_btjd=tc0, tmid_btjd=tmid, tmid_bjd_tdb=tmid + 2457000.0, tmid_err_d=et, tmid_err_min=et * 1440,
                     tmid_err_chi2_min=edt * 1440, tmid_err_inject_min=emp * 1440 if np.isfinite(emp) else np.nan,
                     tmid_err_inject_std_min=emp_std * 1440 if np.isfinite(emp_std) else np.nan, n_inject=len(rec),
                     omc_min=dt * 1440, amp_ppm=1e6 * A, amp_err_ppm=1e6 * eA, amp_err_inject_ppm=1e6 * empA if np.isfinite(empA) else np.nan,
                     amp_at_free_time_ppm=1e6 * A_free, snr=A / eA, duration_h=dur, duration_err_h=edur,
                     duration_err_inject_h=empD,
                     time_scan_at_edge=bool(edge)))
df = pd.DataFrame(rows)
Q = pd.read_csv(os.path.join(HERE, "epoch_quality.csv"))
notes = []
for r in df.itertuples():
    q = Q[(Q.kind == r.kind) & (Q.epoch == r.epoch)].iloc[0]
    n = []
    if r.kind == "pulse" and r.sector == 27: n.append("scattered-light hump under the pulse (background 1.4x sector median, changing by 9 e/s/px during the event)")
    if r.kind == "pulse" and r.sector == 88: n.append(f"data end {q.data_end_after_event_h:.1f} h after mid-pulse; pointing excursion; 15 % of in-event cadences flagged")
    if r.kind == "occ" and r.sector == 87: n.append("NOT in the main sample: peak of a scattered-light episode (background 6.9x sector median), all cadences flagged by QLP; depth depends on the baseline")
    if r.kind == "occ" and r.sector == 11: n.append("7 h after the start of an orbit; depth depends on baseline order (200-430 ppm)")
    if r.sector in (65, 66) and q.bkg_ratio > 1.3: n.append(f"background {q.bkg_ratio:.1f}x sector median during the event")
    if r.time_scan_at_edge: n.append("mid-time not constrained (chi2 minimum at the edge of the +-60 min scan)")
    notes.append("; ".join(n))
df["notes"] = notes
df["utc"] = [Time(t, format="jd", scale="tdb").utc.iso[:16] for t in df.tmid_bjd_tdb]
_dfw = df.copy()                                    # time columns with fixed decimals (%.8g would cut BJD to 0.1 d)
for _c, _nd in (("t_pred_btjd", 5), ("tmid_btjd", 5), ("tmid_bjd_tdb", 5), ("tmid_err_d", 5)):
    _dfw[_c] = _dfw[_c].map(lambda v, nd=_nd: f"{v:.{nd}f}")
_dfw.to_csv(os.path.join(HERE, "epochs_table.csv"), index=False, float_format="%.8g")
pd.set_option("display.width", 250)
print(df[["kind", "epoch", "sector", "camera", "ccd", "cadence_s", "product", "tmid_btjd", "tmid_err_chi2_min", "tmid_err_inject_min", "n_inject", "omc_min", "amp_ppm", "amp_err_ppm",
          "amp_err_inject_ppm", "snr", "duration_h", "duration_err_h"]].to_string(index=False, float_format=lambda v: f"{v:.4f}" if abs(v) > 1000 else f"{v:.2f}"))

# ---------------- timing analysis (pulses of the main sample; occultations separately)
out = {}
for kind, sel in (("pulse", (df.kind == "pulse")), ("pulse_without_S27_S88", (df.kind == "pulse") & ~df.sector.isin([27, 88])),
                  ("occ", (df.kind == "occ") & (df.sector != 87))):
    d = df[sel & ~df.time_scan_at_edge]
    n = d.epoch.values - (0.5 if kind == "occ" else 0.0); t = d.tmid_btjd.values; s = d.tmid_err_d.values
    w = 1 / s ** 2
    nbar = np.sum(w * n) / np.sum(w)
    A = np.column_stack([np.ones(len(n)), n - nbar])
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    co = cov @ (A.T @ (w * t))
    res = t - A @ co
    chi2 = float(np.sum(w * res ** 2)); dof = len(n) - 2
    r = dict(n_epochs=int(len(n)), n_bar=float(nbar), T_at_nbar=float(co[0]), T_at_nbar_err=float(np.sqrt(cov[0, 0])), P=float(co[1]), P_err=float(np.sqrt(cov[1, 1])),
             T0=float(co[0] - nbar * co[1]), T0_err=float(np.sqrt(cov[0, 0] + nbar ** 2 * cov[1, 1])), chi2=chi2, dof=int(dof),
             rms_omc_min=float(np.sqrt(np.mean(res ** 2)) * 1440), wrms_omc_min=float(np.sqrt(np.sum(w * res ** 2) / np.sum(w)) * 1440),
             omc_min=(res * 1440).tolist(), err_min=(s * 1440).tolist(), epochs=n.tolist())
    # errors rescaled if chi2/dof > 1
    r["error_scale_if_chi2_gt_dof"] = float(max(1.0, np.sqrt(chi2 / max(dof, 1))))
    if len(n) >= 5:
        # quadratic ephemeris T = T0 + P n + 0.5 dPdn n^2
        A2 = np.column_stack([np.ones(len(n)), n - nbar, 0.5 * (n - nbar) ** 2])
        cov2 = np.linalg.inv(A2.T @ (A2 * w[:, None])); co2 = cov2 @ (A2.T @ (w * t))
        chi2q = float(np.sum(w * (t - A2 @ co2) ** 2))
        dPdn = co2[2]; edPdn = np.sqrt(cov2[2, 2]) * r["error_scale_if_chi2_gt_dof"]
        Pdot = dPdn / co[1]; ePdot = edPdn / co[1]
        r.update(dP_per_orbit_s=float(dPdn * 86400), dP_per_orbit_err_s=float(edPdn * 86400), Pdot=float(Pdot), Pdot_err=float(ePdot),
                 Pdot_95_upper_abs=float(abs(Pdot) + 1.96 * ePdot), chi2_quadratic=chi2q, dchi2_quadratic=float(chi2 - chi2q))
        # excess (intrinsic) timing scatter: maximum-likelihood jitter and 95 % upper limit
        js = np.arange(0, 30.01, 0.05) / 1440
        def lnL(j):
            ww = 1 / (s ** 2 + j ** 2); cv = np.linalg.inv(A.T @ (A * ww[:, None])); c_ = cv @ (A.T @ (ww * t)); rr = t - A @ c_
            return -0.5 * np.sum(ww * rr ** 2) + 0.5 * np.sum(np.log(ww))
        L = np.array([lnL(j) for j in js]); pj = np.exp(L - L.max()); cdf = np.cumsum(pj) / pj.sum()
        r["jitter_ml_min"] = float(js[np.argmax(L)] * 1440); r["jitter_95_upper_min"] = float(js[np.searchsorted(cdf, 0.95)] * 1440)
        # sinusoidal TTV: 95 % upper limit on the semi-amplitude, maximised over periods from 2.2 to 60 orbits
        amps = []
        for per in np.r_[np.arange(2.2, 10, 0.2), np.arange(10, 60.1, 1.0)]:
            A3 = np.column_stack([np.ones(len(n)), n - nbar, np.sin(2 * np.pi * n / per), np.cos(2 * np.pi * n / per)])
            try:
                cv3 = np.linalg.inv(A3.T @ (A3 * w[:, None]))
            except np.linalg.LinAlgError:
                continue
            c3 = cv3 @ (A3.T @ (w * t)); a = np.hypot(c3[2], c3[3])
            ea = np.sqrt(0.5 * (cv3[2, 2] + cv3[3, 3])) * r["error_scale_if_chi2_gt_dof"]
            amps.append((per, a * 1440, ea * 1440, float(chi2 - np.sum(w * (t - A3 @ c3) ** 2))))
        amps = np.array(amps)
        r["ttv_best_period_orbits"] = float(amps[np.argmax(amps[:, 3]), 0]); r["ttv_best_amp_min"] = float(amps[np.argmax(amps[:, 3]), 1])
        r["ttv_best_dchi2"] = float(amps[:, 3].max())
        well = amps[amps[:, 2] < 3 * np.median(amps[:, 2])]
        r["ttv_amp_95_upper_min"] = float(np.max(well[:, 1] + 1.645 * well[:, 2]))
        r["ttv_amp_95_upper_typical_min"] = float(np.median(well[:, 1] + 1.645 * well[:, 2]))
    out[kind] = r
    print(f"\n{kind}: {len(n)} epochs; T(n_bar={nbar:.2f}) = {co[0]:.5f} +- {np.sqrt(cov[0,0]):.5f}, P = {co[1]:.6f} +- {np.sqrt(cov[1,1]):.6f} d, T0 = {r['T0']:.5f} +- {r['T0_err']:.5f}; "
          f"chi2 = {chi2:.1f}/{dof}; rms O-C {r['rms_omc_min']:.1f} min")
    if "Pdot" in r:
        print(f"   quadratic term: dP/dn = {r['dP_per_orbit_s']:+.1f} +- {r['dP_per_orbit_err_s']:.1f} s/orbit (Pdot = {r['Pdot']:+.2e} +- {r['Pdot_err']:.1e}; |Pdot| < {r['Pdot_95_upper_abs']:.1e} at 95 %), delta chi2 = {r['dchi2_quadratic']:.1f}")
        print(f"   excess scatter: ML {r['jitter_ml_min']:.1f} min, < {r['jitter_95_upper_min']:.1f} min (95 %); sinusoidal TTV: best delta chi2 {r['ttv_best_dchi2']:.1f} at {r['ttv_best_period_orbits']:.1f} orbits, "
              f"amplitude < {r['ttv_amp_95_upper_min']:.1f} min (95 %, worst well-sampled period), typical < {r['ttv_amp_95_upper_typical_min']:.1f} min")
# occultation minus pulse ephemeris
do = df[(df.kind == "occ") & (df.sector != 87) & ~df.time_scan_at_edge]
pr = out["pulse"]
tpred = pr["T0"] + (do.epoch.values) * pr["P"]
off = (do.tmid_btjd.values - tpred) * 1440
eo = do.tmid_err_min.values
w = 1 / eo ** 2
out["occ_offset_from_phase_half"] = dict(per_epoch_min=off.tolist(), err_min=eo.tolist(), epochs=do.epoch.tolist(), mean_min=float(np.sum(w * off) / np.sum(w)),
                                         err_mean_min=float(1 / np.sqrt(np.sum(w))), chi2=float(np.sum(w * (off - np.sum(w * off) / np.sum(w)) ** 2)), dof=int(len(off) - 1))
print(f"\noccultation mid-times minus (pulse ephemeris + P/2): weighted mean {out['occ_offset_from_phase_half']['mean_min']:+.1f} +- {out['occ_offset_from_phase_half']['err_mean_min']:.1f} min, "
      f"chi2 {out['occ_offset_from_phase_half']['chi2']:.1f}/{len(off)-1}; per epoch: " + ", ".join(f"{a:+.0f}+-{b:.0f}" for a, b in zip(off, eo)))
# common time shift from the summed chi^2 curves (posterior for a flat prior on the shift)
for kind, keys in (("occ", [k for k in CHI if k[0] == "occ" and k != ("occ", 27.5)]), ("pulse", [k for k in CHI if k[0] == "pulse"])):
    tot = np.sum([CHI[k] for k in keys], axis=0)
    pr_ = np.exp(-0.5 * (tot - tot.min())); pr_ /= pr_.sum()
    mean = float(np.sum(pr_ * SHIFTS)); sd = float(np.sqrt(np.sum(pr_ * (SHIFTS - mean) ** 2)))
    cdf = np.cumsum(pr_)
    q16, q50, q84 = [float(np.interp(q, cdf, SHIFTS)) for q in (0.15865, 0.5, 0.84135)]
    ref = "MAP ephemeris + MAP occultation offset" if kind == "occ" else "MAP ephemeris"
    out[f"{kind}_common_shift"] = dict(reference=ref, mean_min=mean * 1440, std_min=sd * 1440, median_min=q50 * 1440, minus_min=(q50 - q16) * 1440, plus_min=(q84 - q50) * 1440,
                                       best_min=float(SHIFTS[np.argmin(tot)] * 1440), shifts_min=(SHIFTS * 1440).tolist(), dchi2=(tot - tot.min()).tolist())
    print(f"common shift of the {len(keys)} {kind} epochs relative to the {ref}: best {SHIFTS[np.argmin(tot)]*1440:+.1f} min, posterior {q50*1440:+.1f} -{(q50-q16)*1440:.1f} +{(q84-q50)*1440:.1f} min (mean {mean*1440:+.1f}, sd {sd*1440:.1f})")
out["occ_common_shift"]["map_offset_from_phase_half_min"] = float((p["dt_oc"] - 0.5 * p["P"]) * 1440)
out["occ_common_shift"]["offset_from_phase_half_min"] = out["occ_common_shift"]["median_min"] + out["occ_common_shift"]["map_offset_from_phase_half_min"]
json.dump(out, open(os.path.join(HERE, "timing.json"), "w"), indent=1)

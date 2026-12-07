"""Data behind the figures, part 2: the table of the 18 events and the three FEROS velocities.

  /PROJECT_ROOT/ms/slb_apj/data/dbf_epochs.csv   the 18 rows of the table of epochs as they stand in the manuscript
  /PROJECT_ROOT/ms/slb_apj/data/dbf_rv.csv       the three FEROS radial velocities as they stand in the manuscript
  a2_differences.json, a2_build_epochs_rv.log.txt (this folder)

Every manuscript number is compared with
  E  ../lightcurve/epochs_table.csv             (s10_epochs.py; the strings as written in the file)
  L  ../lightcurve/lc_results.json  "epochs"    (s15_results.py)
  X  ../lightcurve/tab_epochs.tex               (s15_results.py)
  V  ../lightcurve_v2/results_v2.json           (t1: sector 87; t2: sector 11 and the six occultations; t3: the six occultations)
  R  a recomputation here with the project's modules: amplitude and chi^2 time scan of s10_epochs.py (lin_amp, time_scan;
     the injection part, which only enters the adopted time error, is not repeated)
and every difference is listed; nothing is chosen silently.  The files carry the manuscript values.
Run:  /PROJECT_ROOT/.venv/bin/python -I a2_build_epochs_rv.py
"""
import sys, os, json, re, textwrap
from decimal import Decimal, ROUND_HALF_UP
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apj_common import *
fp0 = fingerprint()
block_fits_writes()
sys.path.insert(0, LC)
import numpy as np
import pandas as pd
import slb_data as D, slb_fit as F, slb_model as M, slb_joint as J

LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.append(s)


def rnd(x, nd):
    """decimal rounding (half up) of a number given as a string or float; floats go through repr (shortest exact form)"""
    return str(Decimal(x if isinstance(x, str) else repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# ------------------------------------------------------------------------------------------------ manuscript (Table of epochs)
MS = [  # event, n, sector, mid-time, error, amplitude, error  -- exactly as printed in the manuscript
    ("Pulse", "0", 6, "1488.7591", "0.0061", "1136", "144"), ("Occultation", "1.5", 11, "1608.1610", "0.0130", "499", "167"),
    ("Pulse", "2", 12, "1647.9584", "0.0056", "953", "188"), ("Pulse", "7", 27, "2045.9760", "0.0059", "1366", "205"),
    ("Pulse", "8", 30, "2125.5880", "0.0050", "1124", "139"), ("Pulse", "9", 33, "2205.1856", "0.0047", "987", "132"),
    ("Occultation", "9.5", 34, "2245.0208", "0.0108", "453", "141"), ("Pulse", "10", 36, "2284.7940", "0.0082", "1089", "141"),
    ("Occultation", "10.5", 37, "2324.6084", "0.0094", "518", "139"), ("Pulse", "11", 39, "2364.3950", "0.0108", "787", "126"),
    ("Pulse", "20", 65, "3080.8111", "0.0092", "1007", "155"), ("Occultation", "20.5", 66, "3120.6273", "0.0076", "529", "121"),
    ("Occultation", "27.5", 87, "", "", "15", "182"), ("Pulse", "28", 88, "3717.6535", "0.0128", "1003", "187"),
    ("Occultation", "28.5", 90, "3757.4663", "0.0088", "565", "141"), ("Occultation", "29.5", 93, "3837.0697", "0.0072", "571", "118"),
    ("Pulse", "30", 94, "3876.8500", "0.0038", "918", "124"), ("Pulse", "31", 97, "3956.4516", "0.0044", "922", "119")]
assert [m[2] for m in MS] == SECTORS_MS and len(MS) == 18

# ------------------------------------------------------------------------------------------------ sources
ET_STR = pd.read_csv(os.path.join(LC, "epochs_table.csv"), dtype=str, keep_default_na=False)       # strings as written
ET = pd.read_csv(os.path.join(LC, "epochs_table.csv"))
LR = json.load(open(os.path.join(LC, "lc_results.json")))
V2 = json.load(open(os.path.join(LC2, "results_v2.json")))
TEX = open(os.path.join(LC, "tab_epochs.tex")).read().splitlines()
tex_rows = {}
for l in TEX:
    mo = re.match(r"(Pulse|Occultation)(\$\^[ab]\$)? & ([\d.]+) & (\d+) & .*? & \$?(\\dots|[\d.]+)(?:\\pm([\d.]+))?\$? & \$(-?[\d.]+)\\pm([\d.]+)\$ & ", l)
    if mo:
        tex_rows[int(mo.group(4))] = dict(tmid=mo.group(5), e_tmid=mo.group(6) or "", amp=mo.group(7), e_amp=mo.group(8), mark=mo.group(2) or "")
assert len(tex_rows) == 18, len(tex_rows)

# recomputation (s10_epochs.py: shape, t_pred, lin_amp, time_scan), MAP of b_aRprior
JF = json.load(open(os.path.join(LC, "joint_fit.json")))
th = np.array([JF["b_aRprior"]["map"][k] for k in J.NAMES])
p = J.unpack(th, "aR")
tab = F.table()
SHIFTS = np.arange(-60, 60.01, 0.5) / 1440.0


def shape(kind, t, tc, exp_d):
    off = M.subsample_offsets(exp_d)
    if kind == "pulse":
        x = (t[:, None] + off[None, :] - tc) / p["tau_p"]
        return tab.shape(np.sqrt(x * x + p["b"] ** 2).ravel(), p["K"], p["u1"], p["u2"]).reshape(x.shape).mean(axis=1)
    x = (t[:, None] + off[None, :] - tc) / p["tau_o"]
    return M.disc_overlap_fraction(np.sqrt(x * x + p["bo"] ** 2).ravel(), J.RWD).reshape(x.shape).mean(axis=1)


def t_pred(kind, epn):
    return p["T_ref"] + (epn - J.N_REF) * p["P"] if kind == "pulse" else p["T_ref"] + (epn - 0.5 - J.N_REF) * p["P"] + p["dt_oc"]


def lin_amp(t, y, Q, tm, sig):
    tp = tm - Q @ (Q.T @ tm); yp = y - Q @ (Q.T @ y)
    den = tp @ tp
    A = (tp @ yp) / den
    return A, sig / np.sqrt(den), float(((yp - A * tp) ** 2).sum() / sig ** 2)


def time_scan(kind, t, y, Q, tc0, exp_d, sig, sign):
    chi = np.array([lin_amp(t, y, Q, sign * shape(kind, t, tc0 + s, exp_d), sig)[2] for s in SHIFTS])
    i = int(np.argmin(chi))
    if 0 < i < len(chi) - 1:
        a, b_, c = chi[i - 1], chi[i], chi[i + 1]
        d = 0.5 * (a - c) / (a - 2 * b_ + c) if (a - 2 * b_ + c) != 0 else 0.0
    else:
        d = 0.0
    best = SHIFTS[i] + d * (SHIFTS[1] - SHIFTS[0])
    inside = chi < chi.min() + 1.0
    return best, 0.5 * (SHIFTS[inside].max() - SHIFTS[inside].min()) + 0.25 / 1440


S_B = p["H"] / p["K"]                                   # peak of the unit-K pulse shape at the MAP impact parameter
REC = {}
for e in J.build(exclude=[]):
    sign = 1.0 if e.kind == "pulse" else -1.0
    tc0 = t_pred(e.kind, e.epoch)
    A, eA, _ = lin_amp(e.t, e.y, e.Q, sign * shape(e.kind, e.t, tc0, e.exp_d), e.sig)
    dt, edt = time_scan(e.kind, e.t, e.y, e.Q, tc0, e.exp_d, e.sig, sign)
    peak_shape = float(shape(e.kind, np.array([tc0]), tc0, 0.0)[0])       # instantaneous value of the unit shape at mid-event
    REC[e.sector] = dict(tmid=tc0 + dt, e_tmid_chi2=edt, amp=1e6 * A, e_amp=1e6 * eA, peak_shape=peak_shape, n=e.n, order=e.order,
                         rms=1e6 * e.sw, beta=e.beta, share=e.share, cad=int(round(e.exp_d * 86400)), product=e.product)

TM = json.load(open(os.path.join(LC, "timing.json")))
TP = TM["pulse"]                                       # weighted straight line through the 11 pulse mid-times (s10_epochs.py)
omc_file = {("pulse", float(n_)): v for n_, v in zip(TP["epochs"], TP["omc_min"])}
omc_file.update({("occ", float(n_)): v for n_, v in zip(TM["occ_offset_from_phase_half"]["epochs"], TM["occ_offset_from_phase_half"]["per_epoch_min"])})
v2_t3 = {int(r["sector"]): r for r in V2["task3_leave_one_out"]["main"]["per_epoch"]}
v2_t2 = {int(r["sector"]): r for r in V2["task2_sector11"]["six_epoch_comparison"]}
v2_s87 = V2["task1_sector87"]["two_numbers"]["s10"]
lr = {int(r["sector"]): r for r in LR["epochs"]}

# ------------------------------------------------------------------------------------------------ comparison
DIFF = []
say("row-by-row comparison (M = manuscript; E = epochs_table.csv; L = lc_results.json; X = tab_epochs.tex; V = lightcurve_v2; R = recomputed here)")
say(f"{'event':12s} {'n':>4s} {'S':>2s} | {'M mid-time':>21s} | {'E':>22s} | {'R (chi2 err)':>24s} | {'M amp':>9s} | {'E':>17s} | {'R':>17s} | V")
out_rows = []; OMC_SHIFT = []
for ev, n, sec, tm, etm, am, eam in MS:
    kind = "pulse" if ev == "Pulse" else "occ"
    es = ET_STR[(ET_STR.sector == str(sec))].iloc[0]; en = ET[ET.sector == sec].iloc[0]
    assert es["kind"] == kind and float(es["epoch"]) == float(n), (es["kind"], es["epoch"], kind, n)
    L = lr[sec]; X = tex_rows[sec]; R = REC[sec]
    assert L["kind"] == kind and float(L["epoch"]) == float(n)
    # lc_results.json against epochs_table.csv (must be the same numbers)
    for k in ("tmid_btjd", "tmid_err_d", "tmid_err_min", "amp_ppm", "amp_err_ppm", "beta", "rms_ppm", "dilution_share", "n_points", "cadence_s", "baseline_order"):
        if abs(float(L[k]) - float(en[k])) > 1e-9 * max(1.0, abs(float(en[k]))):
            DIFF.append(dict(sector=sec, quantity=k, kind="lc_results.json differs from epochs_table.csv", E=float(en[k]), L=float(L[k])))
    notes = []
    # --- amplitude and its error
    for lab, msv, src, nd in (("amplitude", am, es["amp_ppm"], 0), ("amplitude error", eam, es["amp_err_ppm"], 0)):
        r_ = rnd(src, nd)
        if r_ != msv:
            DIFF.append(dict(sector=sec, quantity=lab, kind="manuscript differs from epochs_table.csv", M=msv, E=src, E_rounded=r_))
            notes.append(f"{lab}: M {msv} vs E {src}")
    if abs(R["amp"] - float(es["amp_ppm"])) > 5e-4 * max(1.0, abs(R["amp"])) or abs(R["e_amp"] - float(es["amp_err_ppm"])) > 5e-4 * R["e_amp"]:
        DIFF.append(dict(sector=sec, quantity="amplitude", kind="recomputation differs from epochs_table.csv", E=[es["amp_ppm"], es["amp_err_ppm"]], R=[R["amp"], R["e_amp"]]))
        notes.append("amplitude: recomputation differs")
    if X["amp"] != am or X["e_amp"] != eam:
        DIFF.append(dict(sector=sec, quantity="amplitude", kind="manuscript differs from tab_epochs.tex", M=[am, eam], X=[X["amp"], X["e_amp"]]))
    # --- mid-time and its error
    if sec in EXCLUDED:
        DIFF.append(dict(sector=sec, quantity="mid-time", kind="manuscript gives no mid-time; epochs_table.csv, lc_results.json and tab_epochs.tex list one",
                         M="(none)", E=f"{es['tmid_btjd']} +- {es['tmid_err_d']}", X=f"{X['tmid']} +- {X['e_tmid']}", R=f"{R['tmid']:.6f} +- {R['e_tmid_chi2']:.6f} (chi2)",
                         comment="time scan of a 15 +- 182 ppm signal: 3677.9029 +- 0.0418 (57 min after the prediction, error 60 min) carries no information; omitting it is a choice of the manuscript"))
    else:
        r_ = rnd(es["tmid_btjd"], 4)
        exact = rnd(R["tmid"], 4)
        if r_ != tm or exact != tm:
            DIFF.append(dict(sector=sec, quantity="mid-time", kind="rounding" if abs(float(tm) - R["tmid"]) < 1.0e-4 else "manuscript differs from epochs_table.csv",
                             M=tm, E=es["tmid_btjd"], E_rounded_half_up=r_, R_full_precision=round(R["tmid"], 7), R_rounded=exact,
                             comment="epochs_table.csv is printed with 5 decimals; the manuscript value is the 4-decimal print of that 5-decimal number (double rounding)"))
            notes.append(f"mid-time: M {tm}, E {es['tmid_btjd']}, R {R['tmid']:.6f}")
        if abs(R["tmid"] - float(es["tmid_btjd"])) > 6e-6:
            DIFF.append(dict(sector=sec, quantity="mid-time", kind="recomputation differs from epochs_table.csv", E=es["tmid_btjd"], R=R["tmid"]))
        e_exact = float(es["tmid_err_min"]) / 1440.0            # the adopted error in days at full precision
        r_ = rnd(e_exact, 4)
        if r_ != etm:
            DIFF.append(dict(sector=sec, quantity="mid-time error", kind="rounding",
                             M=etm, E_tmid_err_d=es["tmid_err_d"], E_tmid_err_min=es["tmid_err_min"], exact_d=round(e_exact, 7), exact_rounded=r_,
                             comment="tmid_err_min/1440 rounds to the second value; the manuscript rounded the 5-decimal tmid_err_d a second time"))
            notes.append(f"time error: M {etm}, exact {e_exact:.6f}")
        if rnd(es["tmid_err_d"], 4) != etm and r_ == etm:
            notes.append("time error: 5-decimal value rounds differently")
        # the adopted error is max(chi2 scan, injection scatter): check the chi2 part
        if abs(R["e_tmid_chi2"] * 1440 - float(es["tmid_err_chi2_min"])) > 1e-6:
            DIFF.append(dict(sector=sec, quantity="mid-time error (chi2 scan)", kind="recomputation differs from epochs_table.csv", E=es["tmid_err_chi2_min"], R=R["e_tmid_chi2"] * 1440))
        if X["tmid"] != tm or X["e_tmid"] != etm:
            DIFF.append(dict(sector=sec, quantity="mid-time", kind="manuscript differs from tab_epochs.tex", M=[tm, etm], X=[X["tmid"], X["e_tmid"]]))
    # --- lightcurve_v2
    vtxt = ""
    if sec in v2_t3:
        a3, e3 = v2_t3[sec]["depth_ppm"], v2_t3[sec]["err_ppm"]
        a2, e2 = v2_t2[sec]["adopted_depth_ppm"], v2_t2[sec]["adopted_err_ppm"]
        vtxt = f"t3 {a3:.2f}+-{e3:.2f}; t2 {a2:.2f}+-{e2:.2f}"
        if rnd(a3, 0) != am or rnd(e3, 0) != eam:
            DIFF.append(dict(sector=sec, quantity="amplitude", kind="manuscript differs from lightcurve_v2 t3_loo (per_epoch)", M=[am, eam], V=[a3, e3]))
        if rnd(a2, 0) != am or rnd(e2, 0) != eam:
            DIFF.append(dict(sector=sec, quantity="amplitude", kind="lightcurve_v2 t2_s11 (six_epoch_comparison, adopted_*) rounds differently from the manuscript",
                             M=[am, eam], V=[round(a2, 3), round(e2, 3)],
                             comment="t2_s11.py of lightcurve_v2 re-measures every occultation depth in its own grid of windows and baseline orders; the "
                                     "'adopted' cell of that grid is not the number of s10_epochs.py that the manuscript tabulates (t3_loo.py and, for "
                                     "sector 87, t1_s87.py repeat the tabulated numbers exactly)"))
    if sec == 87:
        vtxt = f"t1 {v2_s87['depth_ppm']:.2f}+-{v2_s87['err_ppm']:.2f}"
        if rnd(v2_s87["depth_ppm"], 0) != am or rnd(v2_s87["err_ppm"], 0) != eam:
            DIFF.append(dict(sector=sec, quantity="amplitude", kind="manuscript differs from lightcurve_v2 t1_s87", M=[am, eam], V=[v2_s87["depth_ppm"], v2_s87["err_ppm"]]))
    say(f"{ev:12s} {n:>4s} {sec:2d} | {tm or '...':>10s} +- {etm or '...':>6s} | {es['tmid_btjd']:>10s} +- {es['tmid_err_d']:>7s} | {R['tmid']:11.6f} +- {R['e_tmid_chi2']:.6f} | "
        f"{am:>4s}+-{eam:>3s} | {float(es['amp_ppm']):8.3f}+-{float(es['amp_err_ppm']):7.3f} | {R['amp']:8.3f}+-{R['e_amp']:7.3f} | {vtxt}" + ("   <-- " + "; ".join(notes) if notes else ""))
    flag = flag_of(kind, sec)
    # O-C as drawn in the lower panel of fig_occ_omc (s13_figures.py): against the straight line through the pulse mid-times of timing.json
    if sec in EXCLUDED:
        omc_txt = ""
    else:
        omc = (R["tmid"] - (TP["T0"] + float(n) * TP["P"])) * 1440
        assert abs(omc - omc_file[(kind, float(n))]) < 0.02, (sec, omc, omc_file[(kind, float(n))])      # timing.json used the 5-decimal mid-times
        omc_txt = f"{omc_file[(kind, float(n))]:.1f}"
        OMC_SHIFT.append((TP["T0"] + float(n) * TP["P"] - t_ephem_btjd(float(n))) * 1440)
    # cross-check of the supplementary columns against the rebuild
    assert R["n"] == int(en.n_points) and R["order"] == int(en.baseline_order) and R["cad"] == int(en.cadence_s)
    assert abs(R["rms"] - en.rms_ppm) < 1e-3 and abs(R["beta"] - en.beta) < 1e-6 and abs(R["share"] - en.dilution_share) < 1e-8
    out_rows.append(dict(Event=ev.lower(), n=f"{float(n):.1f}", Sector=sec, Tmid=tm, e_Tmid=etm, Amp=am, e_Amp=eam, Flag=flag, OmC=omc_txt,
                         Cad=int(en.cadence_s), Product={"SPOC 2-min SAP": "SPOC-2min-SAP", "own FFI 5x5": "own-FFI-5x5"}[es["product"]],
                         Npts=int(en.n_points), Order=int(en.baseline_order), rms=f"{float(en.rms_ppm):.1f}", beta=f"{float(en.beta):.3f}", Share=f"{float(en.dilution_share):.5f}"))

# what the tabulated pulse amplitude is: K of the single-epoch fit, not the peak height
pul = [(float(m[5]), float(m[6])) for m in MS if m[0] == "Pulse"]
occ6 = [(float(m[5]), float(m[6])) for m in MS if m[0] == "Occultation" and m[2] not in EXCLUDED]
wm = lambda v: (sum(a / s ** 2 for a, s in v) / sum(1 / s ** 2 for a, s in v), sum(1 / s ** 2 for a, s in v) ** -0.5)
mp, ep = wm(pul); mo, eo = wm(occ6)
peaks = sorted({round(REC[s]["peak_shape"], 4) for s in REC if REC[s]["product"] and s in (6, 12, 27, 30, 33, 36, 39, 65, 88, 94, 97)})
say("")
say(f"weighted mean of the 11 tabulated pulse amplitudes: {mp:.1f} +- {ep:.1f} ppm; of the 6 fitted occultation depths: {mo:.1f} +- {eo:.1f} ppm")
say(f"peak of the unit-amplitude pulse shape used in the single-epoch fits (s10_epochs.py, shape()): {peaks}  = S(b) = H/K = {S_B:.4f} of the MAP model "
    f"(K = {1e6*p['K']:.1f} ppm, height {1e6*p['H']:.1f} ppm)")
say(f"  => the pulse column of the table is the amplitude parameter K of each epoch (mean {mp:.0f} ppm, to be compared with K), not the pulse height; "
    f"as heights the values would be {S_B:.3f} times larger (mean {mp*S_B:.0f} +- {ep*S_B:.0f} ppm, against {H_ADOPT_PPM:.0f} ppm adopted)")
DIFF.append(dict(sector="all 11 pulses", quantity="amplitude (column 'Height or depth')", kind="labelling in the manuscript",
                 comment=f"the tabulated pulse values are single-epoch amplitude parameters K (coefficient of the model shape normalised to K; s10_epochs.py, "
                         f"tab_epochs.tex heads the column 'Amplitude'): weighted mean {mp:.1f} +- {ep:.1f} ppm. The pulse height is S(b) = {S_B:.4f} times larger "
                         f"({mp*S_B:.0f} +- {ep*S_B:.0f} ppm for the mean; adopted height {H_ADOPT_PPM:.0f} ppm, adopted K 976 ppm, MAP K {1e6*p['K']:.0f} ppm). "
                         "The manuscript heads the column 'Height or depth' and its note says 'Pulse heights'."))
DIFF.append(dict(sector="17 timed events", quantity="O-C panel of the occultation figure", kind="remark",
                 comment=f"the plotted O-C are relative to the weighted straight line through the 11 pulse mid-times (timing.json: T0 = BTJD {TP['T0']:.5f}, "
                         f"P = {TP['P']:.6f} d), not to the adopted ephemeris ({T0_BTJD:.4f}, {P_D:.5f}); that line lies {min(OMC_SHIFT):+.1f} to {max(OMC_SHIFT):+.1f} min "
                         "from the adopted ephemeris over n = 0 to 31. The column OmC of dbf_epochs.csv holds the plotted values."))
DIFF.append(dict(sector="6 fitted occultations", quantity="depth", kind="remark",
                 comment=f"weighted mean of the six tabulated depths {mo:.1f} +- {eo:.1f} ppm = depth of the MAP model drawn in the figures ({1e6*p['D']:.1f} ppm); "
                         f"the depth adopted in the manuscript is the posterior median, {D_ADOPT_PPM:.0f} ppm"))
say("")
say(f"{len(DIFF)} differences / remarks:")
for d in DIFF:
    say("  ", json.dumps(d))

# ------------------------------------------------------------------------------------------------ dbf_epochs.csv
os.makedirs(OUT, exist_ok=True)
cols = ["Event", "n", "Sector", "Tmid", "e_Tmid", "Amp", "e_Amp", "Flag", "OmC", "Cad", "Product", "Npts", "Order", "rms", "beta", "Share"]
hdr = ["Title: A Self-lensing White Dwarf 123 pc Away: TESS Pulses and Occultations in the Gaia Astrometric Binary TIC 272090787",
       "Authors: Aryg G.",
       "Table: Pulses and occultations of TIC 272090787 in TESS (the table of epochs of the paper; data behind the O-C panel)",
       "File: dbf_epochs.csv; 18 rows. Columns Event to Flag are the values printed in the paper; OmC holds the points of the O-C panel; Cad to",
       "      Share describe the photometry of dbf_photometry.txt. OmC to Share are taken from the light-curve analysis.",
       "Columns:",
       "  Event   type of event: pulse or occultation",
       "  n       orbit number; half-integral for occultations. Ephemeris of mid-pulse: T_n = BJD_TDB 2458488.7591 + 79.60302 n",
       "  Sector  TESS sector",
       "  Tmid    [d]   observed mid-time, BJD_TDB - 2457000, from a chi-square scan of the time of the joint-model shape (amplitude and baseline",
       "                refitted at every shift). Empty for the sector-87 occultation, for which the paper gives no time.",
       "  e_Tmid  [d]   its 1-sigma error: the larger of the delta chi-square = 1 half-width (red noise included) and the scatter of",
       "                injected events recovered in the same sector",
       f"  Amp     [ppm] pulses: amplitude K of the single-epoch fit, i.e. the coefficient of the pulse shape of the best-fit light-curve model normalized to the amplitude",
       f"                parameter K = (2 R_E^2 - R_WD^2)/R_1^2; the peak of that model (b = 0.65) is {S_B:.3f} times this value, and",
       f"                in the adopted solution (b = 0.60) the peak is 1.09 K. Occultations: depth. Shape and time fixed to that model, corrected for dilution.",
       "  e_Amp   [ppm] 1-sigma error of Amp, red noise included",
       "  Flag    0 = used in the fit; 1 = used, compromised epoch (sector 27: scattered light under the pulse; sector 88: the unflagged data end 6.3 hr",
       "          after mid-pulse); 2 = not used in the fit (sector 87: peak of a scattered-light episode, every cadence flagged by QLP;",
       "          depth at the predicted time, measured like the other epochs)",
       f"  OmC     [min] observed minus computed mid-time as plotted in the O-C panel: Tmid minus the weighted straight line through the 11 pulse",
       f"                mid-times, BJD_TDB {TP['T0'] + 2457000.0:.5f} + {TP['P']:.6f} n (for occultations: relative to phase 0.5 of that line). This line",
       f"                differs from the ephemeris of the joint fit given under n by {min(OMC_SHIFT):+.1f} to {max(OMC_SHIFT):+.1f} min. Error bar: e_Tmid x 1440.",
       "  Cad     [s]   cadence of the photometry",
       "  Product SPOC-2min-SAP = SPOC 2-minute simple-aperture photometry; own-FFI-5x5 = aperture photometry (5x5 pixels) on full-frame images",
       "  Npts    number of cadences in the fit window (rows of this event in dbf_photometry.txt)",
       "  Order   order of the polynomial baseline (chosen by the Bayesian information criterion)",
       "  rms     [ppm] rms of the residuals of the epoch",
       "  beta    red-noise factor of the sector and product; the error of every point in dbf_photometry.txt is rms x beta",
       "  Share   share of the target in the aperture flux, used for the dilution correction f = 1 + (F/Fmed - 1)/Share"]
fn = os.path.join(OUT, "dbf_epochs.csv")
with open(fn, "w", newline="\n") as fh:
    for h in hdr:
        fh.write("# " + h + "\n")
    fh.write(",".join(cols) + "\n")
    for r in out_rows:
        fh.write(",".join(str(r[c]) for c in cols) + "\n")
say(f"written {fn}: {len(out_rows)} rows")

# ------------------------------------------------------------------------------------------------ radial velocities
MS_RV = [("2460290.6558", "0.636", "66.579", "0.042"), ("2460337.6832", "0.227", "27.947", "0.042"), ("2460399.5729", "0.004", "49.224", "0.027")]
JIT, CAL = 0.05, 0.05
meta = json.load(open(RVJSON))["meta"]
say("")
say("FEROS radial velocities: manuscript against joint_v4/v02_results.json (meta)")
RVD = []
if abs(meta["jitter"] - JIT) > 1e-12 or abs(meta["calibration_systematic_C"] - CAL) > 1e-12:
    RVD.append(dict(quantity="jitter / calibration term", M=[JIT, CAL], meta=[meta["jitter"], meta["calibration_systematic_C"]]))
rv_rows = []
for i, (bjd, ph, rv, erv) in enumerate(MS_RV):
    b, v, s = meta["bjd"][i], meta["velocities"][i], meta["err_stat_kms"][i]
    ph_m = ((b - T0_BJD) / P_D) % 1.0
    efit_meta = meta["velocity_models"]["C"][i]
    efit = float(np.sqrt(float(erv) ** 2 + JIT ** 2 + CAL ** 2))                 # from the manuscript numbers
    efit_full = float(np.sqrt(s ** 2 + JIT ** 2 + CAL ** 2))
    say(f"  BJD M {bjd}  meta {b:.7f} | phase M {ph}  from the adopted ephemeris {ph_m:.5f} (orbit {int((b - T0_BJD)//P_D)}) | RV M {rv}  meta {v:.5f} | "
        f"stat. error M {erv}  meta {s:.5f} | fit error: sqrt(stat^2 + 0.05^2 + 0.05^2) = {efit_full:.5f}, meta model C {efit_meta:.5f}, from the rounded M error {efit:.5f}")
    for lab, msv, src, nd in (("BJD", bjd, b, 4), ("RV", rv, v, 3), ("statistical error", erv, s, 3), ("phase", ph, ph_m, 3)):
        if rnd(src, nd) != msv:
            RVD.append(dict(row=i + 1, quantity=lab, M=msv, meta=src, meta_rounded=rnd(src, nd)))
    if abs(efit_full - efit_meta) > 1e-9:
        RVD.append(dict(row=i + 1, quantity="fit error (model C)", computed=efit_full, meta=efit_meta))
    if rnd(efit, 3) != rnd(efit_meta, 3):
        RVD.append(dict(row=i + 1, quantity="fit error to 3 decimals", from_rounded_M=rnd(efit, 3), meta=rnd(efit_meta, 3)))
    rv_rows.append((bjd, ph, rv, erv, rnd(efit_meta, 3)))
say(f"  velocity models in meta: " + "; ".join(f"{k}: {[round(x, 5) for x in v]}" for k, v in meta["velocity_models"].items()))
say(f"  meta: jitter {meta['jitter']}, calibration_systematic_C {meta['calibration_systematic_C']}, calibration_systematic_B {meta['calibration_systematic_B']}, "
    f"telluric_correction: {meta['telluric_correction']}")
say(f"  {len(RVD)} differences" + (":" if RVD else ""))
for d in RVD:
    say("    ", json.dumps(d))
hdr = ["Title: A Self-lensing White Dwarf 123 pc Away: TESS Pulses and Occultations in the Gaia Astrometric Binary TIC 272090787",
       "Authors: Aryg G.",
       "Table: Radial velocities of TIC 272090787 from archival FEROS spectra (the velocities given in Section 4.3 of the paper; data behind Figure 3, left)",
       "File: dbf_rv.csv; 3 rows, values as printed in the paper",
       "Columns:",
       "  BJD      [d]    Barycentric Julian Date (TDB) of the observation",
       f"  Phase           orbital phase from T_n = BJD_TDB {T0_BJD:.4f} + {P_D:.5f} n; phase zero is mid-pulse (white dwarf in front)",
       "  RV       [km/s] radial velocity, on the scale of the synthetic template",
       "  e_RV     [km/s] statistical error",
       f"  e_RVfit  [km/s] error used in the orbit fit: e_RV with {JIT:.2f} km/s (stellar jitter) and {CAL:.2f} km/s (wavelength calibration) added in quadrature"]
fn = os.path.join(OUT, "dbf_rv.csv")
with open(fn, "w", newline="\n") as fh:
    for h in hdr:
        fh.write("# " + h + "\n")
    fh.write("BJD,Phase,RV,e_RV,e_RVfit\n")
    for r in rv_rows:
        fh.write(",".join(r) + "\n")
say(f"written {fn}: {len(rv_rows)} rows")

json.dump(dict(epochs=DIFF, rv=RVD, weighted_mean_pulse_amp=[mp, ep], weighted_mean_occ6_depth=[mo, eo], S_b=S_B,
               recomputed={str(k): v for k, v in REC.items()}), open(os.path.join(HERE, "a2_differences.json"), "w"), indent=1, default=float)
ch, new_, gone = compare_fingerprints(fp0, fingerprint())
say(f"analysis folders (lightcurve, lightcurve_v2, joint_v4) after the run: {len(ch)} changed, {len(new_)} new, {len(gone)} removed files")
open(os.path.join(HERE, "a2_build_epochs_rv.log.txt"), "w").write("\n".join(LOG) + "\n")

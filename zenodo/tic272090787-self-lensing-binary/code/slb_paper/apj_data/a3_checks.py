"""Checks of the exported "data behind the figures" files.  Everything in (a)-(d) is computed from the exported files alone.

 (a) number of points per event and in total; all 18 events present
 (b) the exported points re-binned and compared with ../lightcurve/folded_pulse_binned.csv and folded_occultation_binned.csv
     (the tables written by s13_figures.py together with fig_folded): once on the abscissa of the figures (dtFig) and once on
     the adopted ephemeris (dtEph; occultations with and without the adopted occultation offset)
 (c) weighted mean in-event minus out-of-event level for the pulses and for the six fitted occultations
 (d) dbf_photometry.txt read back with astropy.io.ascii (formats "mrt" and "cds") and by slicing the bytes listed in its own
     header, compared with dbf_photometry.csv
 (e) units and dilution convention: the exported flux against the SPOC 2-minute files read directly with astropy.io.fits
     (sectors 6, 11, 12) and against the aperture fluxes of the full-frame-image photometry (project loader, read only)
Outputs (this folder): a3_checks.log.txt, a3_checks.json
Run:  /PROJECT_ROOT/.venv/bin/python -I a3_checks.py
"""
import sys, os, json, glob, re, warnings
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apj_common import *
fp0 = fingerprint()
block_fits_writes()
import numpy as np
import pandas as pd
from astropy.io import ascii as aio
from astropy.io import fits

LOG = []; RES = {}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.append(s)


MRT = os.path.join(OUT, "dbf_photometry.txt"); CSV = os.path.join(OUT, "dbf_photometry.csv")
df = pd.read_csv(CSV, comment="#")
ep = pd.read_csv(os.path.join(OUT, "dbf_epochs.csv"), comment="#", dtype={"Tmid": str, "e_Tmid": str}, keep_default_na=False)
rv = pd.read_csv(os.path.join(OUT, "dbf_rv.csv"), comment="#")
SUM = json.load(open(os.path.join(HERE, "a1_build_summary.json")))

# =========================================================================================================== (a)
say("(a) points per event  [event, n, sector: points | flag | cadence | product | window in h from mid-event as plotted]")
g = df.groupby(["Event", "n", "Sector"], sort=False)
cnt = []
for (ev, n, sec), d in g:
    e = ep[ep.Sector == sec].iloc[0]
    assert e.Event == ev and float(e.n) == n and int(e.Npts) == len(d) and int(e.Flag) == int(d.Flag.iloc[0]) and d.Flag.nunique() == 1
    assert d.Cad.nunique() == 1 and d.Product.nunique() == 1 and d.e_Flux.nunique() == 1 and d.Share.nunique() == 1
    cnt.append(dict(event=ev, n=float(n), sector=int(sec), n_points=int(len(d)), flag=int(d.Flag.iloc[0]), cadence_s=int(d.Cad.iloc[0]), product=d.Product.iloc[0]))
    say(f"    {ev:11s} n={n:4.1f} S{sec:<2d}: {len(d):5d} | flag {int(d.Flag.iloc[0])} | {int(d.Cad.iloc[0]):3d} s | {d.Product.iloc[0]:13s} | {d.dtFig.min():+7.2f} .. {d.dtFig.max():+7.2f}")
secs = [c["sector"] for c in cnt]
npul = sum(c["event"] == "pulse" for c in cnt); nocc = sum(c["event"] == "occultation" for c in cnt)
tot_p = int((df.Event == "pulse").sum()); tot_o = int((df.Event == "occultation").sum())
ok_a = (secs == SECTORS_MS and npul == 11 and nocc == 7 and len(df) == sum(c["n_points"] for c in cnt)
        and sorted(c["sector"] for c in cnt if c["flag"] == 1) == [27, 88] and [c["sector"] for c in cnt if c["flag"] == 2] == [87])
say(f"    events: {len(cnt)} ({npul} pulses, {nocc} occultations); sectors in the order of the manuscript table: {secs == SECTORS_MS}; "
    f"points: {len(df)} in total = {tot_p} (pulses) + {tot_o} (occultations; {int(((df.Event == 'occultation') & (df.Flag != 2)).sum())} in the six fitted epochs); "
    f"flags 1: sectors {sorted(c['sector'] for c in cnt if c['flag'] == 1)}, flag 2: sectors {[c['sector'] for c in cnt if c['flag'] == 2]}  -> {'OK' if ok_a else 'PROBLEM'}")
RES["a"] = dict(per_event=cnt, total=int(len(df)), pulses=tot_p, occultations=tot_o, ok=bool(ok_a))


# =========================================================================================================== (b)
def binned(x, y, w, edges):                              # s13_figures.py, binned()
    i = np.digitize(x, edges) - 1
    xc, yb, eb, nb = [], [], [], []
    for k in range(len(edges) - 1):
        m = i == k
        if m.sum() < 2:
            continue
        ww = w[m]
        xc.append(0.5 * (edges[k] + edges[k + 1])); yb.append(np.sum(ww * y[m]) / np.sum(ww)); eb.append(1 / np.sqrt(np.sum(ww))); nb.append(int(m.sum()))
    return np.array(xc), np.array(yb), np.array(eb), np.array(nb)


def fold(d, xcol, width_h, shift_h=0.0):                 # s13_figures.py, folded()
    X = d[xcol].values - shift_h; Wt = 1.0 / d.e_Flux.values ** 2
    edges = np.arange(-12 - width_h / 2, 12 + width_h, width_h)
    xs, ys, es, ns = binned(X, d.Flux.values, Wt, edges)
    _, ms, _, _ = binned(X, d.Model.values, Wt, edges)
    return pd.DataFrame(dict(hours_from_mid_event=xs, flux_ppm=ys, err_ppm=es, n_points=ns, model_ppm=ms))


def compare(mine, ref, label):
    if len(mine) != len(ref) or np.max(np.abs(mine.hours_from_mid_event.values - ref.hours_from_mid_event.values)) > 1e-4:
        say(f"    {label}: bin grids differ ({len(mine)} against {len(ref)} bins)"); return dict(label=label, grid_differs=True)
    dfl = mine.flux_ppm.values - ref.flux_ppm.values
    i = int(np.argmax(np.abs(dfl)))
    out = dict(label=label, n_bins=int(len(ref)), max_abs_flux_ppm=float(np.max(np.abs(dfl))), at_hours=float(ref.hours_from_mid_event.values[i]),
               rms_flux_ppm=float(np.sqrt(np.mean(dfl ** 2))), max_abs_err_ppm=float(np.max(np.abs(mine.err_ppm.values - ref.err_ppm.values))),
               max_abs_model_ppm=float(np.max(np.abs(mine.model_ppm.values - ref.model_ppm.values))),
               bins_with_other_n=int(np.sum(mine.n_points.values != ref.n_points.values)), median_bin_err_ppm=float(np.median(ref.err_ppm.values)))
    inb = np.abs(mine.hours_from_mid_event.values) < 9         # as in s13_figures.py (bin centres in floating point)
    out["chi2_resid_9h"] = float(np.sum(((mine.flux_ppm.values - mine.model_ppm.values) / mine.err_ppm.values)[inb] ** 2)); out["nbin_9h"] = int(inb.sum())
    say(f"    {label}: {out['n_bins']} bins; largest |difference| flux {out['max_abs_flux_ppm']:.4f} ppm (at {out['at_hours']:+.2f} h; rms {out['rms_flux_ppm']:.4f}), "
        f"error {out['max_abs_err_ppm']:.4f} ppm, model {out['max_abs_model_ppm']:.4f} ppm; bins with a different number of points: {out['bins_with_other_n']}; "
        f"chi2 of (data - model) within 9 h: {out['chi2_resid_9h']:.1f} / {out['nbin_9h']} bins")
    return out


say("")
say("(b) exported points re-binned as in s13_figures.py (weights 1/e_Flux^2; pulses 20-min bins, 11 epochs; occultations 30-min bins, the six fitted epochs)")
FP = pd.read_csv(os.path.join(LC, "folded_pulse_binned.csv")); FO = pd.read_csv(os.path.join(LC, "folded_occultation_binned.csv"))
dp = df[df.Event == "pulse"]; do = df[(df.Event == "occultation") & (df.Flag != 2)]
OFF_H = OCC_OFFSET_ADOPT_MIN / 60.0
RES["b"] = dict(
    fig_pulse=compare(fold(dp, "dtFig", 1 / 3), FP, "pulses, abscissa of the figures (dtFig)        "),
    fig_occ=compare(fold(do, "dtFig", 0.5), FO, "occultations, abscissa of the figures (dtFig)  "),
    eph_pulse=compare(fold(dp, "dtEph", 1 / 3), FP, "pulses, adopted ephemeris (dtEph)              "),
    eph_occ_offset=compare(fold(do, "dtEph", 0.5, OFF_H), FO, f"occultations, adopted ephemeris + {OCC_OFFSET_ADOPT_MIN:.1f} min    "),
    eph_occ_phase_half=compare(fold(do, "dtEph", 0.5), FO, "occultations, adopted ephemeris, phase 0.5     "))
say(f"    (s13_figures.log.txt quotes chi2 = 32.3 / 54 bins for the pulse and 24.9 / 35 bins for the occultation on the abscissa of the figures;"
    f" the printing precision of folded_*_binned.csv is 6 significant digits)")
say(f"    median error of a bin: {RES['b']['fig_pulse']['median_bin_err_ppm']:.0f} ppm (pulse), {RES['b']['fig_occ']['median_bin_err_ppm']:.0f} ppm (occultation)")

# =========================================================================================================== (c)
say("")
IN_H, OUT_LO, OUT_HI = 2.0, 3.0, 12.0
say(f"(c) weighted mean level in the event (|dt| < {IN_H} h) minus out of the event ({OUT_LO} h < |dt| < {OUT_HI} h); weights 1/e_Flux^2; the same statistic of the Model column in brackets")


def inout(d, xcol="dtFig", shift=0.0):
    x = np.abs(d[xcol].values - shift); w = 1 / d.e_Flux.values ** 2
    i = x < IN_H; o = (x > OUT_LO) & (x < OUT_HI)
    f = lambda v, m: float(np.sum(w[m] * v[m]) / np.sum(w[m]))
    return (f(d.Flux.values, i) - f(d.Flux.values, o), float(np.sqrt(1 / np.sum(w[i]) + 1 / np.sum(w[o]))), f(d.Model.values, i) - f(d.Model.values, o), int(i.sum()), int(o.sum()))


per = []
for (ev, n, sec), d in g:
    a, ea, mo_, ni, no = inout(d)
    per.append(dict(event=ev, n=float(n), sector=int(sec), in_minus_out_ppm=a, err_ppm=ea, model_ppm=mo_, n_in=ni, n_out=no))
    say(f"    {ev:11s} n={n:4.1f} S{sec:<2d}: {a:+8.1f} +- {ea:5.1f} ppm   [model {mo_:+8.1f}]   ({ni} / {no} points)")
comb = {}
for lab, d, xc, sh in (("11 pulses (dtFig)", dp, "dtFig", 0.0), ("9 pulses without sectors 27 and 88 (dtFig)", dp[dp.Flag == 0], "dtFig", 0.0),
                       ("6 fitted occultations (dtFig)", do, "dtFig", 0.0), ("7 occultations with sector 87 (dtFig)", df[df.Event == "occultation"], "dtFig", 0.0),
                       ("11 pulses (dtEph)", dp, "dtEph", 0.0), (f"6 fitted occultations (dtEph - {OCC_OFFSET_ADOPT_MIN:.1f} min)", do, "dtEph", OFF_H),
                       ("6 fitted occultations (dtEph, phase 0.5)", do, "dtEph", 0.0)):
    a, ea, mo_, ni, no = inout(d, xc, sh)
    comb[lab] = dict(in_minus_out_ppm=a, err_ppm=ea, model_ppm=mo_, n_in=ni, n_out=no)
    say(f"    {lab:46s}: {a:+8.1f} +- {ea:5.1f} ppm   [model {mo_:+8.1f}]   ({ni} / {no} points)")
# least-squares scale of the Model column (all points of the windows)
sc = {}
for lab, d in (("pulses", dp), ("six fitted occultations", do)):
    w = 1 / d.e_Flux.values ** 2
    s_ = float(np.sum(w * d.Flux.values * d.Model.values) / np.sum(w * d.Model.values ** 2)); es_ = float(1 / np.sqrt(np.sum(w * d.Model.values ** 2)))
    sc[lab] = (s_, es_)
say(f"    weighted least-squares scale of the Model column onto Flux: pulses {sc['pulses'][0]:.4f} +- {sc['pulses'][1]:.4f} "
    f"(x {SUM['map_model']['H_ppm']:.1f} = {sc['pulses'][0]*SUM['map_model']['H_ppm']:.0f} ppm height), occultations {sc['six fitted occultations'][0]:.4f} +- "
    f"{sc['six fitted occultations'][1]:.4f} (x {SUM['map_model']['D_ppm']:.1f} = {sc['six fitted occultations'][0]*SUM['map_model']['D_ppm']:.0f} ppm depth)")
RES["c"] = dict(in_h=IN_H, out_h=[OUT_LO, OUT_HI], per_event=per, combined=comb, model_scale=sc)

# =========================================================================================================== (d)
say("")
say("(d) dbf_photometry.txt read back")
num = ["n", "Sector", "Cad", "Share", "BJD", "dtEph", "dtFig", "Flux", "e_Flux", "Model", "Flag"]
RES["d"] = {}
for fmt in ("mrt", "cds"):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        t = aio.read(MRT, format=fmt)
    same_cols = list(t.colnames) == list(df.columns)
    nrow = len(t)
    maxd = {c: float(np.max(np.abs(np.asarray(t[c], float) - df[c].values.astype(float)))) for c in num} if same_cols and nrow == len(df) else None
    strs = bool(np.all(np.asarray(t["Event"]).astype(str) == df.Event.values) and np.all(np.asarray(t["Product"]).astype(str) == df.Product.values)) if maxd else False
    units = {c: (str(t[c].unit) if t[c].unit is not None else "---") for c in t.colnames}
    masked = int(sum(int(np.sum(getattr(t[c], "mask", np.zeros(len(t), bool)))) for c in t.colnames))
    ok = bool(same_cols and nrow == len(df) and maxd and max(maxd.values()) == 0.0 and strs and masked == 0)
    RES["d"][fmt] = dict(columns_identical=same_cols, n_rows=nrow, max_abs_difference=maxd, strings_identical=strs, units=units, masked_values=masked,
                         warnings=[str(w.message) for w in wl], ok=ok)
    say(f"    astropy.io.ascii.read(format='{fmt}'): {nrow} rows, {len(t.colnames)} columns {t.colnames}")
    say(f"       same column names as the CSV: {same_cols}; largest |difference| over all numerical columns: {max(maxd.values()) if maxd else 'n/a'}; "
        f"string columns identical: {strs}; masked values: {masked}; warnings: {len(wl)}  -> {'OK' if ok else 'PROBLEM'}")
    say(f"       units read back: {units}")
    for w in wl:
        say("       warning:", str(w.message)[:200])
# independent: slice the bytes given in the header
L = open(MRT).read().split("\n")
if L[-1] == "":
    L = L[:-1]
i0 = [i for i, l in enumerate(L) if l.startswith("Byte-by-byte Description of file:")][0]
seps = [i for i, l in enumerate(L) if l.startswith("------")]
colblock = L[seps[seps.index(i0 + 1) + 1] + 1: seps[seps.index(i0 + 1) + 2]]
spec = []
for l in colblock:
    mo_ = re.match(r"\s*(?:(\d+)\s*-\s*)?(\d+)\s+([AIFE][\d.]+)\s+(\S+)\s+(\S+)\s+(.*)$", l)
    if mo_ and not l.startswith(" " * 20):
        a, b = mo_.group(1), mo_.group(2)
        spec.append((int(a or b), int(b), mo_.group(3), mo_.group(4), mo_.group(5)))
data = L[seps[-1] + 1:]
labels = [s[4] for s in spec]
bad = 0; maxd2 = 0.0
gaps_ok = all(spec[i + 1][0] == spec[i][1] + 2 for i in range(len(spec) - 1))
if labels == list(df.columns) and len(data) == len(df):
    for (a, b, fmt_, un, lab) in spec:
        col = [l[a - 1:b] for l in data]
        wdt = int(re.match(r"[AIFE](\d+)", fmt_).group(1))
        assert wdt == b - a + 1, (lab, fmt_, a, b)
        if fmt_[0] == "A":
            bad += int(np.sum(np.array([c.strip() for c in col]) != df[lab].values.astype(str)))
        else:
            maxd2 = max(maxd2, float(np.max(np.abs(np.array(col, float) - df[lab].values.astype(float)))))
    blanks_ok = all(all(l[s[1]] == " " for s in spec[:-1]) for l in data)        # one blank between the columns
else:
    bad = -1; blanks_ok = False
line_len = sorted({len(l) for l in data}); head_max = max(len(l) for l in L[:seps[-1] + 1])
ok_bytes = bool(bad == 0 and maxd2 == 0.0 and gaps_ok and blanks_ok and line_len == [spec[-1][1]] and head_max <= 80)
say(f"    byte slicing from the file's own Byte-by-byte block: {len(spec)} columns {labels}; widths agree with the formats; one blank between columns: {blanks_ok}; "
    f"data lines of {line_len} bytes (last byte in the description: {spec[-1][1]}); header lines <= {head_max} characters; "
    f"string mismatches {bad}; largest numerical |difference| to the CSV {maxd2}  -> {'OK' if ok_bytes else 'PROBLEM'}")
say("    header keys: " + " | ".join(l[:60] for l in L[:6] if re.match(r"(Title|Authors|Table):", l)))
RES["d"]["bytes"] = dict(n_columns=len(spec), labels=labels, formats=[s[2] for s in spec], units=[s[3] for s in spec], line_length=line_len, ok=ok_bytes,
                         n_header_lines=seps[-1] + 1, n_data_lines=len(data), nonascii=int(sum(any(ord(ch) > 127 for ch in l) for l in L)))
say(f"    non-ASCII characters in the file: {RES['d']['bytes']['nonascii']} lines; tabs: {sum(chr(9) in l for l in L)} lines")
# internal consistency of the time columns
teph = T0_BJD + P_D * df.n.values
d1 = float(np.max(np.abs((df.BJD.values - teph) * 24 - df.dtEph.values)))
dd = (df.dtEph - df.dtFig) * 60
spread = float(dd.groupby([df.Event, df.n]).agg(lambda v: v.max() - v.min()).max())
say(f"    internal consistency: |(BJD - T_n) x 24 - dtEph| <= {d1:.1e} h; spread of dtEph - dtFig within an event <= {spread:.1e} min (print precision 1e-5 h = 6e-4 min)")
RES["d"]["consistency"] = dict(max_abs_dtEph_from_BJD_h=d1, max_spread_dtEph_minus_dtFig_min=spread)

# =========================================================================================================== (e)
say("")
say("(e) units and dilution convention")
say("    Flux, e_Flux, Model: parts per million of the flux of the target alone (dilution corrected), relative to the sector median; Flux = 1e6 (f - B),")
say("    f = 1 + (F/Fmed - 1)/Share, B = polynomial baseline of the epoch (subtracted, not divided out).  A depth quoted in the diluted aperture flux is Share x smaller.")
chk = []
for sec in (6, 11, 12):
    fn = glob.glob(os.path.join(LC, "cache", "spoc2min", f"tess*-s{sec:04d}-0000000272090787-*-s_lc.fits"))[0]
    with fits.open(fn, mode="readonly") as h:
        dd_ = h[1].data
        tt = np.array(dd_["TIME"], float); sap = np.array(dd_["SAP_FLUX"], float); q = np.array(dd_["QUALITY"], int); crowd = float(h[1].header["CROWDSAP"])
    okq = (q == 0) & np.isfinite(sap) & np.isfinite(tt)
    d = df[df.Sector == sec]; e = ep[ep.Sector == sec].iloc[0]
    tb = tt[okq] + 2457000.0
    j = np.searchsorted(tb, d.BJD.values).clip(1, len(tb) - 1)
    j = np.where(np.abs(tb[j] - d.BJD.values) < np.abs(tb[j - 1] - d.BJD.values), j, j - 1)
    dtmax = float(np.max(np.abs(tb[j] - d.BJD.values)) * 86400)
    med = np.median(sap[okq])
    x = d.dtFig.values / 24.0
    res = {}
    for lab, share in (("with", float(d.Share.iloc[0])), ("without", 1.0)):
        f_ = 1 + (sap[okq][j] / med - 1) / share
        B = f_ - d.Flux.values * 1e-6                           # must be a polynomial of the tabulated order
        co = np.polyfit(x, B, int(e.Order))
        res[lab] = float(1e6 * np.std(B - np.polyval(co, x)))
        # the normalising median differs (here: all cadences with zero SPOC quality word; analysis: QLP-flagged cadences removed as well),
        # which leaves (ratio of the medians - 1) x Flux: fit that term together with the polynomial
        X = np.column_stack([np.vander(x, int(e.Order) + 1), d.Flux.values * 1e-6])
        cc, *_ = np.linalg.lstsq(X, B, rcond=None)
        res[lab + "_k"] = float(cc[-1]); res[lab + "_rms_k"] = float(1e6 * np.std(B - X @ cc))
    chk.append(dict(sector=sec, crowdsap_header=crowd, share_in_file=float(d.Share.iloc[0]), time_match_s=dtmax, order=int(e.Order),
                    rms_not_polynomial_ppm_with_share=res["with"], rms_not_polynomial_ppm_without_share=res["without"],
                    median_ratio_minus_1=res["with_k"], rms_after_median_term_ppm=res["with_rms_k"], rms_after_median_term_without_share_ppm=res["without_rms_k"],
                    scale_term_without_share=res["without_k"]))
    say(f"    sector {sec:2d}, SPOC 2-min file read directly: CROWDSAP {crowd:.8f} (Share in the table {float(d.Share.iloc[0]):.5f}); cadences matched within {dtmax:.2f} s; "
        f"f - Flux/1e6 is a polynomial of order {int(e.Order)} to {res['with']:.4f} ppm rms with the dilution correction, {res['without']:.1f} ppm without it; "
        f"allowing for the different normalising median (ratio - 1 = {res['with_k']:+.1e}) the rms is {res['with_rms_k']:.4f} ppm "
        f"[without the correction the same fit needs a flux scale of {1 + res['without_k']:.4f} = Share]")
RES["e"] = dict(spoc_direct=chk)
# full-frame-image photometry: aperture fluxes through the project loader (read only)
sys.path.insert(0, LC)
import slb_data as D
ffi = []
for c in cnt:
    if c["product"] != "own-FFI-5x5":
        continue
    sec = c["sector"]; d = df[df.Sector == sec]; e = ep[ep.Sector == sec].iloc[0]
    s = D.series(sec, "own_ap5", qlp_mask=(sec != 87))
    gd = s["good"]; tb = s["t"][gd] + 2457000.0; raw = s["raw"][gd]
    j = np.searchsorted(tb, d.BJD.values).clip(1, len(tb) - 1)
    j = np.where(np.abs(tb[j] - d.BJD.values) < np.abs(tb[j - 1] - d.BJD.values), j, j - 1)
    x = d.dtFig.values / 24.0
    res = {}
    for lab, share in (("with", float(d.Share.iloc[0])), ("without", 1.0)):
        B = 1 + (raw[j] / np.median(raw) - 1) / share - d.Flux.values * 1e-6
        res[lab] = float(1e6 * np.std(B - np.polyval(np.polyfit(x, B, int(e.Order)), x)))
    ffi.append(dict(sector=sec, share_in_file=float(d.Share.iloc[0]), share_loader=float(s["share"]), time_match_s=float(np.max(np.abs(tb[j] - d.BJD.values)) * 86400),
                    rms_with=res["with"], rms_without=res["without"]))
say(f"    full-frame-image events ({len(ffi)}): f - Flux/1e6 is a polynomial of the tabulated order to <= {max(r['rms_with'] for r in ffi):.4f} ppm rms with "
    f"f = 1 + (F/Fmed - 1)/Share, and {min(r['rms_without'] for r in ffi):.0f} to {max(r['rms_without'] for r in ffi):.0f} ppm without the correction; "
    f"|Share(table) - share(analysis)| <= {max(abs(r['share_in_file'] - r['share_loader']) for r in ffi):.1e}; cadences matched within {max(r['time_match_s'] for r in ffi):.3f} s")
RES["e"]["ffi_loader"] = ffi
say(f"    share of the target: {df.Share.min():.4f} .. {df.Share.max():.4f} (correction of {100*(1/df.Share.max()-1):.1f} to {100*(1/df.Share.min()-1):.1f} per cent); "
    f"e_Flux {df.e_Flux.min():.0f} .. {df.e_Flux.max():.0f} ppm per point, red-noise factor {ep.beta.min():.2f} .. {ep.beta.max():.2f} included; "
    f"e_Flux = rms x beta of dbf_epochs.csv to <= {float(np.max(np.abs(ep.rms.values * ep.beta.values - np.array([df[df.Sector == s_].e_Flux.iloc[0] for s_ in ep.Sector])))):.2f} ppm (rounded factors)")
say(f"    Model column: maximum {df.Model.max():.2f} ppm, minimum {df.Model.min():.2f} ppm (cadence-averaged; instantaneous MAP values {SUM['map_model']['H_ppm']:.2f} and -{SUM['map_model']['D_ppm']:.2f})")

# small files
say("")
say("dbf_epochs.csv:"); say(ep.to_string(index=False))
say("dbf_rv.csv:"); say(rv.to_string(index=False))
ph = ((rv.BJD.values - T0_BJD) / P_D) % 1
say(f"    phases recomputed from the adopted ephemeris: {np.round(ph, 4).tolist()}; e_RVfit from e_RV: {np.round(np.sqrt(rv.e_RV.values**2 + 0.05**2 + 0.05**2), 4).tolist()}")
omc = [(float(r.Tmid) - (T0_BTJD + P_D * float(r.n))) * 1440 for r in ep.itertuples() if r.Tmid != ""]
say("    O-C of the tabulated mid-times against the adopted ephemeris (min; occultations relative to phase 0.5): " + ", ".join(f"{v:+.1f}" for v in omc))

ch, new_, gone = compare_fingerprints(fp0, fingerprint())
say("")
say(f"analysis folders (lightcurve, lightcurve_v2, joint_v4) after the run: {len(ch)} changed, {len(new_)} new, {len(gone)} removed files")
json.dump(RES, open(os.path.join(HERE, "a3_checks.json"), "w"), indent=1, default=float)
open(os.path.join(HERE, "a3_checks.log.txt"), "w").write("\n".join(LOG) + "\n")

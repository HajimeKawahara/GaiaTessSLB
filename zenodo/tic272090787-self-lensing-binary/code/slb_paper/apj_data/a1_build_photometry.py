"""Data behind the figures, part 1: the detrended photometry of the 18 events.

  /PROJECT_ROOT/ms/slb_apj/data/dbf_photometry.txt   AAS machine-readable table (written with astropy.io.ascii, format "mrt")
  /PROJECT_ROOT/ms/slb_apj/data/dbf_photometry.csv   the same rows as CSV with a commented header
  a1_build_summary.json (this folder)                          per-event quantities used for the header notes and by a3_checks.py

The points are rebuilt with the project's own code exactly as s13_figures.py does (J.build(exclude=[]) and its detrend():
baseline = per-epoch polynomial fitted together with the joint MAP model of configuration b_aRprior), and the rebuild is
required to reproduce ../lightcurve/detrended_points.csv (the table written when the figures were drawn) to the printing
precision of that file before anything is written.  Nothing outside apj_data and ms/slb_apj/data is written.
Run:  /PROJECT_ROOT/.venv/bin/python -I a1_build_photometry.py
"""
import sys, os, json, io, textwrap
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apj_common import *
fp0 = fingerprint()
block_fits_writes()
sys.path.insert(0, LC)
import numpy as np
import pandas as pd
import astropy
from astropy.table import Table, Column
from astropy.io import ascii as aio
from astropy import units as u
from astropy.units import cds
import slb_data as D, slb_fit as F, slb_model as M, slb_joint as J

LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.append(s)


# ------------------------------------------------------------------------------------------- rebuild as in s13_figures.py
JF = json.load(open(os.path.join(LC, "joint_fit.json")))
th = np.array([JF["b_aRprior"]["map"][k] for k in J.NAMES])
p = J.unpack(th, "aR")
tab = F.table()
data = J.build(exclude=[])


def tcen(e):                                             # s13_figures.py, tcen()
    return p["T_ref"] + (e.epoch - J.N_REF) * p["P"] if e.kind == "pulse" else p["T_ref"] + (e.epoch - 0.5 - J.N_REF) * p["P"] + p["dt_oc"]


def inst_model(kind, dt_d):                              # s13_figures.py, inst_model()
    if kind == "pulse":
        z = np.sqrt((dt_d / p["tau_p"]) ** 2 + p["b"] ** 2)
        return p["K"] * tab.shape(z, p["K"], p["u1"], p["u2"])
    z = np.sqrt((dt_d / p["tau_o"]) ** 2 + p["bo"] ** 2)
    return -p["D"] * M.disc_overlap_fraction(z, J.RWD)


def detrend(e):                                          # s13_figures.py, detrend(); the baseline is returned as well
    tc = tcen(e)
    off = M.subsample_offsets(e.exp_d)
    m = inst_model(e.kind, (e.t[:, None] + off[None, :] - tc).ravel()).reshape(len(e.t), -1).mean(axis=1)
    base = e.Q @ (e.Q.T @ (e.y - m))
    return e.t - tc, e.y - base, m, base


T0_MAP = p["T_ref"] - J.N_REF * p["P"]
OFF_MAP_MIN = (p["dt_oc"] - 0.5 * p["P"]) * 1440
say(f"astropy {astropy.__version__}, numpy {np.__version__}, pandas {pd.__version__}")
say(f"model drawn in the figures = MAP of b_aRprior: T0 = BTJD {T0_MAP:.6f}, P = {p['P']:.7f} d, pulse height {1e6*p['H']:.2f} ppm, K {1e6*p['K']:.2f} ppm, "
    f"S(b) = {p['H']/p['K']:.4f}, occultation depth {1e6*p['D']:.2f} ppm, occultation {OFF_MAP_MIN:.2f} min after phase 0.5 (light travel {J.LTT_D*1440:.2f} min included)")
say(f"adopted in the manuscript: T_n = BJD_TDB {T0_BJD:.4f} + {P_D:.5f} n, pulse height {H_ADOPT_PPM:.0f} ppm, depth {D_ADOPT_PPM:.0f} ppm")

PROD = {"s2_sap": "SPOC-2min-SAP", "own_ap5": "own-FFI-5x5"}
STORED = pd.read_csv(os.path.join(LC, "detrended_points.csv"))
ET = pd.read_csv(os.path.join(LC, "epochs_table.csv"))
rows = []; summ = []
worst = dict(bjd_s=0.0, hours=0.0, flux_rel=0.0, flux_abs=0.0, err=0.0, model=0.0)
for e in data:
    dt, yd, m, base = detrend(e)
    s = STORED[(STORED.kind == e.kind) & (STORED.epoch == e.epoch)]
    et = ET[(ET.kind == e.kind) & (ET.epoch == e.epoch)].iloc[0]
    if len(s) != len(dt):
        raise SystemExit(f"rebuild has {len(dt)} points, detrended_points.csv has {len(s)} for {e.kind} {e.epoch}")
    # reproduction of the stored table (bjd %.6f, hours %.5f, others %.6g)
    worst["bjd_s"] = max(worst["bjd_s"], float(np.max(np.abs(s.bjd_tdb.values - (e.t + 2457000.0))) * 86400))
    worst["hours"] = max(worst["hours"], float(np.max(np.abs(s.hours_from_mid_event.values - dt * 24))))
    worst["flux_abs"] = max(worst["flux_abs"], float(np.max(np.abs(s.flux_ppm.values - 1e6 * yd))))
    worst["flux_rel"] = max(worst["flux_rel"], float(np.max(np.abs(s.flux_ppm.values - 1e6 * yd) / np.maximum(np.abs(1e6 * yd), 1.0))))
    worst["err"] = max(worst["err"], float(np.max(np.abs(s.err_ppm.values - 1e6 * e.sig))))
    worst["model"] = max(worst["model"], float(np.max(np.abs(s.model_ppm.values - 1e6 * m))))
    assert e.product in PROD and D.LABEL[e.product] == et["product"] == s["product"].iloc[0]
    assert int(et.sector) == e.sector and int(et.n_points) == len(dt) and int(et.baseline_order) == e.order
    cad = int(round(e.exp_d * 86400))
    assert cad == int(et.cadence_s)
    assert abs(e.share - et.dilution_share) < 1e-8 and abs(1e6 * e.sw - et.rms_ppm) < 1e-3 and abs(e.beta - et.beta) < 1e-6
    tc = tcen(e)
    te = t_ephem_btjd(e.epoch)
    # cadences of the fit window rejected by the 5-sigma clipping of the baseline + template fit (slb_fit.local_fit)
    ser = D.series(e.sector, e.product, qlp_mask=((e.kind, e.epoch) != ("occ", 27.5)))
    tg = ser["t"][ser["good"]]; fg = ser["f"][ser["good"]]
    n_win = int(((tg > e.tc_nom + e.lo) & (tg < e.tc_nom + e.hi) & np.isfinite(fg)).sum())
    n_clip = n_win - len(dt)
    assert n_clip >= 0
    kind = "pulse" if e.kind == "pulse" else "occultation"
    fl = flag_of(e.kind, e.sector)
    for i in range(len(dt)):
        rows.append((kind, e.epoch, e.sector, cad, PROD[e.product], e.share, e.t[i] + 2457000.0, (e.t[i] - te) * 24, dt[i] * 24,
                     1e6 * yd[i], 1e6 * e.sig, 1e6 * m[i], fl))
    summ.append(dict(event=kind, n=float(e.epoch), sector=int(e.sector), cadence_s=cad, exp_d=float(e.exp_d), product=PROD[e.product],
                     product_internal=e.product, n_points=int(len(dt)), baseline_order=int(e.order), rms_ppm=float(1e6 * e.sw), beta=float(e.beta),
                     err_ppm=float(1e6 * e.sig), share=float(e.share), tc_fig_btjd=float(tc), t_ephem_btjd=float(te),
                     tfig_minus_teph_min=float((tc - te) * 1440), baseline_minus1_min_ppm=float(1e6 * (base.min() - 1)),
                     baseline_minus1_max_ppm=float(1e6 * (base.max() - 1)), window_h=[float(dt.min() * 24), float(dt.max() * 24)], flag=fl,
                     n_clipped_5sigma=n_clip, window_lo_d=float(e.lo), window_hi_d=float(e.hi), tc_nominal_btjd=float(e.tc_nom),
                     camera=int(e.camera), ccd=int(e.ccd)))
say(f"rebuild against ../lightcurve/detrended_points.csv ({len(STORED)} rows): largest differences  BJD {worst['bjd_s']:.3f} s, hours {worst['hours']:.1e}, "
    f"flux {worst['flux_abs']:.4f} ppm (relative {worst['flux_rel']:.1e}), error {worst['err']:.4f} ppm, model {worst['model']:.4f} ppm")
# the stored file is printed with %.6f d, %.5f h and %.6g: allow half a unit of the last printed digit (6 significant digits)
if not (worst["bjd_s"] < 0.05 and worst["hours"] < 6e-6 and worst["flux_rel"] < 6e-6 and worst["err"] < 6e-3 and worst["model"] < 6e-3):
    raise SystemExit("the rebuild does NOT reproduce detrended_points.csv to its printing precision - nothing written")
if len(rows) != len(STORED) or len(summ) != 18 or sorted(x["sector"] for x in summ) != sorted(SECTORS_MS):
    raise SystemExit("event list differs from the manuscript")

cols = ["Event", "n", "Sector", "Cad", "Product", "Share", "BJD", "dtEph", "dtFig", "Flux", "e_Flux", "Model", "Flag"]
df = pd.DataFrame(rows, columns=cols)
DEC = dict(n=1, Share=5, BJD=7, dtEph=5, dtFig=5, Flux=2, e_Flux=2, Model=2)
for c, d in DEC.items():
    df[c] = np.round(df[c].values.astype(float), d) + 0.0            # + 0.0: no negative zeros in the output
# order: by event in time, points in time (already so); make it explicit
df = df.sort_values(["BJD"], kind="stable").reset_index(drop=True)
assert np.all(np.diff(df.BJD.values) > 0)

# ------------------------------------------------------------------------------------------- numbers quoted in the notes
pu = [x for x in summ if x["event"] == "pulse"]; oc = [x for x in summ if x["event"] == "occultation"]
d_p = [x["tfig_minus_teph_min"] for x in pu]; d_o = [x["tfig_minus_teph_min"] for x in oc]
betas = [x["beta"] for x in summ]
bmax = max(max(abs(x["baseline_minus1_min_ppm"]), abs(x["baseline_minus1_max_ppm"])) for x in summ) / 1e4       # per cent
shares = [x["share"] for x in summ]
errs = [x["err_ppm"] for x in summ]
say(f"T(figure) - T(adopted ephemeris): pulses {min(d_p):+.2f} .. {max(d_p):+.2f} min, occultations {min(d_o):+.2f} .. {max(d_o):+.2f} min")
NCLIP = sum(x["n_clipped_5sigma"] for x in summ)
say("cadences rejected by the 5-sigma clipping, per event: " + ", ".join(f"S{x['sector']}:{x['n_clipped_5sigma']}" for x in summ) + f"; total {NCLIP}")
say(f"beta {min(betas):.3f} .. {max(betas):.3f}; errors {min(errs):.1f} .. {max(errs):.1f} ppm; share {min(shares):.4f} .. {max(shares):.4f}; |baseline - 1| <= {bmax:.2f} per cent")

TITLE = ("A Self-lensing White Dwarf 123 pc Away: TESS Pulses and Occultations in the Gaia Astrometric Binary TIC 272090787")
AUTHORS = "Aryg G."
CAPTION = "Detrended TESS photometry of TIC 272090787 at the 11 pulses and 7 occultations (data behind the light-curve figures)"
NOTES = [
    "SPOC-2min-SAP = simple-aperture photometry of the SPOC 2-minute light curves (sectors 6, 11, 12); own-FFI-5x5 = aperture photometry "
    "in 5x5 pixels with a local background on full-frame-image cutouts, at 600 s (sectors 27-39) or 200 s (sectors 65-97).",
    "Share s of the target in the flux of the aperture: CROWDSAP for the SPOC photometry, a scene model built from Gaia DR3 positions "
    "and fluxes for the full-frame images. The dilution correction is f = 1 + (F/Fmed - 1)/s, with F the aperture flux and Fmed its "
    "median over the unflagged cadences of the sector. The systematic uncertainty of s is 1.3 percent.",
    "Times of the target: the time stamps of the SPOC light curves for the 2-minute data; for the full-frame images the time stamps of "
    "the cutouts, which refer to a reference pixel, were mapped onto the SPOC or QLP time stamps of the same cadences (QLP: shifted by "
    "-1.94 s). These are observed times, not reduced to the barycenter of the binary.",
    f"dtEph = BJD - T_n with the adopted linear ephemeris of mid-pulse, T_n = {T0_BJD:.4f} + {P_D:.5f} n (BJD_TDB). For occultations n is "
    "half-integral, so that dtEph is counted from orbital phase 0.5; no occultation offset is applied.",
    f"dtFig = time from the mid-event of the best-fit light-curve model drawn in the figures, which is the abscissa of the figures. That model is the "
    f"maximum a posteriori solution of the fit with the prior on a/R1: mid-pulse at {T0_MAP + 2457000.0:.6f} + {p['P']:.7f} n, mid-occultation "
    f"{OFF_MAP_MIN:.2f} min after phase 0.5 of the same ephemeris. dtEph - dtFig is constant within an event: {min(d_p):+.2f} to {max(d_p):+.2f} min "
    f"for the pulses and {min(d_o):+.2f} to {max(d_o):+.2f} min for the occultations.",
    "Flux = 1e6 (f - B), in parts per million of the flux of the target alone (sector median), where f is the dilution-corrected relative "
    "flux of note 2 and B the polynomial baseline of the epoch (order 0 to 4), fitted together with the model of note 8 and subtracted. "
    f"B differs from unity by at most {bmax:.1f} percent. All points of the fit window (1 d on either side of the event, cut at data gaps) "
    "are listed. Cadences with a nonzero quality word, cadences flagged by QLP (except in sector 87, where QLP flags every cadence of "
    "the event and these flags were ignored), and the first 0.1 d after a gap" +
    (f", and {NCLIP} cadences rejected at 5 sigma in the baseline fits are absent." if NCLIP else
     " are absent; the 5-sigma clipping of the baseline fits rejected no cadence."),
    f"The same for all points of an epoch: the rms of the residuals times the red-noise factor of the sector and product "
    f"({min(betas):.2f} to {max(betas):.2f}), so the red-noise inflation is included. Both factors are listed in dbf_epochs.csv.",
    f"Best-fit (maximum a posteriori) light-curve model of note 5 averaged over the cadence: pulse height {1e6*p['H']:.1f} ppm and occultation depth {1e6*p['D']:.1f} ppm "
    f"(posterior medians adopted in the paper: {H_ADOPT_PPM:.0f} and {D_ADOPT_PPM:.0f} ppm). For the epoch with Flag = 2 the model is drawn at the "
    "predicted time with the depth of the other epochs; it was not fitted to these points, but their baseline was determined with it.",
    "0 = epoch used in the fit; 1 = used in the fit, but compromised (sector 27: scattered light under the pulse; sector 88: the "
    "unflagged data end 6.3 hr after mid-pulse); 2 = not used in the fit (occultation of sector 87, at the peak of a scattered-light episode, every cadence "
    "flagged by QLP).",
]
DESCR = dict(
    Event="Type of event: pulse or occultation",
    n="Orbit number n; half-integral for occultations",
    Sector="TESS sector",
    Cad="Cadence of the photometry",
    Product="Photometric product (1)",
    Share="Share of the target in the aperture flux (2)",
    BJD="Barycentric Julian Date (TDB) of mid-cadence (3)",
    dtEph="Time from T_n of the adopted ephemeris (4)",
    dtFig="Time from mid-event as plotted (5)",
    Flux="Detrended relative flux minus one (6)",
    e_Flux="Uncertainty of Flux, red noise included (7)",
    Model="Best-fit light-curve model at this cadence (8)",
    Flag="Epoch flag (9)",
)
UNIT = dict(Cad=u.s, BJD=u.d, dtEph=u.h, dtFig=u.h, Flux=cds.ppm, e_Flux=cds.ppm, Model=cds.ppm)
FMT = {c: f".{d}f" for c, d in DEC.items()}

# ------------------------------------------------------------------------------------------- CSV
os.makedirs(OUT, exist_ok=True)
csv_fn = os.path.join(OUT, "dbf_photometry.csv")
hdr = [f"Title: {TITLE}", f"Authors: {AUTHORS}", f"Table: {CAPTION}", "File: dbf_photometry.csv (same rows and numbers as dbf_photometry.txt, the machine-readable table)",
       f"Rows: {len(df)} photometric points of 18 events (11 pulses, 7 occultations)", "Columns:"]
for c in cols:
    un = UNIT[c].to_string("cds") if c in UNIT else "---"
    hdr.append(f"  {c:8s} [{un:3s}] {DESCR[c]}")
for i, t_ in enumerate(NOTES, 1):
    hdr += textwrap.wrap(f"Note ({i}): {t_}", width=110, subsequent_indent="    ")
with open(csv_fn, "w", newline="\n") as fh:
    for h in hdr:
        fh.write("# " + h + "\n")
    fh.write(",".join(cols) + "\n")
    for r in df.itertuples(index=False):
        fh.write(",".join([r.Event, f"{r.n:.1f}", f"{r.Sector:d}", f"{r.Cad:d}", r.Product, f"{r.Share:.5f}", f"{r.BJD:.7f}", f"{r.dtEph:.5f}",
                           f"{r.dtFig:.5f}", f"{r.Flux:.2f}", f"{r.e_Flux:.2f}", f"{r.Model:.2f}", f"{r.Flag:d}"]) + "\n")
say(f"written {csv_fn}: {len(df)} rows, {len(hdr)} header lines")

# ------------------------------------------------------------------------------------------- AAS machine-readable table
t = Table()
for c in cols:
    v = df[c].values
    if c in ("Event", "Product"):
        t[c] = Column(np.array(v, dtype=str), description=DESCR[c])
    elif c in ("Sector", "Cad", "Flag"):
        t[c] = Column(v.astype(int), description=DESCR[c], unit=UNIT.get(c))
    else:
        t[c] = Column(v.astype(float), description=DESCR[c], unit=UNIT.get(c), format=FMT[c])
buf = io.StringIO()
aio.write(t, buf, format="mrt")
lines = buf.getvalue().splitlines()
assert lines[0] == "Title:" and lines[1] == "Authors:" and lines[2] == "Table:", lines[:3]
i_bbb = [i for i, l in enumerate(lines) if l.startswith("Byte-by-byte Description of file:")]
i_notes = [i for i, l in enumerate(lines) if l == "Notes:"]
assert len(i_bbb) == 1 and len(i_notes) == 1
wrap80 = lambda label, text: textwrap.wrap(f"{label} {text}", width=80, subsequent_indent=" " * (len(label) + 1))
notes_block = []
for i, t_ in enumerate(NOTES, 1):
    notes_block += textwrap.wrap(f"Note ({i}): {t_}", width=80, subsequent_indent="    ")
for l in notes_block:                                        # must not look like a separator (the notes follow the closing
    assert not l.startswith(("------", "=======")), l        # dashes of the column block, so they are not parsed as columns)
blk = lines[i_bbb[0] + 1:i_notes[0]]                       # dashes, label line, dashes, column lines, dashes
assert blk[1].split() == ["Bytes", "Format", "Units", "Label", "Explanations"] and blk[3].startswith("  1- 11  A11    ---    Event   ")
blk[1] = "  Bytes  Format Units  Label   Explanations"
blk = [(" " + l if l.startswith(" " * 30) and len(l) < 80 else l) for l in blk]
lines[i_bbb[0] + 1:i_notes[0]] = blk
new = wrap80("Title:", TITLE) + wrap80("Authors:", AUTHORS) + wrap80("Table:", CAPTION) + lines[3:i_bbb[0]]
new += ["Byte-by-byte Description of file: dbf_photometry.txt"] + lines[i_bbb[0] + 1:i_notes[0]] + notes_block + lines[i_notes[0] + 1:]
i_data = max(i for i, l in enumerate(new) if l.startswith("------")) + 1
assert len(new) - i_data == len(df), (len(new) - i_data, len(df))
widths = {len(l) for l in new[i_data:]}
assert all(len(l) <= 80 for l in new[:i_data]), [l for l in new[:i_data] if len(l) > 80]
j_bbb = [i for i, l in enumerate(new) if l.startswith("Byte-by-byte Description of file:")][0]
for l in new[j_bbb:i_data]:
    assert "?" not in l, "a question mark in the header would be read as a null marker: " + l
mrt_fn = os.path.join(OUT, "dbf_photometry.txt")
with open(mrt_fn, "w", newline="\n") as fh:
    fh.write("\n".join(new) + "\n")
say(f"written {mrt_fn}: {i_data} header lines, {len(new) - i_data} data rows, data line widths {sorted(widths)} bytes")
say("---- header of the machine-readable table ----")
for l in new[:i_data]:
    say(l)
say("---- first and last data rows ----")
for l in new[i_data:i_data + 3] + new[-2:]:
    say(l)

json.dump(dict(map_model=dict(T0_btjd=float(T0_MAP), P=float(p["P"]), H_ppm=float(1e6 * p["H"]), K_ppm=float(1e6 * p["K"]), S_b=float(p["H"] / p["K"]),
                              D_ppm=float(1e6 * p["D"]), occ_offset_min=float(OFF_MAP_MIN), ltt_min=float(J.LTT_D * 1440), tau_p_d=float(p["tau_p"]),
                              tau_o_d=float(p["tau_o"]), b=float(p["b"]), b_occ=float(p["bo"]), u1=float(p["u1"]), u2=float(p["u2"]), config="b_aRprior (MAP)"),
               adopted=dict(T0_bjd=T0_BJD, P=P_D, H_ppm=H_ADOPT_PPM, D_ppm=D_ADOPT_PPM, occ_offset_min=OCC_OFFSET_ADOPT_MIN),
               reproduction_of_detrended_points_csv=worst, events=summ, n_rows=int(len(df)), decimals=DEC),
          open(os.path.join(HERE, "a1_build_summary.json"), "w"), indent=1)
ch, new_, gone = compare_fingerprints(fp0, fingerprint())
say(f"analysis folders (lightcurve, lightcurve_v2, joint_v4) after the run: {len(ch)} changed, {len(new_)} new, {len(gone)} removed files")
if ch or new_ or gone:
    say("  CHANGED:", ch, new_, gone)
open(os.path.join(HERE, "a1_build_photometry.log.txt"), "w").write("\n".join(LOG) + "\n")

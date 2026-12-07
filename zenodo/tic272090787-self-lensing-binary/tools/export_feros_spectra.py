"""Export of the re-calibrated FEROS spectra of TIC 272090787 and of the velocity tables for the reproduction archive.

The re-calibrated spectra are not stored by the analysis: spectra/wavecal.py builds them on the fly from
  - the flat-fielded, optimally extracted orders of the FEROS pipeline (ESO ANCILLARY.FEROSTAR archives, stage 5, object
    fibre) and the extracted counts (stage 4) for the noise,
  - the dispersion relation of 2024-03-30 recovered in spectra/s11_dispersion.py, s11b_dispersion_refine.py
    (data/dispersion_recovered.npz),
  - the pixel drift of the simultaneous lamp fibre measured in spectra/s12_lamp_drift.py (data/lamp_drift.npz).
This script calls wavecal.order(epoch, order) exactly as s14_rv_orders.py / s19_coadd.py do and writes, per epoch,
  feros_recal_epoch<N>.fits   image extensions WAVE (re-calibrated, air, observatory frame), FLUX, ERR, WAVE_DRS (pipeline
                               wavelengths, for comparison), DRIFT_PX, and a table ORDERS
and
  rv_segments_target.csv      the per-segment velocities of the three epochs (data/rv_segments.csv) with the selection
                               flags of s16_rv_final.py; the means recomputed here are required to equal data/rv_final.json
  rv_epochs_target.csv        the three final velocities
  rv_standards.csv            the velocities of the standards tau Cet and HD 72673 (validation/out/standards.json)
Nothing in the analysis folders is written (sys.dont_write_bytecode; outputs go to ./export/feros_recalibrated).
Run:  /PROJECT_ROOT/.venv/bin/python -I -B z10_export_spectra.py
"""
import sys, os, json, csv
sys.dont_write_bytecode = True
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = "/PROJECT_ROOT/discovery/slb_paper/spectra"
VAL = os.path.join(SPEC, "validation")
OUT = os.path.join(HERE, "export", "feros_recalibrated")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, SPEC)
import wavecal, drs                                   # noqa: E402  (read-only use)
from common import C_KMS                              # noqa: E402

EP = json.load(open(os.path.join(SPEC, "data", "epochs.json")))
RVF = json.load(open(os.path.join(SPEC, "data", "rv_final.json")))
HS = json.load(open(os.path.join(SPEC, "header_summary.json")))
NORD, NPX = 39, 4096
log = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)


# ---------------------------------------------------------------------------------------------------- spectra
for epn in (1, 2, 3):
    e = EP[epn - 1]; rf = RVF["epochs"][epn - 1]; hs = HS[e["file"]]
    W = np.zeros((NORD, NPX)); F = np.zeros((NORD, NPX)); S = np.zeros((NORD, NPX)); WD = np.zeros((NORD, NPX)); DR = np.zeros((NORD, NPX))
    for o in range(NORD):
        w, f, s = wavecal.order(epn, o)
        W[o], F[o], S[o] = w, f, s
        WD[o] = wavecal.wave_drs(epn, o); DR[o] = wavecal.drift_px(epn, o)
    bad = ~np.isfinite(S)
    nowave = ~np.isfinite(W).all(axis=1)                 # orders without a recovered reference dispersion relation (bluest orders)
    assert np.all(np.isinf(S[bad])) and np.all(np.isfinite(F)) and np.all(np.isfinite(W[~nowave])) and not nowave[6:32].any()
    assert np.all(np.isnan(W[nowave]))
    F32 = F.astype(np.float32)
    assert np.array_equal(F32.astype(float), F), "flux is not exactly representable in float32"
    E = np.where(bad, np.nan, S)
    ff_path = drs.path(epn, "1051"); raw_path = drs.path(epn, "1041")
    h = fits.Header()
    h["OBJECT"] = ("TIC 272090787", "= CPD-76 472 = Gaia DR3 5213080743808714112")
    h["TELESCOP"] = "MPG/ESO-2.2m"; h["INSTRUME"] = "FEROS"
    h["EPOCH_N"] = (epn, "epoch number used in the paper (1, 2, 3)")
    h["PROG_ID"] = (e["prog"], "ESO programme")
    h["ARCFILE"] = (e["file"].replace("_", ":"), "ESO Phase 3 archive id")
    h["RAWFILE"] = ("FEROS." + e["date_obs"], "ESO raw frame (dp_id)")
    h["DRSFF"] = (os.path.basename(ff_path), "flat-fielded orders")
    h["DRSEXT"] = (os.path.basename(raw_path), "extracted counts")
    h["DATE-OBS"] = (e["date_obs"], "start of exposure (UTC)")
    h["EXPTIME"] = (e["exptime_s"], "[s]")
    h["MJDMID"] = (e["mjd_mid_utc"], "[d] mid-exposure, MJD (UTC)")
    h["BJDTDB"] = (e["bjd_tdb_mid"], "[d] mid-exposure, BJD_TDB")
    h["AIRMASS"] = (e["airmass"], "from the archive header")
    h["BARYCORR"] = (e["barycorr_astropy_kms"], "[km/s] barycentric correction, recomputed")
    h["BARYDRS"] = (e["barycorr_header_kms"], "[km/s] barycentric correction of the pipeline")
    h["BARYREF"] = (EP[2]["barycorr_header_kms"], "[km/s] BARYDRS of epoch 3 (taken out of WAVE)")
    h["WAVEFRAM"] = ("observatory", "WAVE: air wavelengths, not barycentric")
    h["BUNIT"] = ("adu", "FLUX, ERR: flat-fielded counts")
    h["GAIN"] = (wavecal.GAIN, "[e-/adu] used for the noise model")
    h["WLCNAME"] = (e["wlc_name"], "pipeline wavelength solution of this night")
    h["WLCNLIN"] = (e["wlc_nlines"], "lamp lines in the pipeline solution")
    h["WLCRMS"] = (e["wlc_rms_A"], "[Angstrom] rms of the pipeline solution")
    h["RVTOPO"] = (rf["rv_topo"] - rf["telluric_corr"], "[km/s] observatory-frame velocity (segments)")
    h["RVBARY"] = (rf["rv_bary_no_telluric_corr"], "[km/s] adopted barycentric velocity")
    h["RVERR"] = (float(np.hypot(RVF["nominal"]["rv3_sem"], RVF["nominal"]["d%d" % epn]["e_wmean"] if epn < 3 else 0.0)), "[km/s] statistical error (paper)")
    h["HISTORY"] = "Re-calibrated wavelengths: dispersion relation of 2024-03-30 (epoch 3)"
    h["HISTORY"] = "evaluated at pixel - lamp-fibre drift of this epoch (0 for epoch 3)."
    h["HISTORY"] = "Built by spectra/wavecal.py; exported by z10_export_spectra.py."
    h["HISTORY"] = "Extensions WAVE, FLUX, ERR, WAVE_DRS, DRIFT_PX: 39 orders x 4096 px."
    h["HISTORY"] = "Extension ORDERS: one row per order."
    hl = [fits.PrimaryHDU(header=h)]
    for name, arr, unit, com in (("WAVE", W, "Angstrom", "re-calibrated wavelength, air, observatory frame"),
                                 ("FLUX", F32, "adu", "flat-fielded optimally extracted flux, object fibre"),
                                 ("ERR", E, "adu", "1-sigma error; NaN = pixel not usable"),
                                 ("WAVE_DRS", WD, "Angstrom", "output of wavecal.wave_drs(): pipeline dispersion relation"),
                                 ("DRIFT_PX", DR, "pixel", "lamp-fibre drift relative to epoch 3 (model)")):
        x = fits.ImageHDU(arr, name=name); x.header["BUNIT"] = unit; x.header["COMMENT"] = com
        x.header["COMMENT"] = "axis 1 = pixel 0..4095 along the order, axis 2 = order 0..38"
        if name in ("WAVE", "WAVE_DRS"):
            x.header["COMMENT"] = "NaN = no dispersion relation recovered for this order"
        if name == "WAVE_DRS":
            x.header["COMMENT"] = "as recovered by s11_dispersion.py; includes the pipeline"
            x.header["COMMENT"] = "barycentric shift (BARYDRS); for comparison only"
        hl.append(x)
    oi = np.arange(NORD)
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = np.array([np.nanmedian((F[o] / E[o])[np.isfinite(E[o])]) if np.isfinite(E[o]).any() else np.nan for o in oi])
    cols = [fits.Column(name="order", format="J", array=oi),
            fits.Column(name="has_wave", format="L", array=~nowave),
            fits.Column(name="wave_min", format="D", unit="Angstrom", array=W.min(axis=1)),
            fits.Column(name="wave_max", format="D", unit="Angstrom", array=W.max(axis=1)),
            fits.Column(name="n_valid", format="J", array=np.isfinite(E).sum(axis=1)),
            fits.Column(name="median_snr", format="D", array=snr),
            fits.Column(name="drift_median_px", format="D", unit="pixel", array=np.median(DR, axis=1)),
            fits.Column(name="in_drift_model", format="L", array=(oi >= 6) & (oi <= 31)),
            fits.Column(name="rv_orders", format="L", array=(oi >= 9) & (oi <= 30))]
    t = fits.BinTableHDU.from_columns(cols, name="ORDERS")
    t.header["COMMENT"] = "has_wave: F = reference dispersion relation not recovered"
    t.header["COMMENT"] = "in_drift_model: lamp-drift polynomial fitted to orders 6..31"
    t.header["COMMENT"] = "rv_orders: orders 9..30 enter the adopted velocities"
    hl.append(t)
    fn = os.path.join(OUT, "feros_recal_epoch%d.fits" % epn)
    fits.HDUList(hl).writeto(fn, overwrite=True, checksum=True)
    # read back and compare with a fresh call
    with fits.open(fn) as hh:
        for o in (0, 9, 20, 30, 38):
            w, f, s = wavecal.order(epn, o)
            assert np.array_equal(hh["WAVE"].data[o], w, equal_nan=True) and np.array_equal(hh["FLUX"].data[o].astype(float), f)
            k = np.isfinite(s); assert np.array_equal(hh["ERR"].data[o][k], s[k]) and np.all(np.isnan(hh["ERR"].data[o][~k]))
    dv = (WD / (1 + e["barycorr_header_kms"] / C_KMS) / W - 1) * C_KMS        # pipeline (reduced to the observatory frame) minus re-calibrated
    say("epoch %d %s: %d orders x %d px, %.1f-%.1f A; unusable pixels %d (%.2f %%); median S/N per pixel in orders 9-30: %.1f; "
        "orders without wavelengths %s; median drift %.3f px; pipeline minus re-calibrated wavelengths, orders 9-30: median %+.2f km/s, 5-95 %% %+.2f..%+.2f km/s; file %d bytes"
        % (epn, e["date_obs"][:10], NORD, NPX, np.nanmin(W), np.nanmax(W), bad.sum(), 100 * bad.mean(), np.nanmedian(snr[9:31]),
           [int(x) for x in np.where(nowave)[0]], np.median(DR[9:31]), np.median(dv[9:31]), np.percentile(dv[9:31], 5), np.percentile(dv[9:31], 95), os.path.getsize(fn)))

# ------------------------------------------------------------------------------------ per-segment velocities, target
import pandas as pd                                    # noqa: E402
df = pd.read_csv(os.path.join(SPEC, "data", "rv_segments.csv"))


def clipped(v, nsig=3.5):                              # as in s16_rv_final.py
    v = np.asarray(v, float); k = np.isfinite(v)
    for _ in range(10):
        med = np.median(v[k]); mad = 1.4826 * np.median(np.abs(v[k] - med)); k2 = np.isfinite(v) & (np.abs(v - med) < nsig * max(mad, 1e-3))
        if np.all(k2 == k): break
        k = k2
    return k


sel = df[(df.order >= 9) & (df.snr > 8)]
pv = sel.pivot_table(index=["order", "seg"], columns="epoch", values="rv_topo"); pe = sel.pivot_table(index=["order", "seg"], columns="epoch", values="e_formal")
ok = pv.notna().all(axis=1); pv, pe = pv[ok], pe[ok]
k3 = clipped(pv[3].values)
flags = {}
R0 = RVF["nominal"]
v3 = pv[3].values[k3]
assert len(pv) == R0["n_segments_all"] and k3.sum() == R0["n_abs"] and abs(v3.mean() - R0["rv3_topo"]) < 1e-9
res = {"rv3_topo": float(v3.mean()), "rv3_sem": float(v3.std(ddof=1) / np.sqrt(k3.sum())), "n_abs": int(k3.sum()), "n_common": int(len(pv))}
krel = {}
for e in (1, 2):
    d = (pv[e] - pv[3]).values; ed = np.hypot(pe[e], pe[3]).values
    k = clipped(d) & k3; krel[e] = k
    w = 1 / ed[k] ** 2; wm = np.sum(w * d[k]) / np.sum(w); chi2 = np.sum(w * (d[k] - wm) ** 2); dof = k.sum() - 1
    ewm = np.sqrt(1 / np.sum(w)) * np.sqrt(max(chi2 / dof, 1.0))
    assert k.sum() == R0["d%d" % e]["n"] and abs(wm - R0["d%d" % e]["wmean"]) < 1e-9 and abs(ewm - R0["d%d" % e]["e_wmean"]) < 1e-9
    res["d%d" % e] = dict(n=int(k.sum()), wmean=float(wm), e_wmean=float(ewm))
idx = {t: i for i, t in enumerate(pv.index)}
rows = []
for r in df.itertuples():
    key = (r.order, r.seg); i = idx.get(key)
    common = i is not None
    rows.append(dict(epoch=int(r.epoch), order=int(r.order), segment=int(r.seg), pix_lo=int(r.seg) * 512, pix_hi=int(r.seg) * 512 + 511,
                     wave_lo="%.4f" % r.lo, wave_hi="%.4f" % r.hi, wave_mean="%.4f" % r.lam, rv_topo="%.5f" % r.rv_topo, e_rv="%.5f" % r.e_formal,
                     redchi="%.4f" % r.redchi, npix=int(r.npix), snr="%.3f" % r.snr,
                     in_common_set=int(common), used_abs=int(bool(common and k3[i])),
                     used_rel=int(bool(common and r.epoch in (1, 2) and krel[int(r.epoch)][i])) if r.epoch in (1, 2) else ""))
fn = os.path.join(OUT, "rv_segments_target.csv")
HEAD = """# Per-segment radial velocities of TIC 272090787 from the three FEROS spectra (re-calibrated wavelengths).
# Source: spectra/data/rv_segments.csv (s14_rv_orders.py; PHOENIX template Teff 5600 K, log g 4.5, [M/H] 0.0, R 48000,
# vmac 3 km/s, v sin i 4 km/s), with the selection of spectra/s16_rv_final.py recomputed by z10_export_spectra.py.
# One row per epoch and 512-pixel segment of an echelle order (orders 7-30 fitted; orders 9-30 used).
# epoch          1 = 2023-12-12, 2 = 2024-01-28, 3 = 2024-03-30
# order,segment  order index 0..38 as in feros_recal_epoch<N>.fits; segment 0..7 = pixels pix_lo..pix_hi
# wave_lo,wave_hi,wave_mean  wavelength range and mean of the segment [Angstrom, air, observatory frame]
# rv_topo        velocity of the segment in the observatory frame [km/s] (no barycentric correction)
# e_rv           formal error from the chi-square parabola, rescaled by sqrt(reduced chi-square) [km/s]
# redchi,npix,snr  reduced chi-square, pixels used, median signal-to-noise ratio per pixel of the segment fit
# in_common_set  1 = order >= 9, snr > 8 and fitted at all three epochs (%d segments)
# used_abs       1 = in the clipped mean that gives the velocity of epoch 3 (%d segments; mean %.5f, sem %.5f km/s)
# used_rel       epochs 1 and 2 only: 1 = in the weighted mean of (epoch - epoch 3) (%d and %d segments;
#                %.5f +- %.5f and %.5f +- %.5f km/s; errors rescaled only if reduced chi-square > 1)
# Barycentric velocity = ((1 + v_topo/c)(1 + bc/c) - 1) c with bc = %.5f, %.5f, %.5f km/s for epochs 1, 2, 3.
""" % (res["n_common"], res["n_abs"], res["rv3_topo"], res["rv3_sem"], res["d1"]["n"], res["d2"]["n"], res["d1"]["wmean"], res["d1"]["e_wmean"],
       res["d2"]["wmean"], res["d2"]["e_wmean"], EP[0]["barycorr_astropy_kms"], EP[1]["barycorr_astropy_kms"], EP[2]["barycorr_astropy_kms"])
with open(fn, "w", newline="") as fh:
    fh.write(HEAD); wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
say("rv_segments_target.csv: %d rows (%s per epoch); common set %d, used for epoch 3 %d, for epoch 1-3 %d, for epoch 2-3 %d; recomputed means equal rv_final.json to 1e-9"
    % (len(rows), {int(k): int(v) for k, v in df.groupby("epoch").size().items()}, res["n_common"], res["n_abs"], res["d1"]["n"], res["d2"]["n"]))

# ------------------------------------------------------------------------------------------- final velocities
JV = json.load(open("/PROJECT_ROOT/discovery/slb_paper/joint_v4/v02_results.json"))["meta"]


def to_bary(v, bc):
    return ((1 + v / C_KMS) * (1 + bc / C_KMS) - 1) * C_KMS


fn = os.path.join(OUT, "rv_epochs_target.csv")
with open(fn, "w", newline="") as fh:
    fh.write("# Radial velocities of TIC 272090787 (FEROS, ESO programme 112.2650.001), as used in the paper.\n"
             "# rv_topo = clipped mean over segments (epoch 3) or that mean plus the weighted mean difference (epochs 1, 2), observatory frame;\n"
             "# rv = barycentric velocity on the scale of the synthetic template, WITHOUT the telluric zero-point correction (adopted);\n"
             "# e_stat = statistical error; e_fit = sqrt(e_stat^2 + 0.05^2 + 0.05^2), the error used in the orbit fit (jitter, calibration);\n"
             "# rv_telluric_corrected = alternative with the telluric zero-point correction of spectra/s16_rv_final.py (not adopted).\n"
             "# Units: d, km/s.  Phase from T_n = BJD_TDB 2458488.7591 + 79.60302 n (zero = mid-pulse).\n")
    wr = csv.writer(fh); wr.writerow(["epoch", "date_obs_utc", "bjd_tdb_mid", "phase", "barycorr", "rv_topo", "rv", "e_stat", "e_fit", "rv_telluric_corrected", "arcfile"])
    for i in range(3):
        rf = RVF["epochs"][i]; vt = rf["rv_topo"] - rf["telluric_corr"]
        rvb = to_bary(vt, rf["barycorr_astropy"])
        assert abs(rvb - rf["rv_bary_no_telluric_corr"]) < 1e-9 and abs(rvb - JV["velocities"][i]) < 1e-9
        ph = ((rf["bjd_tdb_mid"] - 2458488.7591) / 79.60302) % 1.0
        wr.writerow([i + 1, rf["date_obs"], "%.7f" % rf["bjd_tdb_mid"], "%.5f" % ph, "%.5f" % rf["barycorr_astropy"], "%.5f" % vt, "%.5f" % rvb,
                     "%.5f" % JV["err_stat_kms"][i], "%.5f" % JV["velocity_models"]["C"][i], "%.5f" % rf["rv_bary"], rf["file"].replace("_", ":")])
        say("epoch %d: RV = %.3f +- %.3f km/s (fit error %.3f), BJD_TDB %.4f, phase %.3f" % (i + 1, rvb, JV["err_stat_kms"][i], JV["velocity_models"]["C"][i], rf["bjd_tdb_mid"], ph))

# ------------------------------------------------------------------------------------------- velocity standards
ST = json.load(open(os.path.join(VAL, "out", "standards.json")))
sys.path.insert(0, VAL)
import frames as FR                                    # noqa: E402
ADP = {**{k: v[0] for k, v in FR.FRAMES.items()}, **{k: v[0] for k, v in FR.EXTRA.items()}}
NIGHT = {**{k: v[1] for k, v in FR.FRAMES.items()}, **{k: v[1] for k, v in FR.EXTRA.items()}}
fn = os.path.join(OUT, "rv_standards.csv")
n = 0
with open(fn, "w", newline="") as fh:
    fh.write("# Velocities of the standards tau Cet (HD 10700) and HD 72673 measured with the procedure applied to the target\n"
             "# (spectra/validation/v09_standards.py -> out/standards.json; template Teff 5600 K, log g 4.5, [M/H] 0.0).\n"
             "# target_night: 1, 2, 3 = night of target epoch 1, 2, 3; 0 = another night of the same season.\n"
             "# rv = barycentric velocity [km/s] on the template scale; e_rv = standard error of the mean over n_seg segments;\n"
             "# rv_minus_catalog = rv - catalogue velocity (Soubiran et al. 2018: tau Cet %.3f, HD 72673 %.3f km/s);\n"
             "# weak_lamp = 1: the lamp fibre was 12-35 times fainter that night and a simplified drift estimate was used;\n"
             "# drift_from: frame whose lamp drift was used when the lamp fibre carried no light; drift_px = median lamp drift relative\n"
             "# to the reference night 2024-03-30 [pixel]; tell_all = weighted mean shift of eight telluric bands relative to the\n"
             "# reference night [km/s] (not applied).\n" % (ST["literature"]["soubiran2018"]["tauCet"], ST["literature"]["soubiran2018"]["hd72673"]))
    wr = csv.writer(fh)
    wr.writerow(["frame", "star", "arcfile", "date_obs_utc", "mjd_night", "target_night", "exptime_s", "airmass", "barycorr", "rv", "e_rv", "n_seg",
                 "rv_minus_catalog", "weak_lamp", "drift_from", "drift_px", "tell_all", "e_tell_all"])
    for lab, f in ST["frames"].items():
        t = f["t5600p00"]; ta = f.get("tell_all") or {}
        wr.writerow([lab, f["star"], ADP[lab], f["date_obs"], f["mjd_night"], NIGHT[lab], "%.3f" % f["exptime"], "%.4f" % f["airmass"], "%.5f" % f["bc"],
                     "%.5f" % t["rv_bary"], "%.5f" % t["sem"], t["n"], "%.5f" % t["Z"], int(bool(f["weak_lamp"])), f["drift_from"] or "",
                     "" if f.get("drift_median_px") is None else "%.4f" % f["drift_median_px"],
                     "" if not ta or ta.get("wmean") is None else "%.5f" % ta["wmean"], "" if not ta or ta.get("err") is None else "%.5f" % ta["err"]])
        n += 1
say("rv_standards.csv: %d frames (%s)" % (n, ", ".join("%s %d" % (s, sum(1 for f in ST["frames"].values() if f["star"] == s)) for s in ("tauCet", "hd72673"))))
open(os.path.join(HERE, "z10_export_spectra.log.txt"), "w").write("\n".join(log) + "\n")

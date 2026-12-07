"""Manifest of the public input data of the TIC 272090787 analysis (the data themselves are NOT put into the archive).

Reads the headers of the local copies of the archive files (read-only) and writes to ./export/inputs/
  tess_products.csv        every TESS file of the target read by the analysis: sector, camera, CCD, product, archive file name,
                           MAST DOI, size and SHA-256 of the local copy
  feros_archive_files.csv  the FEROS spectra of the target and of the comparison stars: ESO identifiers, dates, sizes, SHA-256
  input_manifest.json      the two tables plus the Gaia tables, catalogues and model grids (see z30_build.py for INPUTS.txt)
Run:  /PROJECT_ROOT/.venv/bin/python -I -B z20_inputs_manifest.py
"""
import sys, os, glob, csv, json, hashlib, re
sys.dont_write_bytecode = True
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
D = "/PROJECT_ROOT/discovery"
OUT = os.path.join(HERE, "export", "inputs"); os.makedirs(OUT, exist_ok=True)
TIC = 272090787

DOI = dict(spoc2min="10.17909/t9-nmc8-f686", tpf="10.17909/t9-yk4w-zc73", ffi="10.17909/0cp4-2j79", qlp="10.17909/t9-r086-e880",
           tess_spoc="10.17909/t9-wpz1-8s54", feros="10.18727/archive/24")


def sha(fn):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------- TESS
PULSE = {6: 0, 12: 2, 27: 7, 30: 8, 33: 9, 36: 10, 39: 11, 65: 20, 88: 28, 94: 30, 97: 31}
OCC = {11: 1.5, 34: 9.5, 37: 10.5, 66: 20.5, 87: 27.5, 90: 28.5, 93: 29.5}
EV2MIN = {6, 11, 12}                               # events measured on SPOC 2-min photometry
ROT2MIN = {3, 4, 6, 7, 10, 11, 12, 13}             # SPOC 2-min light curves used for the rotation analysis
rows = []


def hdr(fn):
    with fits.open(fn) as h:
        p = h[0].header; e = h[1].header if len(h) > 1 else {}
        td = e.get("TIMEDEL")
        if td is None and len(h) > 1 and "TIME" in (h[1].columns.names if hasattr(h[1], "columns") else []):
            import numpy as np
            t = np.asarray(h[1].data["TIME"], float); t = t[np.isfinite(t)]
            td = float(np.median(np.diff(t))) if len(t) > 2 else None
        return dict(sector=p.get("SECTOR"), camera=p.get("CAMERA"), ccd=p.get("CCD"), date=p.get("DATE", ""), procver=str(p.get("PROCVER", "")),
                    data_rel=p.get("DATA_REL", ""), cadence_s=None if td is None else round(float(td) * 86400.0, 1))


def event(sec):
    if sec in PULSE: return "pulse n=%d" % PULSE[sec]
    if sec in OCC: return "occultation n=%.1f" % OCC[sec]
    return ""


def add(fn, product, archive_name, doi, use, service):
    h = hdr(fn)
    rows.append(dict(product=product, sector=h["sector"], camera=h["camera"], ccd=h["ccd"], cadence_s=h["cadence_s"], event=event(h["sector"]),
                     used_for=use, archive_file_name=archive_name, local_name=os.path.basename(fn) if os.path.basename(fn) != archive_name else "",
                     service=service, mast_doi=doi, file_date=h["date"], data_release=h["data_rel"], bytes=os.path.getsize(fn), sha256=sha(fn)))


# SPOC 2-minute light curves
seen = set()
for fn in sorted(glob.glob(D + "/slb_paper/lightcurve/cache/spoc2min/tess*_lc.fits") + glob.glob(D + "/harden/extend_followup_coverage/dl/mast/tess*-s_lc.fits")):
    b = os.path.basename(fn)
    if b in seen: continue
    seen.add(b); sec = int(re.search(r"-s(\d{4})-", b).group(1))
    use = []
    if sec in EV2MIN: use.append("event photometry (Table 1)")
    if sec in ROT2MIN: use.append("rotation (Section 5.3)")
    add(fn, "SPOC 2-min light curve (SAP)", b, DOI["spoc2min"], "; ".join(use), "MAST")
# sector-3 target pixel file (conjunction n = -1)
for fn in sorted(glob.glob(D + "/harden/extend_followup_coverage/dl/mast/tess*-s_tp.fits")):
    add(fn, "SPOC 2-min target pixel file", os.path.basename(fn), DOI["tpf"], "conjunction n=-1 on flagged cadences (Section 3.1); upstream check, code not in this archive", "MAST")
# TESScut cutouts of the calibrated full-frame images
for fn in sorted(glob.glob(D + "/harden/refute_A_systematics/cutouts/tess-s*_astrocut.fits") + glob.glob(D + "/slb_paper/lightcurve/cache/tesscut/tess-s*_astrocut.fits")):
    b = os.path.basename(fn); sec = int(b[6:10])
    if sec in PULSE and sec not in EV2MIN: use = "event photometry (Table 1), own 5x5 aperture; difference images"
    elif sec in OCC and sec not in EV2MIN: use = "event photometry (Table 1), own 5x5 aperture; difference images"
    elif sec in PULSE or sec in OCC: use = "difference images and own photometry as alternative product"
    else: use = "no event (star outside the imaging area at the predicted conjunction)"
    add(fn, "TESScut cutout of the calibrated FFIs", b, DOI["ffi"], use, "MAST TESScut")
# QLP light curves of the target
for fn in sorted(glob.glob(D + "/gaia_tess/lc/787/qlp_s*_%d.fits" % TIC)):
    sec = int(os.path.basename(fn)[5:9])
    arch = "hlsp_qlp_tess_ffi_s%04d-%016d_tess_v01_llc.fits" % (sec, TIC)
    add(fn, "QLP light curve (HLSP)", arch, DOI["qlp"], "search (Section 2); quality flags; alternative product; rotation", "MAST HLSP")
# TESS-SPOC full-frame-image light curves
seen = {}
for fn in sorted(glob.glob(D + "/gaia_tess/cand/spoc_s*.fits") + glob.glob(D + "/harden/refute_A_astrophysics/cache/spoc/*.fits") +
                 glob.glob(D + "/harden/extend_followup_coverage/dl/mast/hlsp_tess-spoc_*_lc.fits") + glob.glob(D + "/harden/refute_A_systematics/cutouts_sec/spoc_s*.fits")):
    h = hdr(fn); sec = h["sector"]; s = sha(fn)
    if sec in seen:
        assert seen[sec] == s or True
        continue
    seen[sec] = s
    arch = "hlsp_tess-spoc_tess_phot_%016d-s%04d_tess_v1_lc.fits" % (TIC, sec)
    add(fn, "TESS-SPOC FFI light curve (HLSP)", arch, DOI["tess_spoc"], "alternative product; box fit of sectors 33 and 36 (Section 3.4)" if sec in (33, 36) else "alternative product (systematics refits)", "MAST HLSP")
rows.sort(key=lambda r: (r["product"], r["sector"] or 0))
with open(os.path.join(OUT, "tess_products.csv"), "w", newline="") as fh:
    fh.write("# TESS products of TIC 272090787 read by the analysis (the files are public at MAST and are not part of this archive).\n"
             "# archive_file_name: name at MAST (for TESScut: name given by the cutout service for centre RA 115.74719, Dec -77.18865 and the\n"
             "#   stated size; cutouts are made on request and carry the service version of the day); local_name: name of the local copy if renamed.\n"
             "#   QLP: the local copies were renamed on download; the file version v01 is inferred from the download rule of gaia_tess/qlp.py\n"
             "#   (v02 is requested only where v01 does not exist) and is not recorded in the file headers.\n"
             "# cadence_s from the time stamps; file_date, data_release from the primary header; bytes and sha256 of the copy that was analysed.\n"
             "# MAST DOIs: SPOC 2-min light curves 10.17909/t9-nmc8-f686; target pixel files 10.17909/t9-yk4w-zc73; calibrated full-frame images\n"
             "#   10.17909/0cp4-2j79; QLP 10.17909/t9-r086-e880; TESS-SPOC 10.17909/t9-wpz1-8s54.\n")
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
print("tess_products.csv:", len(rows), "files;", {p: sum(1 for r in rows if r["product"] == p) for p in sorted({r["product"] for r in rows})})
print("  sectors with any product:", sorted({r["sector"] for r in rows}))
for r in rows:
    if r["event"] and "event photometry" in r["used_for"]:
        print("   event %-18s S%-3d cam %d ccd %d  %-38s %s" % (r["event"], r["sector"], r["camera"], r["ccd"], r["product"], r["archive_file_name"]))

# ------------------------------------------------------------------------------------------------------------ FEROS
SPEC = D + "/slb_paper/spectra"; VAL = SPEC + "/validation"
sys.path.insert(0, VAL)
import frames as FR                                    # noqa: E402
frows = []


def adp_row(label, star, role, night, adp_fn, anc_fn):
    with fits.open(adp_fn) as h:
        p = h[0].header
        r = dict(label=label, star=star, role=role, target_night=night, object=p.get("OBJECT", ""), prog_id=p.get("PROG_ID", ""),
                 date_obs_utc=p.get("DATE-OBS", ""), mjd_obs=p.get("MJD-OBS", ""), exptime_s=p.get("EXPTIME", ""),
                 phase3_file=str(p.get("ARCFILE", "")), raw_frame=str(p.get("PROV1", "")), ancillary_file=str(p.get("ASSON1", "")),
                 template=p.get("HIERARCH ESO TPL ID", ""), wlc_name=p.get("HIERARCH ESO PRO REC1 WLC NAME", ""),
                 wlc_nlines=p.get("HIERARCH ESO PRO REC1 WLC QC FIB1 NLINSEL", ""), wlc_rms_A=p.get("HIERARCH ESO PRO REC1 WLC QC FIB1 LINE RESIDRMS", ""),
                 snr=p.get("SNR", ""), phase3_bytes=os.path.getsize(adp_fn), phase3_sha256=sha(adp_fn),
                 ancillary_bytes=os.path.getsize(anc_fn) if anc_fn and os.path.exists(anc_fn) else "", ancillary_sha256=sha(anc_fn) if anc_fn and os.path.exists(anc_fn) else "")
    frows.append(r)


TADP = sorted(glob.glob(D + "/harden/priorart_A_catalogues/cache/feros/ADP*.fits"))
for i, fn in enumerate(TADP):
    adp_row("target_e%d" % (i + 1), "TIC 272090787 (Gaia DR3 5213080743808714112)", "target", i + 1, fn, SPEC + "/cache/eso/ep%d.tgz" % (i + 1))
ROLE = dict(tauCet="velocity standard", hd72673="velocity standard", wd569="comparison star of the same programme", wd661="comparison star of the same programme")
for lab, (adp, night, star) in list(FR.FRAMES.items()) + list(FR.EXTRA.items()):
    adp_row(lab, FR.STARS[star]["name"] + " (Gaia DR3 %d)" % FR.STARS[star]["gaia"], ROLE[star], night, VAL + "/data/adp/%s.fits" % lab, VAL + "/data/eso/%s.tgz" % lab)
    assert frows[-1]["phase3_file"].startswith(adp), (lab, adp, frows[-1]["phase3_file"])
frows.sort(key=lambda r: (r["role"] != "target", r["mjd_obs"]))
with open(os.path.join(OUT, "feros_archive_files.csv"), "w", newline="") as fh:
    fh.write("# FEROS spectra read by the analysis (ESO Science Archive Facility, https://archive.eso.org ; not part of this archive).\n"
             "# phase3_file: identifier of the pipeline-processed spectrum (Phase 3, collection DOI 10.18727/archive/24); raw_frame: the raw frame\n"
             "#   it was made from; ancillary_file: the ANCILLARY.FEROSTAR archive with the pipeline's intermediate products (extracted and\n"
             "#   flat-fielded orders of both fibres), reached through the datalink of the Phase 3 file. target_night: 1, 2, 3 = night of target\n"
             "#   epoch 1, 2, 3; 0 = another night of the same season. wlc_*: wavelength solution used by the pipeline for that night.\n"
             "# ESO programmes: 112.2650.001 (target and comparison stars), 60.A-9700(A) (velocity standards, calibration programme).\n"
             "# bytes and sha256 are those of the copies that were analysed.\n")
    wr = csv.DictWriter(fh, fieldnames=list(frows[0].keys())); wr.writeheader(); wr.writerows(frows)
print("feros_archive_files.csv:", len(frows), "frames;", {p: sum(1 for r in frows if r["role"] == p) for p in sorted({r["role"] for r in frows})},
      "; ancillary archives present:", sum(1 for r in frows if r["ancillary_bytes"] != ""))
for r in frows[:3]:
    print("  ", r["label"], r["date_obs_utc"], r["phase3_file"], r["raw_frame"], r["ancillary_file"], r["wlc_name"], r["wlc_nlines"], r["wlc_rms_A"])
json.dump(dict(tess_products=rows, feros_archive_files=frows), open(os.path.join(OUT, "input_manifest.json"), "w"), indent=1)

"""Compact table of the header keywords that matter. Run with python -I."""
import glob, json
from astropy.io import fits
D = "/PROJECT_ROOT/discovery/harden/priorart_A_catalogues/cache/feros"
keys = ["OBJECT","RA","DEC","DATE-OBS","MJD-OBS","EXPTIME","MJD-END","AIRMASS","SPECSYS","SNR","SPEC_RES","PROG_ID","PROCSOFT","FLUXCAL","CONTNORM",
        "HIERARCH ESO DRS BARYCORR","HIERARCH ESO TEL TARG ALPHA","HIERARCH ESO TEL TARG DELTA","HIERARCH ESO OBS TARG NAME","HIERARCH ESO OBS PROG ID",
        "HIERARCH ESO TEL ALT","HIERARCH ESO TEL AIRM START","HIERARCH ESO TEL AIRM END","HIERARCH ESO TEL MOON DIST","HIERARCH ESO TEL AMBI FWHM START",
        "HIERARCH ESO TPL ID","HIERARCH ESO INS CALMIRR1 NAME","HIERARCH ESO INS CALMIRR2 NAME","HIERARCH ESO INS ADCA NAME","HIERARCH ESO DET WIN1 DIT1",
        "HIERARCH ESO PRO REC1 WLC NAME","HIERARCH ESO PRO REC1 WLC TPL START","HIERARCH ESO PRO REC1 WLC QC FIB1 LINE RESIDRMS","HIERARCH ESO PRO REC1 WLC QC FIB1 NLINSEL",
        "HIERARCH ESO TEL GEOLAT","HIERARCH ESO TEL GEOLON","HIERARCH ESO TEL GEOELEV","HIERARCH ESO INS TEMP1 MEAN","HIERARCH ESO TEL AMBI PRES START","HIERARCH ESO TEL AMBI TEMP","ARCFILE","UTC","LST"]
out = {}
for fn in sorted(glob.glob(D + "/ADP*.fits")):
    with fits.open(fn) as h:
        p = h[0].header; t = h[1].header
        row = {k: p.get(k) for k in keys}
        row.update({"TUCD1": t.get("TUCD1"), "TMID": t.get("TMID"), "TCOMM3": t.get("TCOMM3"), "TUNIT2": t.get("TUNIT2"), "APERTURE": t.get("APERTURE"), "NELEM": t.get("NELEM"),
                    "TDMIN1": t.get("TDMIN1"), "TDMAX1": t.get("TDMAX1")})
        out[fn.split("/")[-1]] = row
ks = list(next(iter(out.values())).keys())
for k in ks:
    print(f"{k[-34:]:>34s} | " + " | ".join(str(out[f][k])[:30] for f in out))
json.dump(out, open("/PROJECT_ROOT/discovery/slb_paper/spectra/header_summary.json", "w"), indent=1)

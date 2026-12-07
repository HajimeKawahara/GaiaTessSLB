"""Frozen native primary photometry and Gaia epoch data; no orbit likelihood."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from astropy.table import Table
from astropy.time import Time
from joint_slb.data import _native, _bin, _sigma

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/compact_pilot_20261207/tic382044802"
OUT = BASE / "joint_primary_epochs"
SID = "4763604543604790272"
P_SEARCH = 21.705238857850134
T_SEARCH = 1345.3125657830751
TREF = T_SEARCH + 47 * P_SEARCH
ASTRO_REF_TCB_JD = 2457936.875
ASTRO_DOC = "https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def catalogue():
    path = BASE.parent / "gaia_parameters.csv"
    return next(r for r in csv.DictReader(path.open()) if r["source_id"] == SID)


def load_data(bin_minutes=10., window_days=1., write=True):
    phot, excluded, files, seen = [], [], {}, set()
    for path in sorted((BASE.parent / "sectors").glob(SID + "_*.json")):
        item = json.loads(path.read_text())
        if not item.get("complete"):
            continue
        row = item["sector"]; sector = int(row["sector"])
        assert sector not in seen
        seen.add(sector)
        if row["provenance"] not in ["SPOC", "TESS-SPOC"]:
            excluded.append(dict(sector=sector, reason="QLP alternative photometry excluded from calibrated PDCSAP fit."))
            continue
        assert sha(ROOT / row["path"]) == row["sha256"]
        t, f, err, cadence, meta = _native(row)
        assert meta["column"] == "PDCSAP_FLUX" and meta["error_column"] == "PDCSAP_FLUX_ERR"
        for cycle in range(int(np.floor((t.min()-T_SEARCH)/P_SEARCH)), int(np.ceil((t.max()-T_SEARCH)/P_SEARCH))+1):
            center = T_SEARCH + cycle * P_SEARCH
            chosen = abs(t-center) < window_days
            if chosen.sum() < 30:
                continue
            tt, ff, ee = t[chosen], f[chosen], err[chosen]
            inside = abs(tt-center) < .14
            if (inside.sum() < .6*.28/cadence or
                    np.diff(tt[inside]).max(initial=0) > max(.04,2.5*cadence) or
                    np.sum(tt<center-.25) < 10 or np.sum(tt>center+.25) < 10):
                excluded.append(dict(sector=sector, cycle=cycle, reason="Insufficient primary or baseline coverage; no flux selection."))
                continue
            if not np.all(np.isfinite(ee) & (ee > 0)):
                raise ValueError("Missing native PDCSAP errors")
            bt, bf, be, exposure, counts = _bin(tt,ff,ee,cadence,bin_minutes)
            if len(bt) < 20:
                continue
            phase = ((bt-T_SEARCH)/P_SEARCH+.5) % 1 - .5
            assert np.max(abs(phase)) < .05  # Only primary windows, never secondary.
            phot.append(dict(time=bt,flux=bf,error=be,exposure=exposure,
                             native_count=counts.astype(int),sector=sector,cycle=cycle,
                             kind="primary",center=center,provenance=row["provenance"],
                             path=row["path"],**meta))
            files[row["path"]] = row["sha256"]
    phot.sort(key=lambda r:r["center"])
    keys = [(r["sector"],r["cycle"]) for r in phot]
    assert len(set(keys)) == len(keys)
    rv_path = BASE / "gaia_epochs/epoch_rv_valid.csv"
    rows = list(csv.DictReader(rv_path.open()))
    assert len({r["transit_id"] for r in rows}) == len(rows)
    rv = {key:np.array([float(r[col]) for r in rows]) for key,col in
          [("time","btjd_tdb"),("velocity","radial_velocity_kms"),("error","radial_velocity_error_kms")]}
    # Reconstruct TDB times from original barycentric TCB values, with no extra Roemer correction.
    rv_t = Time(2455197.5,np.array([float(r["obs_time_rv_tcb_offset_days"]) for r in rows]),format="jd",scale="tcb")
    np.testing.assert_allclose(rv["time"],rv_t.tdb.jd-2457000,atol=1e-9,rtol=0)
    af_path = BASE / "gaia_epochs/epoch_astrometry_af.csv"
    af = list(csv.DictReader(af_path.open()))
    assert len({(r["transit_id"],r["ccd"]) for r in af}) == len(af)
    ids, ix = np.unique([r["transit_id"] for r in af],return_inverse=True)
    ast = {key:np.array([float(r[col]) for r in af]) for key,col in
           [("time","btjd_tdb"),("al","centroid_pos_al_mas"),("error","centroid_pos_error_al_mas"),
            ("theta_deg","scan_pos_angle_deg"),("parallax_factor","parallax_factor_al"),("colour_factor","colour_factor_al")]}
    ns = np.array([int(r["obs_time_tcb_ns_since_j2010"]) for r in af],dtype=np.int64)
    corr = np.array([float(r["obs_time_bary_corr_ns"]) for r in af])
    bary = Time(2455197.5,(ns+corr)/86400e9,format="jd",scale="tcb")
    np.testing.assert_allclose(ast["time"],bary.tdb.jd-2457000,atol=1e-9,rtol=0)
    ast.update(transit_index=ix,transit_ids=ids,
               years_from_ref=(bary.tcb.jd-ASTRO_REF_TCB_JD)/365.25)
    tab = Table.read(BASE / "gaia_epochs/epoch_astrometry.ecsv")
    ast["nu_eff_sigma"] = float(tab["nu_eff_error"][0])
    ast["ra0_deg"],ast["dec0_deg"] = float(tab["ra0"][0]),float(tab["dec0"][0])
    assert all(np.isfinite(ast[k]).all() for k in ["time","al","error","theta_deg","parallax_factor","colour_factor"])
    cat = catalogue()
    star = dict(mass=float(cat["mass_flame"]),radius=float(cat["radius_flame"]),teff=float(cat["teff"]))
    for path in [rv_path,af_path,BASE/"gaia_epochs/epoch_astrometry.ecsv",BASE.parent/"gaia_parameters.csv"]:
        files[str(path.relative_to(ROOT))] = sha(path)
    model_inputs=(list((ROOT/"data/raw/wd_model").glob("seq_*_thick.txt"))+
                  list((ROOT/"data/raw/slc6_wd_extension").glob("seq_*_thick.txt"))+
                  [ROOT/"data/raw/wd_model/tess_response.xml",ROOT/"data/raw/wd_model/gaia_g_response.xml"])
    for path in sorted(model_inputs):
        files[str(path.relative_to(ROOT))] = sha(path)
    manifest = dict(target="SLC6 / TIC 382044802",source_id=SID,phot_event_count=len(phot),
                    phot_points=sum(len(r["time"]) for r in phot),rv_points=len(rows),
                    astrometry_ccds=len(af),astrometry_transits=len(ids),bin_minutes=bin_minutes,
                    half_window_days=window_days,model_reference_btjd=TREF,
                    selection_ephemeris=dict(period_days=P_SEARCH,epoch_btjd=T_SEARCH),
                    events=[{k:r[k] for k in ["sector","cycle","center","kind","path"]}|{"points":len(r["time"])} for r in phot],
                    excluded=excluded,files=files,
                    photometry="QUALITY=0 native PDCSAP, original errors; no detrending, no flux clipping, no secondary exposures. Integrated 10-minute bins reject internal cadence gaps.",
                    gaia="Epoch RV and AF CCD astrometry only. No catalogue orbital/parallax likelihood; catalogue supplies initializer, broad stellar priors, and tentative parallax zero-point prior.",
                    astrometry_noise="centroid_pos_error_al already contains IPD and calibration noise; do not re-add AGIS source excess noise. Additional white and transit-correlated noise inferred.",
                    astrometry_reference="AL = East*sin(theta) + North*cos(theta) + parallax_factor*parallax; original local tangent point retained.",
                    astrometry_doc=ASTRO_DOC,star=star,
                    stellar_priors="Independent Gaussian FLAME mass/radius with 15% floors; teff with 200 K floor. Conditional stellar assumptions, not independent dynamical mass data.")
    if write:
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/"input_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return dict(phot=phot,rv=rv,ast=ast,star=star,catalogue=cat,manifest=manifest)

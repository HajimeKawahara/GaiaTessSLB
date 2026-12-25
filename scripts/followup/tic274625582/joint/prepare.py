"""Reduce the frozen survey archive to the joint-fit observations."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time

from ..measure import CAT, META, PERIOD, T0, inputs, mad
from scripts.tic63082902.inputs import REF_TCB, bin10

SID = 1419782601691058304
DATA = CAT / "joint"
SURVEY = Path("results/selection6_search_20261223")
assert int(META["source_id"]) == SID and META["tic_id"] == "274625582"


def extract(cut, pipe, profile, cadence):
    # Frozen target PRF and an independently fitted background plane per frame.
    d, b = fits.getdata(cut, 1), fits.getdata(pipe, 1)
    y, err = (np.array(d[k], float).reshape(-1, 81) for k in ("FLUX", "FLUX_ERR"))
    good = (d["QUALITY"] == 0) & np.isfinite(d["TIME"])
    good &= (np.isfinite(y + err) & (err > 0)).all(1)
    y, err = y[good], err[good]
    obs = d["TIME"][good] - d["TIMECORR"][good]
    clock = b["TIME"] - b["TIMECORR"]
    valid = np.flatnonzero(np.isfinite(clock))
    j = np.searchsorted(clock[valid], obs).clip(1, len(valid) - 1)
    j -= abs(clock[valid[j-1]] - obs) < abs(clock[valid[j]] - obs)
    j = valid[j]
    t = b["TIME"][j].astype(float)
    assert max(abs(clock[j] - obs)) < .25 * cadence and min(np.diff(t)) > 0
    v, u = np.indices((9, 9))
    design = np.column_stack((profile, np.ones(81), (u.ravel()-4)/4, (v.ravel()-4)/4))
    sigma = np.median(err, axis=0)
    w = np.linalg.pinv(design / sigma[:, None])[0] / sigma
    np.testing.assert_allclose(w @ design, [1, 0, 0, 0], atol=1e-10)
    f = y @ w
    f = f / np.median(f) - 1
    dy = np.sqrt((err**2) @ (w**2))
    dy *= mad(np.diff(f)) / np.sqrt(2) / np.median(dy)
    return t, f, dy


def photometry(path):
    phot, windows, skipped = [], [], []
    archive = inputs()
    for s in archive["sectors"].tolist():
        cad = META["sectors"][str(s)]["cadence"]
        def find(match):
            name, = [k for k in META["inputs"] if match in k and f"s{s:04}" in k]
            return path(name, META["inputs"][name])
        t, y, err = extract(find("astrocut.fits"), find("hlsp_tess-spoc"),
                            archive[f"s{s}_profiles"][0].astype(float), cad)
        for kind, offset in [("primary", 0.), ("secondary", .5)]:
            a = (t - T0) / PERIOD - offset
            for k in range(int(np.ceil(a.min())), int(np.floor(a.max())) + 1):
                c = T0 + (k + offset) * PERIOD
                x = t - c
                use = abs(x) < 1.
                core = x[abs(x) < .14]
                row = dict(sector=s, cycle=k, kind=kind, center=c)
                if len(core) < .6 * .28 / cad or np.diff(core).max(initial=0) > max(.04, 2.5*cad):
                    skipped.append(dict(row, reason="core"))
                    continue
                if min(sum(use & (x < -.25)), sum(use & (x > .25))) < 10:
                    skipped.append(dict(row, reason="baseline"))
                    continue
                if cad >= .99 / 144:
                    tt, f, e, ex = t[use], y[use], err[use], np.full(use.sum(), cad)
                else:
                    tt, f, e, ex = bin10(t[use], y[use], err[use], cad)
                assert len(tt) >= 20 and min(e) > 0
                windows.append(dict(row, n=len(tt), native=int(use.sum()), error_ppm=float(np.median(e)*1e6)))
                phot.append(np.column_stack((tt, f, e, ex, tt-c)))
    arr = np.vstack(phot)
    assert len(np.unique(arr[:, 0])) == len(arr)
    return dict(phot=arr, ix=np.cumsum([0] + [len(r) for r in phot]),
                sec=np.array([r["kind"] == "secondary" for r in windows])), windows, skipped


def gaia(path):
    def read(kind):
        data = Table.read(path(SURVEY/"followup"/str(SID)/f"epoch_{kind}.ecsv"))
        assert np.all(data["source_id"] == SID) and len(set(data["transit_id"])) == len(data)
        return data
    v = read("rv")
    use = (np.char.lower(np.array(v["rv_validity_flag"], str)) == "true") & (v["rv_invalid_reason"] == 0)
    use &= np.isfinite(v["radial_velocity"] + v["radial_velocity_error"] + v["obs_time_rv"])
    v = v[use & (v["radial_velocity_error"] > 0)]
    t = Time(2455197.5, np.asarray(v["obs_time_rv"], float), format="jd", scale="tcb")
    rv = np.column_stack((t.tdb.jd-2457000, v["radial_velocity"], v["radial_velocity_error"], np.zeros(len(v))))
    a = read("astrometry")
    rows, ids = [], []
    for r in a:
        for j in range(1, 10):
            y, err, angle, color = [float(r[key][j]) for key in
                ("centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle", "colour_factor_al")]
            if not r["used_by_agis_al"][j] or not np.isfinite(y+err+angle) or err <= 0:
                continue
            ns = int(r["obs_time_tcb"][j]) + float(r["obs_time_bary_corr"])
            rows.append((ns/86400e9, y, err, angle, r["parallax_factor_al"], color))
            ids.append((r["transit_id"], j))
    ii = np.argsort(np.array(rows)[:, 0])
    d, y, err, angle, pf, color = np.array(rows)[ii].T
    ids = np.array(ids, np.int64)[ii]
    ax = np.r_[0, 1+np.flatnonzero(np.diff(ids[:, 0])), len(ids)]
    assert len(ax)-1 == len(set(ids[:, 0])) and len(set(map(tuple, ids))) == len(ids)
    time = Time(2455197.5, d, format="jd", scale="tcb")
    dt = (time.jd - REF_TCB) / 365.25
    star = META["stars"][0]
    st, ct = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
    y -= dt * (float(star["pmra"])*st + float(star["pmdec"])*ct) + float(META["pulse"]["plx_bias"])*pf
    ast = np.column_stack((time.tdb.jd-2457000, y, err, ct, st, pf, 100*st, 100*ct,
                           100*dt*st, 100*dt*ct, float(a["nu_eff_error"][0])*color, .02*pf))
    return dict(rv=np.asarray(rv, float), ast=ast, ax=ax, af_ids=ids,
                rv_ids=np.asarray(v["transit_id"], np.int64))


def main(root):
    pins = {}
    def path(name, expected=None):
        p = root / name
        h = sha256(p.read_bytes()).hexdigest()
        assert expected is None or h == expected
        pins[str(name)] = h
        return p
    obs, windows, skipped = photometry(path)
    obs.update(gaia(path))
    tic = json.loads(path(f"data/raw/mast/tic_{SID}.json").read_text())["data"][0]
    assert int(tic["ID"]) == 274625582 and int(tic["GAIA"]) == SID
    assert all(np.isfinite(x).all() for x in obs.values())
    star = [float(META["pulse"][k]) for k in ("primary_mass", "primary_radius")] + [tic["Teff"]]
    info = dict(star=star, windows=windows, skipped=skipped, sha256=pins,
                series_sha256=META["series_sha256"], source_id=str(SID), tic_id="274625582")
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA/"observations.npz", **obs)
    (DATA/"inputs.json").write_text(json.dumps(info, indent=2)+"\n")
    print(star, {k:v.shape for k,v in obs.items()})
    print([(e["sector"],e["kind"],e["n"],round(e["error_ppm"])) for e in windows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    main(parser.parse_args().archive)

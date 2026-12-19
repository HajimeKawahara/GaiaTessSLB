"""Build a local, event-level Selection 3 review catalog. No network requests."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import numpy as np
from astropy.table import Table
from astropy.timeseries import LombScargle

from scripts.common.pulse_search import fit_pulse
from scripts.search.selection3_single_images import (
    ROOT, BASE, PIX, OUT, camera, events, targets,
)
from scripts.search.selection3_review import write_table

CAT = ROOT / "catalogs/selection3_singles"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def data(r):
    with np.load(ROOT / "data/processed" / (r["label"] + ".npz")) as z:
        flux = dict(z)
    with np.load(PIX / (r["event_id"] + ".npz")) as z:
        return flux, dict(z)


def measure(r, sky, comparison):
    sid, key = r["source_id"], r["event_id"]
    star = targets[sid]
    m = json.loads((BASE / "sectors" / f"{sid}_s{int(r['sector']):04d}.json").read_text())["sector"]
    cam, ccd = camera(ROOT / m["path"])
    p = json.loads((PIX / (key + ".json")).read_text())
    assert p["complete"] and not p["allowed_quality_bits"] and key == p["event_id"]
    assert int(sky["n_early"]) + int(sky["n_late"]) == p["in_event_image_cadences"]
    assert all(int(x["camera"]) == cam and x["tic_id"] != r["tic_id"] for x in comparison)
    controls = np.array([float(x["formal_snr"]) for x in comparison])
    flux, _ = data(r)
    t = flux["time"]
    c, w = float(r["center_btjd"]), float(r["duration_days"])
    gap = np.diff(t) > max(.07, 3 * float(r["search_bin_days"]))
    edge = min(abs(np.r_[t[0], t[-1], t[:-1][gap], t[1:][gap]] - c))
    fits = json.loads((BASE / "screen/targets" / (sid + ".json")).read_text())["repeated_local_fits"]
    times = next(x["fits"] for x in fits if x["event_id"] == key)
    times = [x for x in times if x["series"] == "raw"]
    raw = json.loads(r["raw_local_fit"])
    other = [x["local_snr"] for x in times if x["cycle"] != 0]
    with np.load(ROOT / star["orbit_sample_path"]) as orbit:
        b = np.nanmedian(orbit["impact"])
    extra = {}
    if r["pattern"] == "VAR":
        freq, power = LombScargle(t, flux["flux"]).autopower(
            minimum_frequency=.12, maximum_frequency=2.5, samples_per_peak=100)
        extra["periodogram_days"] = float(1 / freq[power.argmax()])
    row = dict(review_id=r["rank"], subset=r["subset"], tic_id=r["tic_id"],
               gaia_dr4_source_id=sid, sector=int(r["sector"]), camera=cam, ccd=ccd,
               ra_deg=float(star["ra"]), dec_deg=float(star["dec"]),
               center_btjd=round(c, 8), duration_days=round(w, 7),
               disposition=r["disposition"], pattern=r["pattern"], evidence=r["evidence"],
               product=r["provenance"], flux_column=m["flux_column"],
               bin_min=round(float(r["search_bin_days"])*1440, 4), score=round(float(r["score"]), 4),
               search_ppm=round(float(r["amplitude_ppm"]), 2),
               prepared_ppm=round(raw["amplitude_ppm"], 2), local_snr=round(raw["local_snr"], 3),
               sap_ppm=round(float(r["sap_amplitude_ppm"]), 2) if r["sap_amplitude_ppm"] else None,
               aperture_ppm=round(p["independent_aperture_amplitude_ppm"], 2),
               edge_days=round(float(edge), 6),
               offset_pix=p["difference_offset_pixels"], positive_fraction=p["positive_difference_in_target_aperture"],
               controls_n=len(controls), controls_pos=int(sum(controls > 3)), controls_neg=int(sum(controls < -3)),
               cycles=len({f["cycle"] for f in times}), other_max_snr=max(other, default=None),
               orbit=star["solution_type"], period_days=float(star["period_days"]), period_error_days=float(star["period_error_days"]),
               inclination_deg=float(star["inclination_deg"]), inclination_error_deg=float(star["inclination_error_deg"]),
               impact_median=round(float(b), 4), draws=int(r["sample_draws"]),
               rv_overlap=float(r["all_orbit_contact_fraction"]), geometry_n=int(r["geometry_draws"]),
               compact_n=int(r["compact_draws"]), repeat_priority=r["repeat_priority"] == "True",
               event_id=key, lc_uri=m["uri"], cutout_url=p["url"])
    row.update({k: int(v) if k.startswith("n_") or k == "sky_pixels" else float(v)
                for k, v in sky.items() if k != "rank"})
    assert row["cycles"] == json.loads(r["raw_repeat_summary"])["local_unique_cycles"]
    calibration = dict(review_id=r["rank"], event_id=key, cutout=p["cutout_path"],
                       url=p["url"], sha256=digest(ROOT / p["cutout_path"]),
                       lc_path=m["path"], processed_sha256=digest(ROOT / "data/processed" / (r["label"] + ".npz")),
                       lc_sha256=digest(ROOT / m["path"]), **extra)
    return row, calibration


def pair_checks(rows):
    """Test two event windows against the same sampled conjunction ephemeris."""
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["gaia_dr4_source_id"]].append(r)
    pairs = []
    for sid, group in grouped.items():
        if len(group) < 2:
            continue
        with np.load(ROOT / targets[sid]["orbit_sample_path"]) as z:
            t0, p, central = z["t0"], z["period"], z["duration_central"]
            usable = z["usable"]
        windows = {}
        for r in group:
            t, w = r["center_btjd"], r["duration_days"]
            duration = np.where(np.isfinite(central) & (central > 0), central, w)
            cycle = np.rint((t-t0) / p)
            overlap = abs(t-t0-cycle*p) < (np.maximum(.02, duration) + max(.02, w)) / 2
            assert abs(np.mean(overlap)-r["rv_overlap"]) < 1e-10
            for prev, (pc, po) in windows.items():
                joint = overlap & po & (cycle != pc)
                pairs.append(dict(first_id=prev, second_id=r["review_id"], tic_id=r["tic_id"],
                                  draws=len(p), joint_timing_n=int(sum(joint)),
                                  joint_timing_and_compact_n=int(sum(joint & usable))))
            windows[r["review_id"]] = cycle, overlap
    write_table(CAT / "pairs.csv", pairs)


def dip_check(rows):
    """Compare the two shoulders of repeated deep minima in TIC 233126177."""
    pair = [r for r in rows if r["review_id"] in (6, 55)]
    assert [r["tic_id"] for r in pair] == ["233126177"] * 2
    sid = pair[0]["gaia_dr4_source_id"]
    minima = []
    for r in pair:
        m = json.loads((BASE / "sectors" / f"{sid}_s{r['sector']:04d}.json").read_text())["sector"]
        with np.load(ROOT / "data/processed" / (m["label"] + ".npz")) as z:
            near = abs(z["time"]-r["center_btjd"]) < 2.5*r["duration_days"]
            minima.append(float(z["time"][near & (z["flux"] < -.008)].mean()))
    cycles = round((minima[1]-minima[0])/pair[0]["period_days"])
    period = (minima[1]-minima[0])/cycles
    records = []
    for path in sorted((BASE / "sectors").glob(f"{sid}_s*.json")):
        d = json.loads(path.read_text())
        if not d["complete"]:
            continue
        m = d["sector"]
        with np.load(ROOT / "data/processed" / (m["label"] + ".npz")) as z:
            t = z["time"]
            cycle = round((np.median(t)-minima[0])/period)
            center = minima[0] + cycle*period
            if not np.any(abs(t-center) < 2.):
                continue
            out = dict(sector=m["sector"], cycle=cycle, dip_btjd=center,
                       n_deep=int(sum((abs(t-center) < .23) & (z["flux"] < -.008))))
            for side, r, ref in zip(("before", "after"), pair, minima):
                for key in ("flux", "sap"):
                    y = z[key].copy()
                    y[abs(t-center) < .23] = np.nan
                    fit = fit_pulse(t, y, center + (r["center_btjd"] - ref),
                                    r["duration_days"], bin_days=m["search_bin_days"])
                    for field, col in (("amplitude_ppm", "ppm"), ("local_snr", "snr")):
                        out[f"{side}_{key}_{col}"] = round(fit[field], 3) if fit else None
            records.append(out)
    write_table(CAT / "dip_check.csv", records)


def build():
    CAT.mkdir(parents=True, exist_ok=True)
    controls = defaultdict(list)
    for x in load_csv(OUT / "controls.csv"):
        controls[int(x["rank"])].append(x)
    sky = {int(x["rank"]): x for x in load_csv(OUT / "sky.csv")}
    rows, inputs = zip(*(measure(r, sky[r["rank"]], controls[r["rank"]]) for r in events()))
    fresh = [r for r in rows if r["subset"] == "new"]
    assert len(fresh) == 127 and len(set(r["tic_id"] for r in fresh)) == 96
    assert {r["disposition"] for r in rows} == {"FP", "likely_FP", "unresolved"}
    fp = [r for r in fresh if r["disposition"] == "FP"]
    pair_checks(rows)
    dip_check(rows)
    write_table(CAT / "review.csv", list(rows))
    write_table(CAT / "false_positives.csv", fp)
    write_table(OUT / "inputs.csv", list(inputs))
    table = Table({k: [r[k] if r[k] is not None else np.nan for r in rows] for k in rows[0]})
    table.write(CAT / "review.fits", overwrite=True)
    copy = Table.read(CAT / "review.fits")
    assert list(copy["gaia_dr4_source_id"]) == [r["gaia_dr4_source_id"] for r in rows]
    assert len(copy) == len(rows) == 137
    for label, group in (("new", fresh), ("all", rows)):
        print(label, len(group), "events", len(set(r["tic_id"] for r in group)), "targets")
        print(Counter(r["disposition"] for r in group), Counter(r["pattern"] for r in group if r["disposition"] == "FP"))
        print("near gap or edge", sum(r["edge_days"] < max(.2, r["duration_days"]) for r in group),
              "other epochs", sum(r["cycles"] > 1 for r in group),
              "repeat priority", sum(r["repeat_priority"] for r in group))


if __name__ == "__main__":
    build()

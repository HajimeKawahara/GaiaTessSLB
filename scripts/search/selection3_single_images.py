"""Rebuild the Selection 3 single-event pixel, sky and comparison-star measurements."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import re

import numpy as np
from astropy.io import fits

from scripts.common.archive import ROOT
from scripts.common.pulse_search import fit_pulse, template
from scripts.search.selection3_review import write_table

BATCH = "selection3_search_20261212"
os.environ["GAIA_TESS_BATCH"] = BATCH
from scripts.pixels import pixel_vet

BASE = ROOT / "results" / BATCH
OUT = BASE / "vetting/single_review"
PIX = OUT / "pixels"
PIX.mkdir(parents=True, exist_ok=True)
pixel_vet.PIX = PIX


def events():
    with (BASE / "screen/single_metrics.csv").open() as f:
        selected = {r["event_id"]: r for r in csv.DictReader(f) if r["review_priority"] == "high"}
    with Path(__file__).with_name("selection3_single_decisions.csv").open() as f:
        decisions = list(csv.DictReader(f))
    assert len(selected) == len(decisions) == 137
    assert set(selected) == {r["event_id"] for r in decisions}
    for i, decision in enumerate(decisions, 1):
        assert int(decision["rank"]) == i
        yield {**selected[decision["event_id"]], **decision, "rank": i}


def fetch(event):
    try:
        result = pixel_vet.inspect(event)
        return {"rank": event["rank"], **result}
    except Exception as exc:
        return {"rank": event["rank"], "event_id": event["event_id"], "complete": False, "error": str(exc)}


def pixels():
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = []
        for result in pool.map(fetch, events()):
            records.append(result)
            if not result["complete"] or len(records) % 10 == 0:
                print(result["rank"], result.get("error", "OK"), flush=True)
    (OUT / "pixel_status.json").write_text(json.dumps(records, indent=2) + "\n")
    if not all(r["complete"] for r in records):
        raise RuntimeError("Missing cutouts. Inspect pixel_status.json.")


with (BASE / "targets.csv").open() as stream:
    targets = {r["source_id"]: r for r in csv.DictReader(stream)}


def camera(path):
    with path.open("rb") as f:
        header = f.read(5760)
    return tuple(int(re.search(key + rb"\s*=\s*([1-4])", header)[1]) for key in (b"CAMERA ", b"CCD "))


def unit(sid):
    star = targets[sid]
    a, d = np.radians([float(star["ra"]), float(star["dec"])])
    return np.array([np.cos(a)*np.cos(d), np.sin(a)*np.cos(d), np.sin(d)])


def sector(group):
    sector_no = int(group[0]["sector"])
    selected = {}
    for row in group:
        sid = row["source_id"]
        meta = json.loads((BASE / "sectors" / f"{sid}_s{sector_no:04d}.json").read_text())["sector"]
        selected[row["rank"]] = (row, camera(ROOT / meta["path"]), unit(sid))
    controls = []
    for f in sorted((BASE / "sectors").glob(f"*_s{sector_no:04d}.json")):
        d = json.loads(f.read_text())
        if not d["complete"]:
            continue
        m = d["sector"]
        cam, ccd = camera(ROOT / m["path"])
        if not any(cam == det[0] for _, det, _ in selected.values()):
            continue
        location = unit(m["source_id"])
        with np.load(ROOT / "data/processed" / (m["label"] + ".npz")) as z:
            t, y = z["time"], z["flux"]
        for rank, (row, det, center) in selected.items():
            if cam != det[0] or row["tic_id"] == str(m["tic_id"]) or center @ location >= np.cos(np.radians(.05)):
                continue
            c, w = float(row["center_btjd"]), float(row["duration_days"])
            fit = fit_pulse(t, y, c, w, bin_days=m["search_bin_days"])
            if fit:
                controls.append((rank, m["tic_id"], m["source_id"], cam, ccd, m["provenance"],
                                 fit["amplitude_ppm"], fit["local_snr"]))
    return controls


def comparisons():
    groups = defaultdict(list)
    for r in events():
        groups[r["sector"]].append(r)
    with (OUT / "controls.csv").open("w", newline="") as stream, ProcessPoolExecutor(max_workers=5) as pool:
        writer = csv.writer(stream)
        writer.writerow(["rank", "tic_id", "source_id", "camera", "ccd", "provenance", "amplitude_ppm", "formal_snr"])
        for records in pool.map(sector, groups.values()):
            writer.writerows(records)
    print("Control fits complete", len(groups), "sectors")


def check(row):
    key = row["event_id"]
    d = json.loads((PIX / (key + ".json")).read_text())
    c, w = d["center_btjd"], d["duration_days"]
    hw = max(1.5, 2.5*w)
    with fits.open(ROOT / d["cutout_path"]) as h:
        a = h[1].data
        q = (a["QUALITY"] == 0) & (abs(a["TIME"] - c) < hw)
        t = a["TIME"][q].astype(float)
        cube = a["FLUX"][q].astype(float)
    shape = template(t, c, w)
    z = (t-c)/hw
    x, y = d["target_pixel"]
    yy, xx = np.indices((9, 9))
    radius = np.hypot(xx-x, yy-y)
    good = np.isfinite(cube).all(axis=0)
    outer = (radius > 3) & good
    ap = (radius < 1.6) & good
    design = np.column_stack([np.ones(len(z)), z, z*z, shape])
    coef = np.linalg.pinv(design)[-1]
    # Fix the background pixel mask using out-of-event levels.
    ref = np.nanmedian(cube[abs(t-c) > .7*w], axis=0)
    sky = outer & (ref <= np.percentile(ref[outer], 40))
    bg = np.mean(cube[:, sky], axis=1)
    corr = cube - bg[:, None, None]
    amp = (coef @ corr[:, ap].sum(axis=1))*1e6/d["median_target_aperture_electrons_per_sec"]
    delta = (coef @ corr.reshape(len(cube), -1)).reshape(9,9)
    # Positive and negative pulse-shaped flux in the cutout, independent of a centroid threshold.
    low = np.unravel_index(np.nanargmin(delta), delta.shape)
    high = np.unravel_index(np.nanargmax(delta), delta.shape)
    before, after = (shape > 0) & (t < c), (shape > 0) & (t >= c)
    return dict(rank=row["rank"], n_early=int(before.sum()), n_late=int(after.sum()),
                fixed_sky_ppm=round(amp,2), sky_pixels=int(sky.sum()),
                max_delta_eps=round(delta[high],4), max_dist_pix=round(radius[high],3),
                min_delta_eps=round(delta[low],4), min_dist_pix=round(radius[low],3))


if __name__ == "__main__":
    pixels()
    comparisons()
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_table(OUT / "sky.csv", list(pool.map(check, events())))


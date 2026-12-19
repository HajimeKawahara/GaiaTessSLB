"""Refit archived Selection 1 and 2 events and same-camera comparison stars."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
import json
import numpy as np

from scripts.common.pulse_search import fit_pulse
from scripts.search.selection12_single_images import ROOT, BASE, OUT, BATCHES, events, read
from scripts.search.selection3_review import write_table
import re


def camera(path):
    with path.open("rb") as f:
        header = f.read(5760)
    return tuple(int(re.search(key + rb"\s*=\s*([1-4])", header)[1]) for key in (b"CAMERA ", b"CCD "))


def metadata(batch):
    path = BASE / batch
    if (path / "searched_sectors.csv").is_file():
        yield from read(path / "searched_sectors.csv")
    else:
        for checkpoint in sorted((path / "sectors").glob("*.json")):
            rec = json.loads(checkpoint.read_text())
            if rec["complete"]:
                yield rec["sector"]


def index():
    files = []
    for s, batches in BATCHES.items():
        for batch in batches:
            for m in metadata(batch):
                cam, ccd = camera(ROOT / m["path"])
                row = {k: m.get(k) for k in ("label", "source_id", "tic_id", "sector", "search_bin_days",
                                               "provenance", "flux_column", "path", "uri", "sha256")}
                files.append(dict(row, selection=s, batch=batch, camera=cam, ccd=ccd))
    assert len(files) == len({x["label"] for x in files}) == 90348
    write_table(OUT / "sectors.csv", files)


def coords(star):
    a, d = np.radians([float(star["ra"]), float(star["dec"])])
    return np.array([np.cos(a)*np.cos(d), np.sin(a)*np.cos(d), np.sin(d)])


@lru_cache(maxsize=16)
def series(label):
    with np.load(ROOT / "data/processed" / (label + ".npz")) as z:
        return dict(z)


def local(r):
    c, w, dt = [float(r[k]) for k in ("center_btjd", "duration_days", "search_bin_days")]
    data = series(r["label"])
    t, y = data["time"], data["flux"]
    fit = fit_pulse(t, y, c, w, bin_days=dt)
    near = abs(t-c) < max(1.5, 2.5*w)
    gap = np.diff(t) > max(.07, 3*dt)
    edge = min(abs(np.r_[t[0], t[-1], t[:-1][gap], t[1:][gap]] - c))
    result = {"edge_days": round(float(edge), 6)}
    for key in ("flux", "sap", "background", "cx", "cy"):
        if key not in data:
            continue
        f = fit if key == "flux" else fit_pulse(t, data[key], c, w, bin_days=dt)
        if f:
            name = "prepared" if key == "flux" else key
            result[name+"_snr"] = round(f["local_snr"], 3)
            if key in ("flux", "sap"):
                result[name+"_ppm"] = round(f["amplitude_ppm"], 2)
    # Depth below the local median outside the selected window.
    u = y[near & (abs(t-c) > w/2)]
    result["dip_ppm"] = round(float((np.nanmedian(u)-np.nanpercentile(u, 2))*1e6), 2)
    if fit:
        inside = (abs(t-c)<w/2) & np.isfinite(y)
        x = (t[inside]-c) / fit["half_window"]
        residual = y[inside] - np.polynomial.polynomial.polyval(x, fit["baseline"])
        if len(residual) > 1:
            positive = np.maximum(0., residual)
            result["peak_share"] = round(float(positive.max()/positive.sum()), 4) if positive.sum() else None
    return result


def controls(task):
    group, selected = task
    all_fits = []
    for m in group:
        sid = m["source_id"]
        coords0 = units[sid]
        t = y = None
        for r in selected:
            if m["tic_id"] == r["tic_id"] or units[r["source_id"]] @ coords0 >= np.cos(np.radians(.05)):
                continue
            if t is None:
                d = series(m["label"])
                t, y = d["time"], d["flux"]
            f = fit_pulse(t, y, float(r["center_btjd"]), float(r["duration_days"]), bin_days=float(m["search_bin_days"]))
            if f:
                all_fits.append(dict(review_id=r["review_id"], tic_id=m["tic_id"], ccd=m["ccd"],
                                     snr=f["local_snr"], ppm=f["amplitude_ppm"]))
    return all_fits


def per_star(task):
    sid, group = task
    star = stars[sid]
    s = group[0]["selection"]
    if s == 1:
        file = ROOT / "data/orbit_samples" / (sid + ".npz")
    else:
        file = ROOT / "data/compact_orbit_samples_20261207" / (star["orbit_key"] + ".npz")
    with np.load(file) as f:
        sample = dict(f)
    p, t0, duration = (sample[k] for k in ("period", "t0", "duration"))
    good = sample["usable"].astype(bool) & np.isfinite(t0) & np.isfinite(duration) & np.isfinite(p) & (p > 0)
    branches = len(set(sample["branch"]))
    period = float(star["period_days"])
    results, cycles, overlaps = [], [], {}
    for r in group:
        c, w = float(r["center_btjd"]), float(r["duration_days"])
        k = np.rint((c-t0)/p)
        overlap = good & (abs(t0+k*p-c) < (w + np.maximum(.02, duration))/2)
        rid = r["review_id"]
        overlaps[rid] = (k, overlap)
        repeat = []
        for m in by_sid[sid]:
            d = series(m["label"])
            t = d["time"]
            if not len(t):
                continue
            n0 = int(np.ceil((t.min()-c)/period))
            n1 = int(np.floor((t.max()-c)/period))
            for n in range(n0, n1+1):
                f = fit_pulse(t, d["flux"], c+n*period, w, bin_days=float(m["search_bin_days"]))
                if f:
                    repeat.append(dict(review_id=rid, sector=m["sector"], cycle=n, ppm=f["amplitude_ppm"],
                                       error=f["error_ppm"], snr=f["local_snr"]))
        cycles.extend(repeat)
        different = [a["snr"] for a in repeat if a["cycle"] != 0]
        ncycles = len(set(a["cycle"] for a in repeat))
        coherent = False
        if ncycles >= 3:
            amp = np.array([a["ppm"] for a in repeat])
            weights = np.array([a["error"] for a in repeat])**-2
            mean = np.average(amp, weights=weights)
            chi = sum(weights*(amp-mean)**2)/(len(amp)-1)
            coherent = bool(mean*np.sqrt(weights.sum()) >= 4 and np.mean(amp>0) >= .8 and chi < 3)
        results.append(dict(review_id=rid, event_id=r["event_id"], **local(r),
                            cycles=ncycles, other_max_snr=round(max(different), 3) if different else None,
                            repeat_flag=coherent, branches=branches, orbit_rows=len(p),
                            usable_n=int(good.sum()), contact_n=int(overlap.sum()),
                            impact_median=round(float(np.nanmedian(sample["impact"])), 4)))
    pairs = []
    for i, j in combinations(overlaps, 2):
        a, in1 = overlaps[i]
        b, in2 = overlaps[j]
        pairs.append(dict(first_id=i, second_id=j, tic_id=group[0]["tic_id"], usable_n=int(good.sum()),
                          both_n=int(sum(in1 & in2 & (a != b)))))
    return results, cycles, pairs


if __name__ == "__main__":
    if not (OUT / "sectors.csv").exists():
        index()
    stars = {x["source_id"]: x for batches in BATCHES.values() for b in batches for x in read(BASE / b / "targets.csv")}
    units = {sid: coords(x) for sid, x in stars.items()}
    sectors = read(OUT / "sectors.csv")
    sectors_by_label = {m["label"]:m for m in sectors}
    by_sid, by_camera, camera_events, star_events = [defaultdict(list) for _ in range(4)]
    for m in sectors:
        by_sid[m["source_id"]].append(m)
        by_camera[m["selection"], m["sector"], m["camera"]].append(m)
    for r in events():
        m = sectors_by_label[r["label"]]
        assert all(r[k] == m[k] for k in ("source_id", "sector", "tic_id"))
        camera_events[m["selection"], m["sector"], m["camera"]].append(r)
        star_events[m["source_id"]].append(r)
    print(len(sectors), "sectors", len(star_events), "stars", len(camera_events), "camera groups", flush=True)
    with ProcessPoolExecutor(max_workers=9) as pool:
        results, fits, pairs = zip(*pool.map(per_star, star_events.items(), chunksize=5))
        for name, rows in zip(("photometry", "cycles", "pairs"), (results, fits, pairs)):
            write_table(OUT / (name+".csv"), [r for group in rows for r in group])
        print("Photometry and orbit checks done", flush=True)
        tasks = [(by_camera[key], rows) for key, rows in camera_events.items()]
        tasks.sort(key=lambda task: len(task[0])*len(task[1]), reverse=True)
        comparisons = pool.map(controls, tasks)
        write_table(OUT / "controls.csv", [r for g in comparisons for r in g])
        print("Control fits done", flush=True)

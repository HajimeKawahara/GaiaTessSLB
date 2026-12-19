"""Read original event ledgers, with no changes to the search or its decisions."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from scripts.common.archive import ROOT
from scripts.pixels import pixel_vet

BASE = ROOT / "results"
OUT = BASE / "selection12_single_review_20261212"
PIX = OUT / "pixels"
CAT = ROOT / "catalogs/selection12_singles"
BATCHES = {
    1: ("pilot_completion", "remaining231", "full_sample", "mass_boundary474", "coverage_extension_20261207"),
    2: ("compact_pilot_20261207", "compact_remaining_20261210"),
}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def events():
    for selection, batches in BATCHES.items():
        start = 0
        for batch in batches:
            for r in read(BASE / batch / "vetting_decisions.csv"):
                start += 1
                yield {**r, "batch": batch, "selection": selection, "review_id": f"S{selection}-{start:04d}"}


def inspect(r):
    if r["review_id"] == "S1-0199":
        return None  # Every image cadence in the pulse has QUALITY=128.
    if r["review_id"] in ("S1-0279", "S1-0392", "S1-0469", "S2-0015"):
        r = dict(r, pixel_allowed_quality_bits=2048)
    return pixel_vet.inspect(r)


OFFSETS = {
    "S1-1858": ("offset1858", 108.32901242174988, -8.779095510373903),
    "S2-0254": ("offset254", 16.26127494969656, 69.82093438574016),
    "S1-0299": ("offset299", 260.0662048138643, -50.77497621276444),
}


def edge_stamp(row):
    """Shift the cutout request only. Always measure at the star's WCS position."""
    from scripts.common.archive import http
    from zipfile import is_zipfile
    dest, ra, dec = OFFSETS[row["review_id"]]
    sec = int(row["sector"])
    url = ("https://mast.stsci.edu/tesscut/api/v0.1/astrocut?"
           f"ra={ra}&dec={dec}&x=9&y=9&units=px&sector={sec}")
    raw = pixel_vet.RAW
    try:
        pixel_vet.RAW = OUT / dest
        path = pixel_vet.RAW / "tesscut" / f"vet_tic{row['tic_id']}_s{sec:04d}_9x9.zip"
        if not is_zipfile(path):
            http(url, path, max_time=200)
        if not is_zipfile(path):
            raise ValueError(f"Missing offset cutout for {row['review_id']}")
        result = pixel_vet.inspect(row)
        result["url"] = url
        assert all(1.6 < v < 6.4 for v in result["target_pixel"])
        (PIX / (row["event_id"] + ".json")).write_text(json.dumps(result, indent=2))
    finally:
        pixel_vet.RAW = raw


def fetch():
    PIX.mkdir(exist_ok=True, parents=True)
    pixel_vet.PIX = PIX
    for batches in BATCHES.values():
        for batch in batches:
            pixel_vet.TARGETS.update({r["source_id"]: r for r in read(BASE / batch / "targets.csv")})
    rows = list(events())
    assert len(rows) == len({r["event_id"] for r in rows}) == 3310
    assert all(r["source_id"] in pixel_vet.TARGETS for r in rows)
    def priority(r):
        return (not (ROOT / "data/raw/tesscut" / f"vet_tic{r['tic_id']}_s{int(r['sector']):04d}_9x9.zip").exists(),
                r["vetting"] != "retained", -r["selection"], r["review_id"])
    failures = {}
    for row in rows:
        if row['review_id'] in OFFSETS:
            edge_stamp(row)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(inspect, r):r for r in sorted(rows, key=priority) if r["review_id"] not in OFFSETS}
        for i, future in enumerate(as_completed(futures), 1):
            r = futures[future]
            try:
                result = future.result()
                if result is None:
                    failures[r["event_id"]] = "No quality-zero image inside the pulse."
                    continue
                assert result["complete"] and result["event_id"] == r["event_id"]
            except Exception as exc:
                failures[r["event_id"]] = str(exc)
                print(r["review_id"], str(exc)[:120], flush=True)
            if i % 100 == 0:
                print(i, "processed,", len(failures), "exceptions", flush=True)
    (OUT / "image_errors.json").write_text(json.dumps(failures, indent=2) + "\n")
    print(len(rows)-len(failures), "image windows ready")


if __name__ == "__main__":
    fetch()

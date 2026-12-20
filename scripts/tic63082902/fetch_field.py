"""Nearby-star photometry for ZTF and GR6 comparison catalogs for GALEX."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlencode
import csv
import json
from . import RAW
from .fetch import get


def main():
    jobs = {}
    for x in json.loads((RAW / "mast/galex_cone.json").read_text())["data"]:
        if x["obs_collection"] == "GALEX" and x["filters"] == "NUV":
            url = (
                x["dataURL"]
                .replace("http:", "https:")
                .replace("-nd-int.fits.gz", "-xd-mcat.fits.gz")
            )
            jobs["mcat_" + str(x["obsid"]) + ".fits.gz"] = url
    for i, s in enumerate(csv.DictReader((RAW / "neighbors.csv").open())):
        if i and s["phot_g_mean_mag"] and 12.5 < float(s["phot_g_mean_mag"]) < 16.0:
            params = dict(
                POS=f"CIRCLE {s['ra']} {s['dec']} 0.0005",
                FORMAT="csv",
                BAD_CATFLAGS_MASK=32768,
            )
            jobs[f"ztf_s{i:02d}.csv"] = (
                "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?"
                + urlencode(params)
            )
    failed = []
    with ThreadPoolExecutor(3) as pool:
        for future in as_completed([pool.submit(get, *job) for job in jobs.items()]):
            try:
                print(future.result(), flush=True)
            except RuntimeError as exc:
                failed.append(str(exc))
    if failed:
        raise RuntimeError(failed)


if __name__ == "__main__":
    main()

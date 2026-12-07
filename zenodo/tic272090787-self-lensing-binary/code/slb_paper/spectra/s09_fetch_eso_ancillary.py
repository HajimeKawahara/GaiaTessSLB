"""Fetch the public ESO Phase-3 ancillary archives (ANCILLARY.FEROSTAR: FEROS-DRS intermediate products, both fibres,
per-order spectra) associated with the three FEROS spectra, via the ESO datalink service. ~66 MB each.
Each archive is unpacked (data filter, no execution) into its own directory cache/eso/epN/.  Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import requests, tarfile, warnings, io
from astropy.io.votable import parse_single_table
from common import HERE
warnings.filterwarnings("ignore")
ADP = ["ADP.2024-01-07T13:49:12.397", "ADP.2024-02-15T03:39:43.363", "ADP.2024-11-21T14:13:22.797"]
UA = {"User-Agent": "python-requests (research data fetch)"}
for i, adp in enumerate(ADP):
    d = os.path.join(HERE, "cache", "eso", f"ep{i+1}"); os.makedirs(d, exist_ok=True)
    tgz = os.path.join(HERE, "cache", "eso", f"ep{i+1}.tgz")
    if not os.path.exists(tgz):
        r = requests.get("https://archive.eso.org/datalink/links", params={"ID": "ivo://eso.org/ID?" + adp}, headers=UA, timeout=120)
        t = parse_single_table(io.BytesIO(r.content)).to_table()
        row = [x for x in t if str(x["eso_category"]) == "ANCILLARY.FEROSTAR"][0]
        url = str(row["access_url"]); print(adp, "->", url, row["content_length"], row["eso_origfile"])
        with requests.get(url, headers=UA, timeout=600, stream=True) as rr:
            rr.raise_for_status()
            with open(tgz + ".part", "wb") as fo:
                for chunk in rr.iter_content(1 << 20): fo.write(chunk)
        os.rename(tgz + ".part", tgz)
    print(tgz, os.path.getsize(tgz))
    if len(os.listdir(d)) == 0:
        with tarfile.open(tgz) as tf:
            names = tf.getnames(); print("  members:", len(names))
            tf.extractall(d, filter="data")
    for root, dirs, files in os.walk(d):
        for f in sorted(files)[:200]:
            print("   ", os.path.relpath(os.path.join(root, f), d), os.path.getsize(os.path.join(root, f)))

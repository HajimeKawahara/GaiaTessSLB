"""Download (anonymous, ESO datalink) the Phase-3 spectrum and the ANCILLARY.FEROSTAR archive (FEROS-DRS intermediate products)
of each validation frame into data/ (unpacked with the tarfile 'data' filter; nothing is executed).
Usage: python -I v03_fetch.py [label ...]   (default: all frames in frames.FRAMES).  A running byte total is kept in data/download_log.csv."""
import sys, os, io, tarfile, warnings, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import requests
from astropy.io.votable import parse_single_table
import frames as F
warnings.filterwarnings("ignore")
UA = {"User-Agent": "python-requests (research data fetch)"}
labels = sys.argv[1:] or list(F.FRAMES)
ALL = dict(F.FRAMES); ALL.update(F.EXTRA)
os.makedirs(os.path.join(F.DATA, "adp"), exist_ok=True); os.makedirs(os.path.join(F.DATA, "eso"), exist_ok=True)
LOG = os.path.join(F.DATA, "download_log.csv")
def get(url, dest):
    with requests.get(url, headers=UA, timeout=900, stream=True) as rr:
        rr.raise_for_status()
        with open(dest + ".part", "wb") as fo:
            for chunk in rr.iter_content(1 << 20): fo.write(chunk)
    os.rename(dest + ".part", dest); return os.path.getsize(dest)
for lab in labels:
    adp, night, star = ALL[lab]
    d = F.frame_dir(lab); os.makedirs(d, exist_ok=True); tgz = os.path.join(F.DATA, "eso", lab + ".tgz"); sp = F.adp_path(lab)
    if not os.path.exists(tgz) or not os.path.exists(sp):
        r = requests.get("https://archive.eso.org/datalink/links", params={"ID": "ivo://eso.org/ID?" + adp}, headers=UA, timeout=120)
        t = parse_single_table(io.BytesIO(r.content)).to_table()
        if not os.path.exists(sp):
            row = [x for x in t if str(x["semantics"]) == "#this"][0]
            n = get(str(row["access_url"]), sp); open(LOG, "a").write(f"{lab},{adp},spectrum,{n}\n"); print(lab, "spectrum", n, flush=True)
        if not os.path.exists(tgz):
            row = [x for x in t if str(x["eso_category"]) == "ANCILLARY.FEROSTAR"][0]
            n = get(str(row["access_url"]), tgz); open(LOG, "a").write(f"{lab},{adp},ancillary,{n}\n"); print(lab, "ancillary", n, str(row["eso_origfile"]), flush=True)
    if len([x for x in os.listdir(d) if x.endswith(".fits")]) == 0:
        with tarfile.open(tgz) as tf:
            tf.extractall(d, filter="data")
    print(lab, "ready:", len([x for x in os.listdir(d) if x.endswith(".fits")]), "fits files", flush=True)

"""OpenOrbit v2.4 / TESS survey. Preserve the original DR4 search products."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BATCH = "selection6_search_20261223"
OUT = ROOT / "results" / BATCH
RAW = ROOT / "data/raw/openorbit_20261223"
FITS = RAW / "OpenOrbit_v2.4.fits"
SAMPLES = ROOT / "data" / BATCH
CAT = ROOT / "catalogs/selection6"
EVIDENCE = ROOT / "mceg/evidence/20261223/selection6"
CONTROL = {5213080743808714112: "272090787", 4763604543604790272: "382044802",
           5583084926455785728: "52869343", 668547707285277440: "63082902"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())

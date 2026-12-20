"""Fetch the local cells around the reported SED point from the public SVO grid."""

from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree
from . import RAW
from .fetch import get

TEMPS = [9500, 10000, 10500, 10750, 11000, 11250, 11500, 12000, 12500]
GRAVITIES = [7.75, 8.0, 8.25, 8.5, 8.75]


def filename(t, g):
    return f"koester/grid_{int(t)}_{round(100*g)}.xml"


def main():
    (RAW / "koester").mkdir(exist_ok=True)
    url = "https://svo2.cab.inta-csic.es/theory/newov2/ssap.php?model=koester2"
    name = get("koester/index.xml", url)
    refs = {}
    for row in ElementTree.parse(RAW / name).findall(".//{*}TR"):
        vals = [x.text for x in row]
        if float(vals[0]) in TEMPS and float(vals[1]) in GRAVITIES:
            assert (
                vals[8].startswith(url + "&fid=") and vals[8].split("=")[-1].isdigit()
            )
            refs[filename(float(vals[0]), float(vals[1]))] = vals[8]
    assert len(refs) == len(TEMPS) * len(GRAVITIES)
    with ThreadPoolExecutor(2) as pool:
        for f in [pool.submit(get, *v) for v in refs.items()]:
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()

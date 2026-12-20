"""Shared file, coordinate and timing utilities for TIC 63082902."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.time import Time
from scipy.interpolate import CubicSpline

from . import RAW, SID, WORK

# Window placement only. The fit infers timing on a shared eccentric orbit.
P0, FRONT, BACK = 10.298575, 3271.8781, 3266.8145
ROCK = 2561.2739
DURATION = 0.11
KINDS = {"primary": FRONT, "secondary": BACK}
DATA = WORK / "measurements"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    def encode(x):
        return np.asarray(x).tolist()
    Path(path).write_text(json.dumps(obj, indent=2, default=encode, allow_nan=False)+"\n")


def table(path, rows):
    with Path(path).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def star():
    with (RAW/"gaia_source.csv").open() as f:
        obj = next(csv.DictReader(f))
    assert obj["source_id"] == SID and float(obj["ref_epoch"]) == 2017.5
    return obj


def position(year):
    g = star()
    ra, dec = float(g["ra"]), float(g["dec"])
    dt = (year-float(g["ref_epoch"]))/3.6e6
    return ra+dt*float(g["pmra"])/np.cos(np.deg2rad(dec)), dec+dt*float(g["pmdec"])


def clock(s, data):
    """Replace the FFI field-center correction with the target's barycentric delay."""
    begin = 2499 if s < 50 else 3233 if s < 100 else 4054
    body = read(RAW/f"tess{begin}.json")["result"]
    assert "TESS (spacecraft) (-95)" in body and "Solar System Barycenter (0)" in body
    rows = [row.split(",") for row in body.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()]
    times = np.array([float(row[0]) for row in rows])-2457000
    xyz = np.array([row[2:5] for row in rows],float)
    local = data["TIME"].astype(float)-data["TIMECORR"].astype(float)
    assert np.nanmin(local) > times.min() and np.nanmax(local) < times.max()
    ra, dec = np.deg2rad(position(Time(2457000+np.nanmedian(local),format="jd",scale="tdb").jyear))
    axis = np.array([np.cos(ra)*np.cos(dec),np.sin(ra)*np.cos(dec),np.sin(dec)])
    return local + CubicSpline(times,xyz@axis)(local)*499.004783836/86400


def events(t, width=1.0):
    for k in range(int(np.floor((min(t)-FRONT)/P0))-1,int(np.ceil((max(t)-FRONT)/P0))+2):
        for kind,ref in KINDS.items():
            c = ref+k*P0
            if min(t)-width <= c <= max(t)+width:
                yield kind,k,c


def offset(t, ref, period=P0):
    return (t-ref+period/2)%period-period/2


def mad(y):
    return 1.4826022185*np.nanmedian(np.abs(y-np.nanmedian(y)))


def fmt_axes(ax):
    ax.tick_params(direction="in",top=True,right=True,labelsize=9)
    for sp in ax.spines.values():
        sp.set_linewidth(.7)
        sp.set_color("#535963")


def savefig(fig, folder, name):
    fig.savefig(folder/(name+".pdf"),metadata={"CreationDate":None})
    fig.savefig(folder/(name+".png"),dpi=185)

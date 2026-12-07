"""Download public TESS data needed in addition to what is already on disk (one connection at a time, cached).
 (a) TESScut 15x15 FFI cutouts for the occultation sectors 11, 34, 37, 66, 87, 90, 93  -> cache/tesscut/
     (sector 87 covers the predicted occultation n = 27.5, flagged bad by QLP; examined here for the first time)
 (b) SPOC 2-minute light curves for sectors 6, 11, 12 (direct MAST file download)       -> cache/spoc2min/
Approach of (a) follows refute_A_systematics/s01_download_cutouts.py.
"""
import os, sys, glob, time
import requests
from astroquery.mast import Tesscut
from astropy.coordinates import SkyCoord

HERE = os.path.dirname(os.path.abspath(__file__))
CUT = os.path.join(HERE, "cache", "tesscut")
S2 = os.path.join(HERE, "cache", "spoc2min")
os.makedirs(CUT, exist_ok=True)
os.makedirs(S2, exist_ok=True)

SPOC2 = {6: "tess2018349182500-s0006-0000000272090787-0126-s_lc.fits",
         11: "tess2019112060037-s0011-0000000272090787-0143-s_lc.fits",
         12: "tess2019140104343-s0012-0000000272090787-0144-s_lc.fits"}
tot = 0
for sec, fn in SPOC2.items():
    dst = os.path.join(S2, fn)
    if os.path.exists(dst) and os.path.getsize(dst) > 2000:
        print("2min", sec, "cached", flush=True); tot += os.path.getsize(dst); continue
    for attempt in range(3):
        try:
            q = requests.get("https://mast.stsci.edu/api/v0.1/Download/file", params={"uri": "mast:TESS/product/" + fn}, timeout=120)
            if q.status_code == 200 and len(q.content) > 2000:
                open(dst, "wb").write(q.content); print("2min", sec, "ok", len(q.content) / 1e6, "MB", flush=True)
                tot += len(q.content); break
            print("2min", sec, "HTTP", q.status_code, flush=True)
        except Exception as e:  # noqa
            print("2min", sec, "attempt", attempt, repr(e)[:200], flush=True)
        time.sleep(10)
    time.sleep(1)

c = SkyCoord(115.74719, -77.18865, unit="deg")
plan = [11, 34, 37, 66, 87, 90, 93]
if len(sys.argv) > 1:
    plan = [int(x) for x in sys.argv[1:]]
for sec in plan:
    have = glob.glob(os.path.join(CUT, f"tess-s{sec:04d}-*_15x15_astrocut.fits"))
    if have:
        print(sec, "cached", os.path.getsize(have[0]) / 1e6, "MB", flush=True); tot += os.path.getsize(have[0]); continue
    t0 = time.time()
    for attempt in range(3):
        try:
            man = Tesscut.download_cutouts(coordinates=c, size=15, sector=sec, path=CUT, inflate=True)
            fn = man["Local Path"][0]
            print(sec, "ok", os.path.basename(fn), os.path.getsize(fn) / 1e6, "MB", round(time.time() - t0, 1), "s", flush=True)
            tot += os.path.getsize(fn); break
        except Exception as e:  # noqa
            print(sec, "attempt", attempt, "failed:", repr(e)[:300], flush=True); time.sleep(20)
    time.sleep(3)
print("total MB", tot / 1e6)

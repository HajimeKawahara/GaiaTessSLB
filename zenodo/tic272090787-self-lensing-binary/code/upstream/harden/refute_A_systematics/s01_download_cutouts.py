"""Download TESScut FFI cutouts around TIC 272090787, one connection at a time, cached."""
import os, sys, glob, time
from astroquery.mast import Tesscut
from astropy.coordinates import SkyCoord

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cutouts")
os.makedirs(OUT, exist_ok=True)
c = SkyCoord(115.74719, -77.18865, unit="deg")
# sector -> cutout side (pixels). 200-s sectors use 15x15 to stay inside the download budget.
plan = [(6, 21), (12, 21), (36, 21), (27, 21), (30, 21), (33, 21), (39, 21),
        (62, 15), (88, 15), (65, 15), (94, 15), (97, 15)]
if len(sys.argv) > 1:
    want = set(int(x) for x in sys.argv[1:])
    plan = [p for p in plan if p[0] in want]
tot = 0
for sec, size in plan:
    have = glob.glob(os.path.join(OUT, f"tess-s{sec:04d}-*_{size}x{size}_astrocut.fits"))
    if have:
        print(sec, "cached", have[0], os.path.getsize(have[0]) / 1e6, "MB", flush=True)
        tot += os.path.getsize(have[0])
        continue
    t0 = time.time()
    for attempt in range(3):
        try:
            man = Tesscut.download_cutouts(coordinates=c, size=size, sector=sec, path=OUT, inflate=True)
            fn = man["Local Path"][0]
            print(sec, "ok", fn, os.path.getsize(fn) / 1e6, "MB", round(time.time() - t0, 1), "s", flush=True)
            tot += os.path.getsize(fn)
            break
        except Exception as e:  # noqa
            print(sec, "attempt", attempt, "failed:", repr(e)[:300], flush=True)
            time.sleep(20)
    time.sleep(3)
print("total MB", tot / 1e6)

"""Fetch the optical part (3850-6960 A vacuum) of Goettingen PHOENIX-ACES-AGSS-COND-2011 HiRes spectra (Husser et al. 2013)
with HTTP range requests (max 3 parallel connections) and store them as float32 .npy cut-outs in cache/phoenix/.
Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, requests, itertools, time
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits
from common import HERE
CD = os.path.join(HERE, "cache", "phoenix")
BASE = "https://ftp.gwdg.de/pub/misc/phoenix/HiResFITS/"
wave = fits.getdata(os.path.join(CD, "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits")).astype(float)
i0, i1 = np.searchsorted(wave, [3850.0, 6960.0])
np.save(os.path.join(CD, "wave_vac_cut.npy"), wave[i0:i1])
print("index range", i0, i1, "n", i1 - i0, "bytes per file", 4*(i1 - i0), "dlam at 5000:", np.diff(wave)[np.searchsorted(wave, 5000)])
TEFF = list(range(5000, 6300, 100)); LOGG = [4.0, 4.5, 5.0]; MH = [-0.5, 0.0, 0.5, 1.0]
if len(sys.argv) > 1 and sys.argv[1] == "extra":       # optional extension of the grid
    LOGG = [3.5]; MH = [-0.5, 0.0, 0.5, 1.0]
def name(t, g, z):
    zs = "-0.0" if z == 0 else f"{z:+.1f}"
    return f"PHOENIX-ACES-AGSS-COND-2011/Z{zs}/lte{t:05d}-{g:.2f}{zs}.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
def out(t, g, z): return os.path.join(CD, f"phx_{t}_{g:.1f}_{z:+.1f}.npy")
def get(a):
    t, g, z = a
    if os.path.exists(out(*a)): return 0
    hdr = {"Range": f"bytes={2880 + 4*i0}-{2880 + 4*i1 - 1}", "User-Agent": "python-requests (research data fetch)"}
    for attempt in range(4):
        try:
            r = requests.get(BASE + name(*a), headers=hdr, timeout=120)
            if r.status_code == 206 and len(r.content) == 4*(i1 - i0):
                arr = np.frombuffer(r.content, dtype=">f4").astype("<f4")
                assert np.all(np.isfinite(arr)) and arr.min() > 0
                np.save(out(*a), arr); return len(r.content)
            print("bad response", a, r.status_code, len(r.content))
        except Exception as ex:
            print("retry", a, ex)
        time.sleep(3)
    return -1
jobs = list(itertools.product(TEFF, LOGG, MH))
with ThreadPoolExecutor(max_workers=3) as ex:
    res = list(ex.map(get, jobs))
print("downloaded bytes:", sum(r for r in res if r > 0), "failed:", [j for j, r in zip(jobs, res) if r < 0])

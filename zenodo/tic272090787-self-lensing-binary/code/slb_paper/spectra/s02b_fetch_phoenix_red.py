"""Fetch the 6940-8950 A (vacuum) part of the PHOENIX HiRes spectrum 5600/4.5/0.0 (for telluric-band checks in the red).
Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, requests
from astropy.io import fits
from common import HERE
CD = os.path.join(HERE, "cache", "phoenix")
wave = fits.getdata(os.path.join(CD, "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits")).astype(float)
i0, i1 = np.searchsorted(wave, [6940.0, 8950.0])
np.save(os.path.join(CD, "wave_vac_red.npy"), wave[i0:i1])
url = "https://ftp.gwdg.de/pub/misc/phoenix/HiResFITS/PHOENIX-ACES-AGSS-COND-2011/Z-0.0/lte05600-4.50-0.0.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
out = os.path.join(CD, "phxred_5600_4.5_+0.0.npy")
if not os.path.exists(out):
    r = requests.get(url, headers={"Range": f"bytes={2880 + 4*i0}-{2880 + 4*i1 - 1}", "User-Agent": "python-requests (research data fetch)"}, timeout=120)
    assert r.status_code == 206 and len(r.content) == 4*(i1 - i0), (r.status_code, len(r.content))
    np.save(out, np.frombuffer(r.content, dtype=">f4").astype("<f4"))
print("ok", i1 - i0, os.path.getsize(out))

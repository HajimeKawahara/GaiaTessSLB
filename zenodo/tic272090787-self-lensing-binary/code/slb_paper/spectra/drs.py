"""Access to the FEROS-DRS intermediate products from the ESO ancillary archives (cache/eso/epN/). Own code.
Suffix convention found in the archives: [variant][0][stage][fibre]: stage 4 = extracted (pixel space, 39 orders x 4096),
5 = flat-fielded extracted, 6 = rebinned per order (0.03 A; WSTART/NPTOT per order in MIDAS descriptors), 8 = merged;
fibre 1 = OBJECT, 2 = 'SKY' fibre (ThAr+Ne lamp in OBJCAL mode); variants 1, 2, 3 = extraction flavours."""
import os, glob, re
import numpy as np
from astropy.io import fits
from common import HERE
def path(ep, suffix):
    g = glob.glob(os.path.join(HERE, "cache", "eso", f"ep{ep}", f"r.FEROS.*.{suffix}.fits"))
    assert len(g) == 1, (ep, suffix, g)
    return g[0]
def image(ep, suffix):
    """Return array [39 orders, npix] (order index 0 = bluest listed first in WSTART) and header."""
    with fits.open(path(ep, suffix)) as h:
        d = np.array(h[0].data, float); hd = h[0].header
    return d, hd                        # numpy shape [order, pixel]
def descriptor(hd, key, n=None, typ=float):
    hist = " ".join(str(c.value) for c in hd.cards if c.keyword == "HISTORY")
    m = re.search(r"'" + key + r"','[^']*',\d+,(\d+),'[^']*'\s+([-+0-9.E\s]+?)(?:\s+'|\s+ESO-DESC)", hist)
    if not m: return None
    vals = [typ(float(x)) for x in m.group(2).split()]
    return np.array(vals[:int(m.group(1))])

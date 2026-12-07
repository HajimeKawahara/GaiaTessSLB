"""Quick look at the three spectra: flux level, S/N proxy, order-merging artefacts. Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # own helpers only; downloads live in cache/
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
fig, ax = plt.subplots(5, 1, figsize=(16, 18))
for i, fn in enumerate(FILES):
    w, f, p = load(fn)
    print(fn.split("/")[-1], "n", len(w), "zeros", np.sum(f == 0), "neg", np.sum(f < 0))
    # DER_SNR-like per 0.03 A pixel in 100 A blocks
    for lo in range(3600, 9200, 400):
        m = (w > lo) & (w < lo + 100)
        ff = f[m]; med = np.median(ff)
        noise = 1.482602/np.sqrt(6)*np.median(np.abs(2*ff[2:-2] - ff[:-4] - ff[4:]))
        print(f"   {lo}-{lo+100}: median flux {med:8.4f}  DER_SNR/pix {med/noise:6.1f}", end="")
    print()
    ax[0].plot(w[::20], f[::20], lw=0.4, label=p["DATE-OBS"][:10])
    for a, (lo, hi) in zip(ax[1:], [(3900, 4000), (5160, 5190), (6540, 6590), (6860, 6920)]):
        m = (w > lo) & (w < hi); a.plot(w[m], f[m]/np.percentile(f[m], 95) + 0.0*i, lw=0.5, label=p["DATE-OBS"][:10])
ax[0].set_ylim(-0.1, 3); ax[0].legend()
for a in ax[1:]: a.set_ylim(-0.1, 1.3)
fig.tight_layout(); fig.savefig(HERE + "/ql_spectra.png", dpi=90)

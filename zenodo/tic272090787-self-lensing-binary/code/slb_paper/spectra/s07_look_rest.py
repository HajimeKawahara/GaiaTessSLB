"""Overplot the three epochs in the stellar rest frame (nominal RVs 65.5, 28.5, 49.2 km/s) with the PHOENIX template,
to diagnose the wavelength-solution problems of epochs 1 and 2. Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import templates as T
lgT, fT = T.phx_broadened(5600, 4.5, 0.0, R=48000, vmac=3, vsini=4)
RV0 = [65.5, 28.5, 49.2]
wins = [(4520, 4550), (4860, 4890), (5080, 5110), (5260, 5290), (5360, 5390), (5520, 5550), (5640, 5670), (6050, 6080), (6130, 6160), (6420, 6450), (6700, 6730)]
fig, ax = plt.subplots(len(wins), 1, figsize=(17, 2.6*len(wins)))
for a, (lo, hi) in zip(ax, wins):
    for i, fn in enumerate(FILES):
        w, f, p = load(fn); wr = w/(1 + RV0[i]/C_KMS); m = (wr > lo) & (wr < hi)
        a.plot(wr[m], f[m]/np.percentile(f[m], 90), lw=0.6, label=p["DATE-OBS"][:10])
    m = (np.exp(lgT) > lo) & (np.exp(lgT) < hi); a.plot(np.exp(lgT[m]), fT[m]/np.percentile(fT[m], 90) - 0.5, "k", lw=0.5, label="PHOENIX -0.5")
    a.set_xlim(lo, hi); a.set_ylim(-0.6, 1.4)
ax[0].legend(ncol=4, fontsize=8)
fig.tight_layout(); fig.savefig(HERE + "/ql_rest.png", dpi=75)

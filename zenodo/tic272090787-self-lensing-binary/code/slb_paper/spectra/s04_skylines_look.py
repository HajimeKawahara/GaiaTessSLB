"""Look for night-sky emission lines ([O I] 5577.338, 6300.304, 6363.776; Na D; OH) in the object fibre. Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
ep = json.load(open(HERE + "/data/epochs.json"))
lines = {"[OI]5577.338": 5577.338, "[OI]6300.304": 6300.304, "[OI]6363.776": 6363.776, "NaD2 5889.951": 5889.951, "NaD1 5895.924": 5895.924,
         "OH 7316.282": 7316.282, "OH 7340.885": 7340.885, "OH 7821.503": 7821.503, "OH 7913.708": 7913.708, "OH 8344.602": 8344.602, "OH 8399.170": 8399.170, "OH 8430.174": 8430.174,
         "OH 8827.096": 8827.096, "OH 8885.850": 8885.850, "OH 8919.636":8919.636, "OH 6863.955": 6863.955, "OH 7276.405": 7276.405}
fig, ax = plt.subplots(3, 6, figsize=(22, 10)); ax = ax.ravel()
for j, (nm, lam) in enumerate(lines.items()):
    for i, fn in enumerate(FILES):
        w, f, p = load(fn); bc = ep[i]["barycorr_header_kms"]
        v = (w/lam - 1)*C_KMS - bc          # velocity in the observatory frame
        m = np.abs(v) < 60
        ax[j].plot(v[m], f[m]/np.median(f[m]) + 0.6*i, lw=0.7, label=ep[i]["date_obs"][:10])
    ax[j].axvline(0, color="k", lw=0.5); ax[j].set_title(nm, fontsize=9); ax[j].set_ylim(0, 3.2)
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(HERE + "/ql_skylines.png", dpi=80)

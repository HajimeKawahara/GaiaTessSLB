"""Map of the wavelength-solution error of each FEROS spectrum: stellar RV against the PHOENIX template in 25-A chunks
from 3900 to 6860 A.  Because the star and template are the same for all epochs, RV_i(chunk) - RV_3(chunk) - const
isolates epoch-to-epoch wavelength-scale distortions (template mismatch cancels).
Output: data/wavemap.csv, plots/wavemap.png.  Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import templates as T, rvfit
ep = json.load(open(HERE + "/data/epochs.json"))
lgT, fT = T.phx_broadened(5600, 4.5, 0.0, R=48000, vmac=3, vsini=4)
V0 = [65.5, 28.5, 49.2]
STEP = 25
rows = []
for i, fn in enumerate(FILES):
    w, f, p = load(fn); bc = ep[i]["barycorr_header_kms"]
    sky = [(s*(1 + bc/C_KMS), 0.6) for s in (5577.338, 6300.304, 6363.776, 5889.951, 5895.924)]
    for lo in range(3900, 6875, STEP):
        r = rvfit.fit_chunk(w, f, lo, lo + STEP, lgT, fT, V0[i], ndeg=3, vwide=45.0, mask_obs=sky, mask_rest=[(6707.8, 0.7)])
        if r is None: continue
        r.update(epoch=i); rows.append(r)
df = pd.DataFrame(rows); df.to_csv(HERE + "/data/wavemap.csv", index=False)
piv = df.pivot(index="lo", columns="epoch", values="rv"); pe = df.pivot(index="lo", columns="epoch", values="e_formal")
pc = df.pivot(index="lo", columns="epoch", values="chi2_contrast")
fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
for i, col in enumerate(("C0", "C1", "C2")):
    ax[0].errorbar(piv.index + STEP/2, piv[i] - V0[i], pe[i], fmt="o", ms=3, color=col, lw=0.6, label=ep[i]["date_obs"][:10] + f" (minus {V0[i]})")
    if i < 2:
        d = piv[i] - piv[2] - (V0[i] - V0[2])
        ax[1].errorbar(piv.index + STEP/2, d, np.hypot(pe[i], pe[2]), fmt="o", ms=3, color=col, lw=0.6, label=f"epoch {i+1} - epoch 3 (minus nominal)")
        ax[2].errorbar(piv.index + STEP/2, d, np.hypot(pe[i], pe[2]), fmt="o", ms=3, color=col, lw=0.6)
ax[0].set_ylim(-45, 45); ax[0].legend(fontsize=8); ax[0].set_ylabel("RV - nominal [km/s]")
ax[1].set_ylim(-45, 45); ax[1].legend(fontsize=8); ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylabel("differential [km/s]")
ax[2].set_ylim(-4, 4); ax[2].axhline(0, color="k", lw=0.5); ax[2].set_ylabel("differential, zoom [km/s]"); ax[2].set_xlabel("wavelength [A]")
fig.tight_layout(); fig.savefig(HERE + "/plots/wavemap.png", dpi=100)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
tab = pd.DataFrame({"rv1": piv[0], "rv2": piv[1], "rv3": piv[2], "d1": piv[0] - piv[2] - (V0[0] - V0[2]), "d2": piv[1] - piv[2] - (V0[1] - V0[2]),
                    "e1": pe[0], "e2": pe[1], "e3": pe[2]})
print(tab.round(2).to_string())

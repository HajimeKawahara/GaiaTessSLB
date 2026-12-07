"""Stellar radial velocities per echelle order and per 512-pixel segment, in native pixel space, with the re-calibrated
wavelengths (epoch-3 dispersion relation + lamp-fibre drift); PHOENIX template 5600/4.5/0.0 (R 48000, vmac 3, vsini 4).
All three epochs use identical pixel segments, so local errors of the dispersion relation and template mismatch cancel
in velocity differences.  Output: data/rv_segments.csv, plots/rv_segments.png.   Run with python -I.
Optional args: teff logg mh tag  (alternative template for the sensitivity test)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import templates as T, rvfit, wavecal
ep = json.load(open(HERE + "/data/epochs.json"))
tp = (5600, 4.5, 0.0); TAG = ""
if len(sys.argv) > 4: tp = (int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])); TAG = sys.argv[4]
lgT, fT = T.phx_broadened(*tp, R=48000, vmac=3, vsini=4)
V0 = [65.0 - ep[0]["barycorr_header_kms"], 28.5 - ep[1]["barycorr_header_kms"], 49.2 - ep[2]["barycorr_header_kms"]]
SEG = 512
rows = []
for o in range(7, 31):               # orders 7..30: 3967-6984 A (template ends at 6958 A)
    for i in range(3):
        epn = i + 1
        w, f, s = wavecal.order(epn, o)
        sky = [(l, 0.5) for l in (5577.338, 6300.304, 6363.776, 5889.951, 5895.924)]
        for k in range(NPXSEG := 4096//SEG):
            sl = slice(k*SEG, (k + 1)*SEG)
            lo, hi = w[sl][0], w[sl][-1] + 1e-6
            if hi > 6957: continue
            r = rvfit.fit_chunk(w[sl], f[sl], lo, hi, lgT, fT, V0[i], ndeg=3, vwide=30, mask_obs=sky, mask_rest=[(6707.8, 0.7)], min_pix=250)
            if r is None: continue
            r.update(epoch=epn, order=o, seg=k, lam=float(np.mean(w[sl])), rv_topo=r["rv"])
            rows.append(r)
df = pd.DataFrame(rows); df.to_csv(HERE + f"/data/rv_segments{TAG}.csv", index=False)
print(len(df), "segment fits")
piv = df.pivot_table(index=["order", "seg"], columns="epoch", values="rv_topo")
print(piv.round(2).to_string())

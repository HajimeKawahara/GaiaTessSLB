"""Test (d): velocity each star gets on the archive scale, measured as in the target analysis (../s08_wavemap.py): template
matching in 25-A chunks of the merged Phase-3 (ADP) spectrum, 3900-6860 A.  The archive spectra carry the pipeline's
barycentric shift; no further correction is applied (this is what a user of the archive product measures).
Output: out/adp_velocities.json.    Run with python -I."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import vcal, frames as F
from vcal import C_KMS, rvfit
labels = ["target_e1", "target_e2", "target_e3"] + [l for l in list(F.FRAMES) + list(F.EXTRA) if os.path.exists(os.path.join(F.OUT, f"measure_{l}.json"))]
lgT, fT = vcal.template(); STEP = 25; out = {}
for lab in labels:
    m = json.load(open(os.path.join(F.OUT, f"measure_{lab}.json"))); info = m["info"]
    v_recal = m["templates"]["t5600p00"]["rv_bary"]
    w, f, p = vcal.adp(lab); bc = info["bc_header"]
    sky = [(s*(1 + bc/C_KMS), 0.6) for s in (5577.338, 6300.304, 6363.776, 5889.951, 5895.924)]
    rows = []
    for lo in range(3900, 6875, STEP):
        r = rvfit.fit_chunk(w, f, lo, lo + STEP, lgT, fT, v_recal, ndeg=3, vwide=45.0, mask_obs=sky, mask_rest=[(6707.8, 0.7)])
        if r is None: continue
        rows.append((lo, r["rv"], r["e_formal"]))
    a = np.array(rows); rec = dict(rv_recal_bary=v_recal, n_chunks_fitted=int(len(a)), n_chunks_tried=int(len(range(3900, 6875, STEP))), regions={})
    for name, lo, hi in (("4300_5700", 4300, 5700), ("5700_6860", 5700, 6860), ("4300_6860", 4300, 6860)):
        k = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if k.sum() < 3: continue
        d = a[k, 1] - v_recal
        rec["regions"][name] = dict(n=int(k.sum()), n_possible=int((hi - lo)//STEP), median_rv=float(np.median(a[k, 1])), median_minus_recal=float(np.median(d)), min=float(d.min()), max=float(d.max()),
                                    rms=float(np.sqrt(np.mean(d**2))), mad_sigma=float(1.4826*np.median(np.abs(d - np.median(d)))))
    out[lab] = rec
    g = rec["regions"]
    print(f"{lab:14s} recal {v_recal:8.3f} | ADP chunks fitted {len(a)}/{rec['n_chunks_tried']} | " + " | ".join(f"{k}: n {v['n']}/{v['n_possible']} median {v['median_rv']:.2f} ({v['median_minus_recal']:+.2f}; {v['min']:+.1f}..{v['max']:+.1f}; rms {v['rms']:.2f})" for k, v in g.items()), flush=True)
json.dump(out, open(F.OUT + "/adp_velocities.json", "w"), indent=1)

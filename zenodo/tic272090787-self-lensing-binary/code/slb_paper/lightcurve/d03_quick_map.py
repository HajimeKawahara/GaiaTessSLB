"""Diagnostic helper: quick MAP of configuration b_aRprior written to joint_fit_quick.json (same layout as joint_fit.json, MAP only),
used to exercise the downstream scripts while the full MCMC is running (SLB_JF=joint_fit_quick.json).  Not used for final numbers."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
import slb_joint as J
HERE = os.path.dirname(os.path.abspath(__file__))
from slb_common import scale
AR0, AR0_SIG = scale()["aR"]
data = J.build(exclude=[("occ", 27.5)])
best = J.start_point("aR"); sc = np.array([0.003, 2e-4, 40, 0.05, 0.05, 3.0, 0.08, 50, 1e-4, 0.03])
for _ in range(3):
    r = minimize(lambda u: -J.lnprob(best + u * sc, data, "aR", (AR0, AR0_SIG), None), np.zeros(10), method="Powell", options=dict(xtol=1e-3, ftol=1e-8, maxfev=6000))
    best = best + r.x * sc
d = J.derived(best, "aR")
out = {"b_aRprior": dict(map=dict(zip(J.NAMES, map(float, best))), map_derived={k: float(v) for k, v in d.items()},
                         summary={k: dict(median=float(v), minus=0.0, plus=0.0) for k, v in d.items()})}
out["b_aRprior"]["summary"]["occ_offset_min"].update(minus=9.0, plus=9.0)
json.dump(out, open(os.path.join(HERE, "joint_fit_quick.json"), "w"), indent=1)
print({k: round(float(v), 5) for k, v in d.items()})

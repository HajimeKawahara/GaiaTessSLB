"""Bias of the strong-line drift estimator (vcal.measure_drift_strong, used only for the weak-lamp nights 60326 and 60328)
relative to the target procedure (vcal.measure_drift), measured on the frames with a normal lamp.  Output: out/weak_lamp.json."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, vcal, frames as F
xs = np.array([500.0, 2048.0, 3600.0]); out = {"normal_frames": {}, "weak_frames": {}}
labels = ["target_e1", "target_e2"] + [l for l in list(F.FRAMES) + list(F.EXTRA) if os.path.isdir(F.frame_dir(l)) and len(os.listdir(F.frame_dir(l))) > 30]
for lab in labels:
    if lab in F.DRIFT_FROM: continue
    try: d = vcal.measure_drift_strong(lab)
    except Exception as ex: print(lab, "strong-line estimator failed:", repr(ex)[:100]); continue
    cs = vcal._vander(xs, 20.0) @ d["cf"]
    rec = dict(n=d["n_good"], sd_px=d["sd"], const_px=d["const_px"], e_const_px=d["e_const_px"], lamp_scale=d["lamp_scale"], at_x=cs.tolist())
    if lab in F.WEAK_GROUP: out["weak_frames"][lab] = rec
    else:
        cn = vcal.drift_px(lab, 20, xs); rec["normal_at_x"] = cn.tolist(); rec["strong_minus_normal_centre_px"] = float(cs[1] - cn[1]); out["normal_frames"][lab] = rec
    print(lab, rec)
b = np.array([v["strong_minus_normal_centre_px"] for v in out["normal_frames"].values()])
out["bias_px"] = dict(mean=float(b.mean()), sd=float(b.std(ddof=1)), n=int(len(b)), adopted_in_frames_py=F.STRONG_MINUS_NORMAL_PX)
print("strong - normal at the detector centre: mean %.4f sd %.4f px (n=%d); adopted %.4f" % (b.mean(), b.std(ddof=1), len(b), F.STRONG_MINUS_NORMAL_PX))
json.dump(out, open(F.OUT + "/weak_lamp.json", "w"), indent=1)

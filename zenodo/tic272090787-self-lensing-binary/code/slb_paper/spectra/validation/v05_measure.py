"""Apply the target's re-calibration and velocity procedure (vcal.py) to each validation frame:
lamp drift relative to the target's 2024-03-30 frame, re-calibrated wavelengths, segment velocities against the target's
template (PHOENIX 5600/4.5/0.0) and, as a sensitivity test, a template closer to the standards (5300/4.5/-0.5),
clipped-mean absolute velocity, telluric band fits.   Output: out/measure_<label>.json (one per frame; existing files are kept).
Usage: python -I v05_measure.py [label ...]"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import vcal, frames as F
LIT = {"tauCet": -16.597, "hd72673": 14.718}          # Soubiran et al. (2018) Gaia RV standards (data/cat/soubiran2018_*.tsv)
labels = sys.argv[1:] or [l for l in list(F.FRAMES) + list(F.EXTRA) if os.path.isdir(F.frame_dir(l)) and len(os.listdir(F.frame_dir(l))) > 30]
labels += [] if sys.argv[1:] else ["target_e1", "target_e2", "target_e3"]
TPL = {"t5600p00": (5600, 4.5, 0.0), "t5300m05": (5300, 4.5, -0.5), "t5800p00": (5800, 4.5, 0.0)}
def guess_v0(label, lgT, fT):
    """Coarse velocity (observatory frame) from whole orders with a wide scan."""
    vs = []
    for o in (16, 18, 20, 22, 24):
        w, f, s = vcal.order(label, o)
        r = vcal.rvfit.fit_chunk(w[300:3800], f[300:3800], w[300], w[3800], lgT, fT, 0.0, ndeg=4, vwide=200.0, min_pix=1000)
        if r is not None: vs.append(r["rv"])
    return float(np.median(vs)) if vs else None
for lab in labels:
    fn = os.path.join(F.OUT, f"measure_{lab}.json")
    if os.path.exists(fn): print(lab, "exists"); continue
    info = vcal.epoch_info(lab)
    star = "target" if vcal.is_target(lab) else vcal.ALL[lab][2]; night = int(lab[-1]) if vcal.is_target(lab) else vcal.ALL[lab][1]
    di = vcal.drift_info(lab)
    drift = None if di is None else dict(median_px=float(di["median"]), sd_px=float(di["sd"]), n_good=int(di["n_good"]), n_all=int(di["n_all"]), n_ok=int(di["n_ok"]),
                                         model_min=float(di["model_min"]), model_max=float(di["model_max"]), red_median_resid=float(di["red_median_resid"]),
                                         median_peak=float(di["median_peak"]))
    if lab in getattr(F, "WEAK_GROUP", {}):
        g = vcal._drift[F.WEAK_GROUP[lab]]
        drift = dict(weak_lamp=True, group=F.WEAK_GROUP[lab], members=[str(x) for x in g["members"]], const_px=[float(x) for x in g["const_px"]],
                     e_const_px=[float(x) for x in g["e_const_px"]], n_good=[int(x) for x in g["n_good"]], sd=[float(x) for x in g["sd"]], lamp_scale=[float(x) for x in g["lamp_scale"]],
                     adopted_centre_px=float(vcal.drift_px(lab, 20, np.array([2048.0]))[0]))
    lgT, fT = vcal.template(*TPL["t5600p00"])
    v0 = (LIT[star] - info["bc"]) if star in LIT else guess_v0(lab, lgT, fT)
    res = dict(label=lab, star=star, night=night, info=info, drift=drift, v0_topo=v0, templates={})
    for tname, tp in TPL.items():
        if tname == "t5300m05" and star not in LIT: continue
        if tname == "t5800p00" and star not in ("wd661",): continue
        lg, ft = vcal.template(*tp)
        rows = vcal.segment_rvs(lab, lg, ft, v0)
        a = vcal.absolute(rows)
        res["templates"][tname] = dict(rows=rows, absolute=a, rv_bary=vcal.to_bary(a["mean"], info["bc"]))
        print(f"{lab:10s} {tname}: {len(rows)} segments, abs topo {a['mean']:.3f} sd {a['sd']:.3f} sem {a['sem']:.3f} (n {a['n']}) -> bary {vcal.to_bary(a['mean'], info['bc']):.3f}  blue {a['blue_mean']:.3f} red {a['red_mean']:.3f}", flush=True)
    res["telluric"] = vcal.telluric_bands(lab, res["templates"]["t5600p00"]["absolute"]["mean"])
    print("   drift:", drift, "\n   telluric v_t:", {k: (round(v["v_t"], 3), round(v["e_v_t"], 3)) for k, v in res["telluric"].items() if "v_t" in v}, flush=True)
    json.dump(res, open(fn, "w"))

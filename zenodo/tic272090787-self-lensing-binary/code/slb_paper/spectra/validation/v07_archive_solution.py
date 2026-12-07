"""Tests (c) and (d): the archive (pipeline) wavelength solution of each frame versus the re-calibrated scale.
For each frame the dispersion relation that the DRS applied to the object fibre is recovered (vextra.recover_drs) and compared
(i) with the target's DRS solution of the same night (same nightly calibration: is the fault common to all stars of that night?),
(ii) with the re-calibrated wavelengths (error of the archive scale per order and pixel, in km/s).
Archive-scale velocity of a segment = re-calibrated velocity + mean archive-minus-recalibrated wavelength error over the segment;
quoted per wavelength region (a quick-look measurement on the red part of the archive spectrum sees the 5700-6860 A value).
Output: out/archive_solution.json, out/archive_solution.png.     Run with python -I."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import vcal, vextra, frames as F
from vcal import C_KMS
labels = [l for l in list(F.FRAMES) + list(F.EXTRA) if os.path.exists(os.path.join(F.OUT, f"measure_{l}.json")) and l not in F.WEAK_GROUP]
labels = ["target_e1", "target_e2", "target_e3"] + labels
XG = np.arange(300, 3800, 50, dtype=float); XF = np.arange(4096, dtype=float)
ORD = list(range(9, 31))
REG = {"4114_4300": (4114, 4300), "4300_5700": (4300, 5700), "5700_6860": (5700, 6860), "all_4114_6958": (4114, 6958)}
def stats(d, lam, lo, hi):
    m = (lam >= lo) & (lam < hi) & np.isfinite(d)
    if m.sum() == 0: return None
    return dict(median=float(np.median(d[m])), rms=float(np.sqrt(np.mean(d[m]**2))), min=float(d[m].min()), max=float(d[m].max()), n=int(m.sum()))
out = {}
fig, ax = plt.subplots(2, 2, figsize=(15, 9)); ax = ax.ravel(); panel = {1: 0, 2: 1, 3: 2, 0: 3}
for lab in labels:
    night = int(lab[-1]) if vcal.is_target(lab) else vcal.ALL[lab][1]
    star = "target" if vcal.is_target(lab) else vcal.ALL[lab][2]
    info = vcal.epoch_info(lab)
    rms_rec = None
    if not vcal.is_target(lab):
        C, rms = vextra.recover_drs(lab); rms_rec = float(np.nanmedian(rms[ORD]))
    err, lam, dnight = [], [], []
    for o in ORD:
        wa = vextra.wave_drs_topo(lab, o, XG); wr = vcal.wave_topo(lab, o, XG)
        err.append((wa/wr - 1)*C_KMS); lam.append(wr)
        if night in (1, 2, 3): dnight.append((wa/vextra.wave_drs_topo(f"target_e{night}", o, XG) - 1)*C_KMS)
    err = np.concatenate(err); lam = np.concatenate(lam)
    rec = dict(star=star, night=night, date_obs=info["date_obs"], wlc_name=info["wlc_name"], wlc_nlines=info["wlc_nlines"], wlc_rms_A=info["wlc_rms_A"],
               bc_header=info["bc_header"], bc_astropy=info["bc"], recovery_rms_px_median=rms_rec,
               archive_minus_recal_kms={k: stats(err, lam, *v) for k, v in REG.items()})
    if dnight:
        dn = np.concatenate(dnight); rec["archive_minus_target_archive_same_night_kms"] = stats(dn, lam, 4114, 6958)
        rec["archive_minus_target_archive_same_night_kms"]["mad_sigma"] = float(1.4826*np.median(np.abs(dn - np.median(dn))))
    # archive-scale velocities per segment
    m = json.load(open(os.path.join(F.OUT, f"measure_{lab}.json")))
    sel = vcal.select(m["templates"]["t5600p00"]["rows"]); keys = sorted(sel)
    v = np.array([sel[k]["rv_topo"] for k in keys]); ls = np.array([sel[k]["lam"] for k in keys]); kk = vcal.clipped(v)
    es = []
    for (o, sg) in keys:
        sl = slice(sg*512, (sg + 1)*512)
        es.append(np.mean((vextra.wave_drs_topo(lab, o, XF[sl])/vcal.wave_topo(lab, o, XF[sl]) - 1)*C_KMS))
    es = np.array(es); va = v + es
    vr_mean = float(v[kk].mean())
    rec["rv_recal_bary"] = float(vcal.to_bary(vr_mean, info["bc"]))
    rec["rv_archive_scale_bary"] = {}
    for k, (lo, hi) in REG.items():
        mm = kk & (ls >= lo) & (ls < hi)
        if mm.sum() < 3: continue
        rec["rv_archive_scale_bary"][k] = dict(median=float(vcal.to_bary(np.median(va[mm]), info["bc_header"])), n=int(mm.sum()),
                                               sd=float(1.4826*np.median(np.abs(va[mm] - np.median(va[mm])))),
                                               minus_recal=float(vcal.to_bary(np.median(va[mm]), info["bc_header"]) - vcal.to_bary(np.median(v[mm]), info["bc"])))
    out[lab] = rec
    a = rec["archive_minus_recal_kms"]; r = rec["rv_archive_scale_bary"]
    s = f"{lab:14s} n{night} WLC {info['wlc_nlines']:4d} lines rms {info['wlc_rms_A']:.4f} A | archive-recal [km/s]: 4300-5700 med {a['4300_5700']['median']:+7.2f} ({a['4300_5700']['min']:+.1f}..{a['4300_5700']['max']:+.1f}); 5700-6860 med {a['5700_6860']['median']:+6.2f} ({a['5700_6860']['min']:+.1f}..{a['5700_6860']['max']:+.1f})"
    if dnight: s += f" | vs target's archive solution that night: med {rec['archive_minus_target_archive_same_night_kms']['median']:+.3f} MAD-sd {rec['archive_minus_target_archive_same_night_kms']['mad_sigma']:.3f}"
    s += f" | RV recal {rec['rv_recal_bary']:.3f}; archive scale: red {r['5700_6860']['median']:.2f} ({r['5700_6860']['minus_recal']:+.2f}), blue-green {r['4300_5700']['median']:.2f} ({r['4300_5700']['minus_recal']:+.2f}), all {r['all_4114_6958']['median']:.2f} ({r['all_4114_6958']['minus_recal']:+.2f})"
    print(s, flush=True)
    ax[panel[night]].plot(lam, err, ".", ms=2, label=lab)
for i, t in enumerate(("night 1 (2023-12-12)", "night 2 (2024-01-28)", "night 3 (2024-03-30)", "other nights")):
    ax[i].set_ylabel("archive - recalibrated [km/s]"); ax[i].legend(fontsize=6, ncol=3); ax[i].set_title(t); ax[i].axhline(0, color="k", lw=0.5); ax[i].set_xlabel("wavelength [A]")
    ax[i].set_ylim((-45, 45) if i < 2 else ((-1.5, 1.5) if i == 2 else (-45, 45)))
fig.tight_layout(); fig.savefig(F.OUT + "/archive_solution.png", dpi=90)
json.dump(out, open(F.OUT + "/archive_solution.json", "w"), indent=1)

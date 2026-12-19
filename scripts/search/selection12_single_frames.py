"""Measure a second sky subtraction and make residual frames for the event atlas."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from astropy.io import fits
from scripts.common.pulse_search import template
from scripts.search.selection12_single_images import ROOT, OUT, PIX, events
from scripts.search.selection3_review import write_table

FRAMES = OUT / "frames"


def measure(r):
    key, rid = r["event_id"], r["review_id"]
    cache = FRAMES / (rid + ".json")
    framefile = FRAMES / (rid + ".npz")
    if cache.exists() and framefile.exists():
        saved = json.loads(cache.read_text())
        assert saved["event_id"] == key
        return saved
    info = PIX / (key + ".json")
    if not info.exists() or not (PIX/(key+".npz")).exists():
        return dict(review_id=rid, event_id=key, image_status="unavailable")
    d = json.loads(info.read_text())
    c, w = d["center_btjd"], d["duration_days"]
    hw = max(1.5, 2.5*w)
    assert d["event_id"] == key and int(d["sector"]) == int(r["sector"])
    with fits.open(ROOT / d["cutout_path"]) as hd:
        h = hd[1].data
        mask = (h["QUALITY"].astype(np.int64) & ~d["allowed_quality_bits"] == 0) & (abs(h["TIME"]-c) < hw)
        t = h["TIME"][mask].astype(float)
        cube = h["FLUX"][mask].astype(float)
    x, y = d["target_pixel"]
    yy, xx = np.indices((9,9))
    radii = np.hypot(xx-x, yy-y)
    finite = np.isfinite(cube).all(axis=0)
    outer = (radii > 3) & finite
    ap = (radii < 1.6) & finite
    shape = template(t, c, w)
    u = (t-c) / hw
    design = np.column_stack((np.ones_like(u), u, u*u, shape))
    q = (t-c)/w
    ref = np.nanmedian(cube[abs(q)>.7],axis=0)
    sky = outer & (ref <= np.percentile(ref[outer],40))
    corrected = cube - cube[:,sky].mean(axis=1)[:,None,None]
    delta = (np.linalg.pinv(design)[-1] @ corrected.reshape(len(t),-1)).reshape(9,9)
    amp = delta[ap].sum() * 1e6 / d["median_target_aperture_electrons_per_sec"]
    low = np.unravel_index(np.nanargmin(delta), delta.shape)
    high = np.unravel_index(np.nanargmax(delta), delta.shape)
    with np.load(PIX/(key+".npz")) as z:
        snr = z["delta"]/np.maximum(z["sigma"],1.e-16)
        median_peak = np.nanmax(z["delta"][ap])
        median_low = np.nanmin(z["delta"][ap])
    # Equal time slices use the same window and stretch convention as Selection 3.
    cube -= np.nanmedian(cube,axis=(1,2))[:,None,None]
    design = np.column_stack((np.ones_like(q),q))
    outside = (abs(q)>1.1) & (abs(q)<=2.5)
    residual = cube.reshape(len(t),-1)
    residual -= design @ np.linalg.lstsq(design[outside],residual[outside],rcond=None)[0]
    edges = np.linspace(-1.05,1.05,10)
    imgs = np.full((9,9,9), np.nan)
    for i, (lo, hi) in enumerate(zip(edges,edges[1:])):
        use = (q >= lo) & (q < hi)
        if use.any():
            imgs[i] = residual[use].mean(axis=0).reshape(9,9)
    np.savez_compressed(framefile, frames=imgs.astype("f4"), target=[x,y])
    # A rough track flag only nominates stamps for visual review.
    centers = np.array([np.unravel_index(np.nanargmax(v), (9,9)) if np.isfinite(v).any()
                        else (np.nan,np.nan) for v in imgs])
    idx = np.isfinite(centers[:,0])
    span = speed = rms = None
    if idx.sum()>=6:
        a = np.column_stack((np.arange(-4.,5.)[idx],np.ones(idx.sum())))
        coeff = np.linalg.lstsq(a,centers[idx],rcond=None)[0]
        speed = round(float(np.linalg.norm(coeff[0])),3)
        span = round(float(np.hypot(*(coeff[1]-[y,x]))),3)
        rms = round(float(np.sqrt(np.mean(np.sum((centers[idx]-a@coeff)**2,axis=1)))),3)
    result = dict(review_id=rid, event_id=key, image_status="bit2048" if d["allowed_quality_bits"] else "strict",
                  n_early=int(sum((t<c)&(shape>0))), n_late=int(sum((t>=c)&(shape>0))),
                  aperture_ppm=round(d["independent_aperture_amplitude_ppm"],2),
                  fixed_sky_ppm=round(float(amp),2), offset_pix=d["difference_offset_pixels"],
                  positive_fraction=d["positive_difference_in_target_aperture"], sky_pixels=int(sky.sum()),
                  max_delta_eps=round(float(delta[high]),4), max_dist_pix=round(float(radii[high]),3),
                  min_delta_eps=round(float(delta[low]),4), min_dist_pix=round(float(radii[low]),3),
                  core_high=round(float(np.nanmax(snr[ap])),3), core_low=round(float(np.nanmin(snr[ap])),3),
                  core_max_eps=round(float(median_peak),4), core_min_eps=round(float(median_low),4),
                  stamp_high=round(float(np.nanmax(snr)),3), stamp_low=round(float(np.nanmin(snr)),3),
                  track_speed=speed, track_offset=span, track_scatter=rms, cutout_url=d["url"])
    if d["median_target_aperture_electrons_per_sec"] <= 0:
        result.update(image_status="invalid_norm", aperture_ppm=None, fixed_sky_ppm=None)
    assert result["n_early"]+result["n_late"]==d["in_event_image_cadences"]
    cache.write_text(json.dumps(result,allow_nan=False))
    return result


if __name__ == "__main__":
    FRAMES.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(measure, events(), chunksize=7))
    write_table(OUT/"images.csv", rows)
    print("Measured", sum(r["image_status"]!="unavailable" for r in rows), "of", len(rows))

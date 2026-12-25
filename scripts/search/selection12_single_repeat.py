"""Inspect nominal-period fits and mask strong neighboring minima."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.common.pulse_search import fit_pulse
from scripts.search.selection3_review import write_table
from scripts.search.selection12_single_images import OUT, read, events, CAT
from scripts.search.selection12_single_metrics import series


def masked(d, center, width, cadence):
    """One sensitivity test for a local quadratic distorted by an adjacent dip."""
    t, y = d["time"], d["flux"]
    window = abs(t-center)<max(1.5, 2.5*width)
    values = y[window]
    noise = np.nanmedian(np.abs(np.diff(values)))/.954
    level = np.nanmedian(values) - max(.003, 6*noise)
    deep = window & (y < level)
    masked_y = np.where(deep, np.nan, y)
    f = fit_pulse(t, masked_y, center, width, bin_days=cadence)
    return deep, f


def short_check(e, r):
    """Test recurrence in this sector away from the discovery window."""
    from astropy.timeseries import LombScargle
    v = series(e["label"])
    t, y = v["time"]-r["center_btjd"], v["flux"]
    w = r["duration_days"]
    lo = max(.22, 1.25*w)
    hi = min(7., np.ptp(t)/3.5, r["period_days"]/4)
    good = (abs(t)>w) & np.isfinite(y)
    result = dict(review_id=r["review_id"], event_id=r["event_id"], min_period=lo, max_period=hi,
                  trial_days=None, power=None, other_fits=0, other_positive=0, median_ppm=None, passes=False)
    if hi<=lo or good.sum()<30:
        return result
    freq, power = LombScargle(t[good], y[good]).autopower(
        minimum_frequency=1/hi, maximum_frequency=1/lo, samples_per_peak=16)
    j = np.argmax(power)
    p = 1/freq[j]
    masked_y = np.where(abs(t)<w/2, np.nan, y)
    fits = []
    for k in range(int(np.ceil(t.min()/p)), int(np.floor(t.max()/p))+1):
        if k == 0:
            continue
        f = fit_pulse(t, masked_y, k*p, w, bin_days=float(e["search_bin_days"]))
        if f:
            fits.append(f)
    n = len(fits)
    pos = [f["amplitude_ppm"] for f in fits if f["local_snr"]>=3]
    med = float(np.median(pos)) if pos else None
    passes = power[j]>=.25 and len(pos)>=max(4,.75*n) and med>=.30*r["prepared_ppm"]
    result.update(trial_days=float(p), power=float(power[j]), other_fits=n, other_positive=len(pos),
                  median_ppm=med, passes=bool(passes))
    return result


def dip_test():
    from scripts.search.selection12_single_catalog import original_pattern
    fits = {r["review_id"]:r for r in read(OUT/"photometry.csv")}
    rows = []
    for e in events():
        r = fits[e["review_id"]]
        extra = {"S1-0340", "S1-0342", "S1-0452", "S2-0185", "S2-0204"}
        if original_pattern(e) != "DIP" and r["repeat_flag"] != "True" and r["review_id"] not in extra:
            continue
        a = float(r["prepared_ppm"])
        deep, f = masked(series(e["label"]), float(e["center_btjd"]), float(e["duration_days"]),
                         float(e["search_bin_days"]))
        rows.append(dict(review_id=r["review_id"], event_id=r["event_id"], prepared_ppm=a,
                         dip_ppm=r["dip_ppm"], masked_bins=int(deep.sum()),
                         masked_ppm=f["amplitude_ppm"] if f else None,
                         masked_snr=f["local_snr"] if f else None,
                         ratio=f["amplitude_ppm"]/a if f else None))
    write_table(CAT/"dip_check.csv",rows)


def test():
    positive = {x["review_id"] for x in read(OUT/"photometry.csv") if x["repeat_flag"]=="True"}
    times = read(OUT/"cycles.csv")
    sectors = {(x["source_id"], x["sector"]): x for x in read(OUT/"sectors.csv")}
    stars = {r["source_id"]:r for r in read(OUT/"stars.csv")}
    fig, grid = plt.subplots(len(positive), 3, figsize=(11, 10))
    fig.subplots_adjust(.153,.071,.983,.902, wspace=.29, hspace=.53)
    fig.text(.04,.955,"Triggers passing the nominal-period screen",size=16,weight="bold",color="#132c45")
    fig.text(.04,.928,"The shaded interval marks the pulse template. Orange points mark deep minima removed in a sensitivity check.",color="#526678")
    records = []
    for row, r in zip(grid, (e for e in events() if e["review_id"] in positive), strict=True):
        rid = r["review_id"]
        sid = r["source_id"]
        row[0].set_ylabel(f"{rid}\nTIC {r['tic_id']}\nFlux (ppt)", color="#132c45",fontsize=9)
        periods = sorted((x for x in times if x["review_id"]==rid), key=lambda x:int(x["cycle"]))
        for ax,x in zip(row, periods, strict=True):
            m=sectors[sid,x["sector"]]
            d=series(m["label"])
            cycle=int(x["cycle"])
            t0=float(r["center_btjd"])+cycle*float(stars[sid]["period_days"])
            width=float(r["duration_days"])
            dt=d["time"]-t0
            deep, f=masked(d,t0,width,float(m["search_bin_days"]))
            h=max(1.5,2.5*width)
            use=abs(dt)<h
            ax.plot(dt[use],d["flux"][use]*1e3,".",color="#155689",ms=2)
            ax.plot(dt[deep],d["flux"][deep]*1e3,".",color="#c7550d",ms=3)
            ax.axvspan(-width/2,width/2,color="#f4d49a",alpha=.5)
            ax.set(title=f"S{x['sector']}    cycle {cycle:+d}", xlim=(-h,h))
            ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            records.append(dict(**x,center_btjd=t0,duration_days=width,masked_bins=int(deep.sum()),
                                masked_ppm=f["amplitude_ppm"] if f else None,masked_snr=f["local_snr"] if f else None))
    fig.supxlabel("Time from nominal center (d)",fontsize=11)
    CAT.mkdir(exist_ok=True, parents=True)
    fig.savefig(CAT/"repeat_check.pdf")
    fig.savefig(OUT/"repeat_check.png",dpi=106)
    plt.close(fig)
    write_table(CAT/"repeat_check.csv",records)


if __name__ == "__main__":
    from scripts.search.selection12_single_images import BASE, BATCHES
    stars = {x["source_id"]: x for batches in BATCHES.values() for b in batches for x in read(BASE / b / "targets.csv")}
    write_table(OUT/"stars.csv",list(stars.values()))
    test()
    dip_test()

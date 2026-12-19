"""Illustrate the two archived single-event reviews and their follow-up checks."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import textwrap

from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
import numpy as np
from scripts.common.pulse_search import template
from scripts.search.selection12_single_images import ROOT, CAT, PIX, OUT, events, read
from scripts.search.selection12_single_frames import FRAMES
from scripts.search.selection12_single_metrics import series

INK, BLUE, ORANGE, TEAL, GRAY = "#122b44", "#235c99", "#ba520a", "#047568", "#52667b"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#adbdc9",
                     "axes.labelcolor": GRAY, "text.color": INK, "axes.titlecolor": INK,
                     "ytick.color": GRAY, "xtick.color": GRAY, "pdf.fonttype": 42})
rows = {r["review_id"]: r for r in read(CAT / "review.csv")}
for event in events():
    row = rows[event["review_id"]]
    assert event["event_id"] == row["event_id"]
    row["label"] = event["label"]
    row["center"] = float(event["center_btjd"])
    row["width"] = float(event["duration_days"])


def curve(ax, t, f, color, size=2):
    ax.plot(t, f, ".", ms=size, mew=0, color=color, rasterized=len(t)>300)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="y", color="#e0ebf2", lw=.5)
    ax.tick_params(length=2, pad=2)


def local(ax, r, aperture=None):
    c, w = r["center"], r["width"]
    hw = max(1.5, 2.5*w)
    ax.axvspan(-w/2, w/2, lw=0, color="#fbe2b3", alpha=.55)
    if aperture is None:
        z = series(r["label"])
        t = z["time"] - c
        near = abs(t) < hw
        used = []
        for key, color in [("sap", ORANGE), ("flux", BLUE)]:
            if key in z and np.isfinite(z[key][near]).any():
                f = z[key][near]
                curve(ax, t[near], (f - np.nanmedian(f))*1e3, color, 2.4)
                used.append(key)
        ax.set_title("Prepared and SAP" if "sap" in used else "Prepared", pad=3)
    else:
        curve(ax, aperture["time"]-c, aperture["aperture"]/1e3, TEAL, 2.6)
        x = np.linspace(-w, w, 200)
        if r["prepared_ppm"]:
            ax.plot(x, template(x, 0, w)*float(r["prepared_ppm"])/1e3, c=INK, lw=.85)
        ax.set_title("Cutout and reference pulse", pad=3)
    ax.set_xlim(-hw,hw)


def stamp(ax, p, key):
    z = p[key]
    ref = key == "median_image"
    if ref:
        ax.imshow(np.log10(np.maximum(z-np.nanmin(z)+1,1)), origin="lower", cmap="viridis")
    else:
        limit = max(1e-9, np.nanpercentile(abs(z),99))
        ax.imshow(z, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    col = "white" if ref else INK
    ax.add_patch(Circle(p["target"],1.6,edgecolor=col,facecolor="none",lw=.6))
    ax.plot(*p["target"], "+", mew=1, ms=6, color=col)
    ax.set_axis_off()
    ax.set_title("Median" if ref else "Difference", pad=3)


def strip(ax, imgs, target, percentile=99.7):
    # Native pixels with a one-pixel separator and one common scale per sequence.
    n = len(imgs)
    field = np.full((9, 10*n-1), np.nan)
    for j, im in enumerate(imgs):
        field[:, j*10:j*10+9] = im
    scale = max(1.e-9, np.nanpercentile(np.abs(field), percentile)) if np.isfinite(field).any() else 1
    ax.imshow(field, origin="lower", cmap="RdBu_r", vmin=-scale, vmax=scale, interpolation="nearest")
    ax.plot(np.arange(n)*10+target[0], np.full(n,target[1]), "+", ms=5, mew=.9, c=INK)
    ax.set_axis_off()


def panels(fig, r, y):
    c, w = r["center"], r["width"]
    add = fig.add_axes
    fig.text(.04,y+.286,f"{r['review_id']}    /    TIC {r['tic_id']}    /    S{r['sector']}    /    BTJD {c:.5f}    /    D = {w:.4f} d", weight="bold",fontsize=11)
    fig.text(.96,y+.286,r["disposition"]+"    /    "+r["pattern"],color=TEAL,fontsize=11,ha="right",weight="bold")
    fig.text(.04,y+.265,r["evidence"],fontsize=8.1)
    ax = add([.066,y+.12,.203,.108])
    data = series(r["label"])
    curve(ax,data["time"]-c,data["flux"]*1e3,BLUE)
    ax.axvline(0,c=ORANGE,lw=.75)
    ax.set_title("Full sector", pad=3)
    local(add([.33,y+.12,.19,.108]), r)
    fig.text(.04,y+.070,"Time from trigger (d)    /    Flux (ppt)",color=GRAY)
    fig.text(.04,y+.051,f"{r['product']}    /    Camera {r['camera']}    CCD {r['ccd']}    /    P = {float(r['period_days']):.4f} d",color=GRAY)
    fig.text(.04,y+.032,f"Controls above +3    {r['controls_pos']} / {r['controls_n']}      |      Fitted cycles    {r['cycles']}",color=GRAY)
    if r["image_status"]=="unavailable":
        fig.text(.763,y+.16,"No usable image at the trigger",ha="center",color=GRAY)
        return
    with np.load(PIX/(r["event_id"]+".npz")) as p, np.load(FRAMES/(r["review_id"]+".npz")) as v:
        valid = r["image_status"] != "invalid_norm"
        if valid:
            local(add([.574,y+.12,.16,.108]),r,p)
        else:
            fig.text(.66,y+.16,"Nonpositive aperture baseline",ha="center",color=GRAY)
        stamp(add([.75,y+.12,.10,.108]),p,"median_image")
        stamp(add([.86,y+.12,.10,.108]),p,"delta")
        strip(add([.365,y+.012,.595,.061]),v["frames"],p["target"])
    if valid:
        fig.text(.04,y+.013,f"Cutout fits (ppm)    {float(r['aperture_ppm']):+.0f}    /    {float(r['fixed_sky_ppm']):+.0f}       |       {r['image_status']}",color=GRAY)
    fig.text(.365,y+.077,"Earlier    /    Nine difference frames from -1.05 D to +1.05 D    /    Later",color=GRAY)


def page(batch):
    fig = plt.figure(figsize=(12,12))
    for y, r in zip([.671,.347,.023],batch):
        panels(fig,r,y)
    fig.text(.04,.982,"TESS    /    Single-event review       •       Prepared flux in blue, SAP in orange, cutout flux in green",color=GRAY)
    fig.text(.96,.982,f"{batch[0]['atlas']}     /     {batch[0]['page']}",ha="right",color=GRAY)
    return fig

def normalized(r):
    info = json.loads((PIX/(r["event_id"]+".json")).read_text())
    with fits.open(ROOT/info["cutout_path"]) as h:
        a = h[1].data
        use = (a["QUALITY"]==0) & (abs(a["TIME"]-r["center"])<.83)
        t = a["TIME"][use]-r["center"]
        v = a["FLUX"][use].astype(float)
    v -= np.nanmedian(v,axis=(1,2))[:,None,None]
    q = abs(t)>.255
    design = np.c_[np.ones(len(t)), t, t*t]
    f = v.reshape(len(t),-1)
    f -= design @ np.linalg.lstsq(design[q],f[q],rcond=None)[0]
    f /= np.maximum(np.median(abs(f[q]),axis=0), np.nanmedian(abs(f[q]))*.8)
    imgs = []
    for j in range(-6,7):
        k = abs(t-j*.0278)<.0139
        imgs.append(f[k].mean(axis=0).reshape(9,9) if k.any() else np.full((9,9),np.nan))
    return imgs, info["target_pixel"]


def previous():
    old = [r for r in rows.values() if r["prior_decision"]=="retained" and r["disposition"]!="SLB_recovery"]
    assert len(old)==14
    old.sort(key=lambda r:r["pattern"]!="MOVE")
    fig = plt.figure(figsize=(14,13))
    fig.text(.035,.962,"Fourteen previously unclassified brightenings",fontsize=17,weight="bold")
    fig.text(.035,.937,"Each row follows the same 9 × 9 pixels for 8.7 hours. The cross marks the Gaia position. Red indicates excess flux and blue indicates a deficit.",fontsize=10)
    fig.text(.035,.917,"A quadratic baseline and a pixel-specific noise scale suppress slow trends and bright stationary stars. Times are in hours from the trigger.",fontsize=10)
    left, width = .226, .747
    for j in range(13):
        fig.text(left+width*(j*10+4.5)/129,.889,f"{(j-6)*.0278*24:+.2f}",ha="center",color=GRAY,fontsize=9)
    for i, r in enumerate(old):
        y = .829-i*.059
        fig.text(.035,y+.035,f"{r['review_id']}    /    TIC {r['tic_id']}",fontsize=9,weight="bold")
        label = "Moving source" if r["pattern"]=="MOVE" else "Unresolved"
        fig.text(.035,y+.014,f"S{r['sector']}    /    {label}",fontsize=9,color=TEAL if label=="Moving source" else GRAY)
        strip(fig.add_axes([left,y,width,.057]),*normalized(r),99.)
    fig.text(.035,.024,"The image stretch is fixed within each row. Empty frames indicate missing exposures. A missing track does not establish lensing.",color=GRAY,fontsize=9)
    fig.savefig(CAT/"previous.pdf")
    fig.savefig(OUT/"previous.png",dpi=96)
    plt.close(fig)


def examples():
    fig = plt.figure(figsize=(13,11.6))
    fig.text(.04,.96,"False-positive patterns in Selections 1 and 2",weight="bold",fontsize=17)
    fig.text(.04,.934,"Times are relative to each trigger (days). Blue and orange show prepared and SAP photometry. Green is the new aperture and the dark line is the reference pulse.",fontsize=10)
    for j,(rid,title,caption) in enumerate([
        ("S1-2245","Moving source","A bright residual crosses the aperture. See previous.pdf for the trajectory."),
        ("S2-0254","Image displacement","Opposite signs flank the target. The positive pulse reverses in the cutout."),
        ("S1-0112","Shared variation","43 of 70 comparison light curves have a local signal above +3 at the same time."),
        ("S2-0013","Eclipse shoulder","A deep minimum biases the fitted baseline. See repeat_check.pdf for the other cycles."),
        ("S1-2397","Column residual","A narrow vertical structure extends beyond the aperture."),
        ("S2-0039","Rapid crossing","A moving source produces a sharp peak. The image sequence is in the event atlas."),
    ]):
        r = rows[rid]
        assert r["disposition"]=="FP"
        y = .79-.145*j
        fig.text(.04,y+.086,title,weight="bold",fontsize=11)
        fig.text(.04,y+.064,f"{rid}   /   S{r['sector']}   /   TIC {r['tic_id']}",fontsize=8.8,color=TEAL)
        fig.text(.04,y+.043,textwrap.fill(caption,40),va="top",fontsize=8.7,linespacing=1.27)
        with np.load(PIX/(r["event_id"]+".npz")) as p:
            local(fig.add_axes([.305,y,.193,.096]),r)
            local(fig.add_axes([.56,y,.184,.096]),r,p)
            stamp(fig.add_axes([.766,y,.09,.096]),p,"median_image")
            stamp(fig.add_axes([.868,y,.09,.096]),p,"delta")
    fig.text(.04,.025,"Flux is in parts per thousand. Gold spans the search width D. Circles mark the 1.6-pixel aperture. The difference panel uses red for excess and blue for deficit.",color=GRAY,fontsize=9.5)
    fig.savefig(CAT/"patterns.pdf",dpi=135)
    fig.savefig(OUT/"patterns.png",dpi=104)
    plt.close(fig)


def chunk(group):
    key = sha256(Path(__file__).read_bytes()+json.dumps(group).encode()).hexdigest()[:16]
    dest = OUT/"chunks"/(group[0]["review_id"]+"_"+key+".pdf")
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        with PdfPages(tmp) as pdf:
            for i in range(0,len(group),3):
                fig = page(group[i:i+3])
                pdf.savefig(fig,dpi=105)
                plt.close(fig)
        tmp.replace(dest)
    return dest


def atlas():
    (OUT/"chunks").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for volume in sorted({r["atlas"] for r in rows.values()}):
            batch = [r for r in rows.values() if r["atlas"]==volume]
            parts = list(pool.map(chunk,[batch[j:j+45] for j in range(0,len(batch),45)]))
            subprocess.run(["mutool","merge","-o",str(CAT/volume),*map(str,parts)],check=True)
            print(volume,len(batch),flush=True)


if __name__ == "__main__":
    previous()
    examples()
    if "preview" in sys.argv:
        fig = page([rows[k] for k in ("S1-2245","S2-0254","S1-0199")])
        fig.savefig(OUT/"preview.png",dpi=90)
        plt.close(fig)
    else:
        atlas()

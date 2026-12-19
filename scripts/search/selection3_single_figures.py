"""Render the event atlas and examples from the reviewed Selection 3 table."""
import json
import sys
import textwrap
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

from scripts.common.pulse_search import template
from scripts.search.selection3_single_catalog import CAT, data, load_csv
from scripts.search.selection3_single_images import OUT, PIX, ROOT, events

INK, BLUE, ORANGE, TEAL, GRAY = "#122b44", "#235c99", "#ba520a", "#047568", "#52667b"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#adbdc9",
                     "axes.labelcolor": GRAY, "text.color": INK, "axes.titlecolor": INK,
                     "ytick.color": GRAY, "xtick.color": GRAY, "pdf.fonttype": 42})
rows = {int(r["review_id"]): r for r in load_csv(CAT / "review.csv")}
for event in events():
    r = rows[event["rank"]]
    assert event["event_id"] == r["event_id"]
    r["label"] = event["label"]


def frames(r):
    d = json.loads((PIX / (r["event_id"] + ".json")).read_text())
    c, w = d["center_btjd"], d["duration_days"]
    with fits.open(ROOT / d["cutout_path"]) as h:
        a = h[1].data
        use = (a["QUALITY"] == 0) & (abs(a["TIME"] - c) <= 2.5*w)
        t = (a["TIME"][use].astype(float)-c)/w
        cube = a["FLUX"][use].astype(float)
    cube -= np.nanmedian(cube, axis=(1, 2))[:, None, None]
    outside = abs(t) > 1.1
    design = np.column_stack([np.ones_like(t), t])
    resid = cube.reshape(len(t), -1)
    resid -= design @ np.linalg.lstsq(design[outside], resid[outside], rcond=None)[0]
    bins = np.linspace(-1.05, 1.05, 10)
    images = []
    for lo, hi in zip(bins, bins[1:]):
        select = (t >= lo) & (t < hi)
        img = np.mean(resid[select], axis=0).reshape(9, 9) if select.any() else None
        images.append(img)
    scale = max(1e-9, np.nanpercentile(np.abs([x for x in images if x is not None]), 99.7))
    return images, d["target_pixel"], scale


def stamp(ax, img, target, limit=None, show_ap=False):
    if img is None:
        ax.set_facecolor("#ebeff2")
        ax.text(.5, .5, "gap", ha="center", va="center", color=GRAY, transform=ax.transAxes)
    elif limit is None:
        ax.imshow(np.log10(img - np.nanmin(img) + 1), origin="lower", cmap="cividis")
    else:
        ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    if img is not None:
        for color, lw in [("white", 2.3), ("#16283a", 1.0)]:
            ax.plot(*target, marker="+", ms=8, mew=lw, color=color)
        if show_ap:
            ax.add_patch(Circle(target, 1.6, fill=False, ec="white", lw=1.2))
    ax.set(aspect="equal", xlim=(-.5, 8.5), ylim=(-.5, 8.5), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)


def strip(fig, r, x, y, width, labels=True):
    images, target, limit = frames(r)
    for j, img in enumerate(images):
        h = width/9 * fig.get_figwidth()/fig.get_figheight()
        ax = fig.add_axes([x+j*width/9, y, width/9-.003, h])
        stamp(ax, img, target, limit)
        if labels:
            ax.set_title(f"{(j-4)*2.1/9:+.2f} D", fontsize=8, pad=3)
    return limit


def series(ax, x, y, color=BLUE, label=None, size=2.4):
    ax.plot(x, y, ".", ms=size, mew=0, color=color, label=label, rasterized=len(x) > 420)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.tick_params(length=3)
    ax.grid(axis="y", color="#e9eef3", lw=.6)


def span(ax, w, hw):
    ax.axvspan(-w/2, w/2, lw=0, color="#fbe2b3", alpha=.55, zorder=-2)
    ax.set(xlim=(-hw, hw), xlabel="Time from trigger (d)")


def atlas_page(r):
    z, p = data(r)
    c, w = float(p["center"]), float(p["duration"])
    x = z["time"] - c
    hw = max(1.5, 2.5*w)
    mask = abs(x) < hw
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(.049, .951, f"TIC {r['tic_id']}     /     S{r['sector']}     /     BTJD {c:.5f}",
             fontsize=16, weight="bold")
    fig.text(.958, .955, f"#{int(r['review_id']):03d}    {r['disposition']}    /    {r['pattern']}",
             ha="right", fontsize=12, color=TEAL, weight="bold")
    fig.text(.05, .917, f"Gaia DR4  {r['gaia_dr4_source_id']}       {r['product']}   ·   camera {r['camera']} / CCD {r['ccd']}       D = {w:.4f} d       "
             f"P = {float(r['period_days']):.4f} d       i = {float(r['inclination_deg']):.3f}°       {r['subset']} review", color=GRAY)
    fig.text(.05, .877, textwrap.fill(r["evidence"], 126), fontsize=10)
    axes = [fig.add_axes([x0, y, width, .19]) for y in (.612, .327)
            for x0, width in ((.084, .292), (.467, .291), (.792, .17))]
    ax, local, ref, aux, aperture, diff = axes
    series(ax, x, z["flux"]*1e3, size=2)
    ax.axvline(0, lw=.9, c=ORANGE)
    ax.set(title="Full sector", xlabel="Time from trigger (d)", ylabel="Flux (ppt)")
    for k, col in (("flux", BLUE), ("sap", ORANGE)):
        if k in z and np.isfinite(z[k][mask]).any():
            y = z[k][mask]
            series(local, x[mask], (y - np.nanmedian(y))*1e3, col, "prepared" if k == "flux" else "SAP")
    local.set(title="Local light curves", ylabel="Median-subtracted flux (ppt)")
    span(local, w, hw)
    local.legend(loc="best", framealpha=.85, borderpad=.2, ncol=2, fontsize=7, markerscale=2)
    stamp(ref, p["median_image"], p["target"], show_ap=True)
    ref.set_title("9 × 9 pixels  /  log scale")
    for j, (k, col) in enumerate((("background", BLUE), ("cy", ORANGE), ("cx", TEAL))):
        if k in z and np.isfinite(z[k][mask]).any():
            t, y = x[mask], z[k][mask]
        elif j == 0:
            t, y = p["time"] - c, p["background"]
        else:
            continue
        lo, hi = np.nanpercentile(y, [1, 99])
        series(aux, t, j + .72*np.clip((y-lo)/max(hi-lo, 1e-12), -.14, 1.14), col)
    aux.set(title="Background and centroids", ylim=(-.2, 3.05), yticks=[.36,1.36,2.36],
            yticklabels=["Sky","Y","X"])
    span(aux, w, hw)
    series(aperture, p["time"]-c, p["aperture"] / 1e3, color=TEAL, size=3)
    tx = np.linspace(-w, w, 250)
    aperture.plot(tx, template(tx, 0, w)*float(r["prepared_ppm"])/1e3, c=INK, lw=.9)
    span(aperture, w, hw)
    aperture.set(title="Cutout aperture and reference pulse", ylabel="Residual flux (ppt)")
    limit = max(1.e-12, np.nanpercentile(abs(p["delta"]), 99))
    stamp(diff, p["delta"], p["target"], limit)
    diff.set_title(f"Pixel fit  /  ±{limit:.2g} e⁻ s⁻¹")
    level = strip(fig, r, .051, .095, .91)
    fig.text(.051, .259, f"Time-resolved residuals     /     red = positive, blue = negative     /     ±{level:.2g} e⁻ s⁻¹     /     cross = target", color=GRAY)
    fmt = lambda k: f"{float(r[k]):,.0f}" if r[k] else "n/a"
    fig.text(.051, .063, f"Amplitude (ppm)      prepared  {fmt('prepared_ppm')}       SAP  {fmt('sap_ppm')}       aperture  {fmt('aperture_ppm')}       fixed sky  {fmt('fixed_sky_ppm')}", weight="bold")
    fig.text(.051, .033, f"Control fits above +3     {r['controls_pos']} / {r['controls_n']}          Nominal cycles with data     {r['cycles']}          Nearest edge     {float(r['edge_days']):.3f} d          Selection 3    ·    single-event review", color=GRAY)
    return fig

def examples():
    cases = [
        (13, "Moving source", "A compact track crosses the target"),
        (2, "Repeated variability", "2.55 d modulation in a 152.66 d binary"),
        (34, "Common signal", "14 of 16 control fits exceed +3"),
        (35, "Detector column", "A full column brightens together"),
        (55, "Adjacent dip", "A dip biases the fitted baseline"),
        (120, "Flux correction", "SAP dims during the apparent peak"),
    ]
    fig = plt.figure(figsize=(9, 11))
    fig.text(.045, .967, "False positives in the TESS single-pulse search", weight="bold", fontsize=16)
    fig.text(.045, .940, "Selection 3     /     Prepared flux in blue, SAP in orange. The vertical line and shaded interval locate the trigger.", color=GRAY)
    fig.text(.265, .907, "Full sector", weight="bold", ha="center")
    fig.text(.642, .907, "Local flux", weight="bold", ha="center")
    fig.text(.893, .907, "Pixel fit", weight="bold", ha="center")
    for j, (i, title, caption) in enumerate(cases):
        r = rows[i]
        z, p = data(r)
        x, w = z["time"] - float(p["center"]), float(p["duration"])
        y = .777 - j*.142
        fig.text(.101, y+.097, f"{chr(j+97)})  {title}", fontsize=10, weight="bold", color=TEAL)
        fig.text(.364, y+.097, f"TIC {r['tic_id']}   S{r['sector']}", fontsize=8.4)
        fig.text(.955, y+.097, caption, ha="right", fontsize=8.3, color=GRAY)
        ax = fig.add_axes([.101, y, .317, .086])
        local = fig.add_axes([.495, y, .30, .086])
        diff = fig.add_axes([.835, y, .116, .086])
        series(ax, x, z["flux"]*1e3, size=1.9)
        ax.set_ylabel("ppt")
        ax.axvline(0, lw=.85, c=ORANGE)
        hw = max(.3, 2.5*w)
        select = abs(x) < hw
        for k, color in (("sap", ORANGE), ("flux", BLUE)):
            signal = z[k][select]
            series(local, x[select], (signal - np.nanmedian(signal))*1e3, color, size=2.9 if k=="sap" else 2.)
        span(local, w, hw)
        local.set_xlabel("")
        for panel in [local, ax]:
            panel.tick_params(labelsize=7)
            panel.yaxis.set_major_locator(MaxNLocator(3))
        stamp(diff, p["delta"], p["target"], np.nanpercentile(abs(p["delta"]), 99))
    fig.text(.46, .029, "Time from trigger (d)", ha="center", color=GRAY)
    fig.text(.955, .029, "Cross = target     /     red = positive     /     blue = negative", fontsize=8, ha="right", color=GRAY)
    return fig


def moving():
    fig = plt.figure(figsize=(10,8))
    fig.text(.047, .946, "Moving sources crossing TESS apertures", weight="bold", fontsize=16)
    fig.text(.047, .904, "Residual images in time order. Each stamp is 9 × 9 pixels. The cross marks the target. D is the fitted search width.", color=GRAY)
    for j, i in enumerate((13, 10, 37, 40, 51)):
        row = rows[i]
        y = .718 - .166*j
        level = strip(fig, row, .053, y, .895, labels=(j==0))
        fig.text(.055, y-.020, f"#{i:03d}    TIC {row['tic_id']}    /    S{row['sector']}    /    BTJD {float(row['center_btjd']):.5f}", weight="bold", fontsize=9)
        fig.text(.944, y-.020, f"D = {float(row['duration_days']):.2f} d     /     ±{level:.2g} e⁻ s⁻¹", ha="right", color=GRAY)
    return fig


def make_patterns():
    with PdfPages(CAT / "patterns.pdf") as pdf:
        for draw in [examples, moving]:
            fig = draw()
            pdf.savefig(fig, dpi=170)
            fig.savefig(OUT / (draw.__name__ + ".png"), dpi=142)
            plt.close(fig)

if __name__ == "__main__":
    if "atlas" in sys.argv or len(sys.argv) == 1:
        with PdfPages(CAT / "atlas.pdf") as pdf:
            for i, row in rows.items():
                fig = atlas_page(row)
                pdf.savefig(fig, dpi=135)
                if i in (13, 55, 107):
                    fig.savefig(OUT / f"check_{i}.png", dpi=100)
                plt.close(fig)
                if i % 25 == 0:
                    print(i, "pages", flush=True)
    if "patterns" in sys.argv or len(sys.argv) == 1:
        make_patterns()

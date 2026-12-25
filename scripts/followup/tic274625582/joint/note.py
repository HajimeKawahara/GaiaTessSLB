"""Two-page English analysis note generated from the published numerical tables."""
from datetime import datetime, timezone
from textwrap import wrap

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from .figures import DATA, read, plt, NAVY, BLUE, TEAL

WIDTH, HEIGHT = 8.5, 11
DATE = datetime(2026, 12, 26, tzinfo=timezone.utc)


def page(n, title):
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    fig.text(.061, .95, "GAIA DR4   /   TESS      •      SELECTION 6", size=9, weight="bold", color=TEAL)
    fig.text(.94, .95, "26 DEC 2026", ha="right", size=9, color=TEAL)
    fig.text(.06, .901, title, size=21, weight="bold")
    fig.text(.06, .035, "GaiaTessSLB     /     TIC 274625582     •     Gaia DR4 1419782601691058304",
             size=8.5, color=BLUE)
    fig.text(.94, .035, f"{n}   /   2", size=8.5, color=BLUE, ha="right")
    return fig


def paragraph(fig, top, text, size=10, width=100):
    fig.text(.06, top, "\n".join(wrap(text, width)), size=size, va="top", linespacing=1.35, color=NAVY)


def image(fig, name, left, top, width):
    data = plt.imread(DATA/name)
    height = WIDTH/HEIGHT * width * data.shape[0]/data.shape[1]
    ax = fig.add_axes([left, top-height, width, height])
    ax.imshow(data, interpolation="none")
    ax.set_axis_off()


def build():
    rows, diag = read()
    metadata = dict(Title="TIC 274625582 | Joint TESS and Gaia fit", CreationDate=DATE, ModDate=DATE)
    with PdfPages(DATA/"tic274625582_joint.pdf", metadata=metadata) as pdf:
        fig = page(1, "TIC 274625582   /   A possible lensing pulse")
        paragraph(fig, .872, "A hydrogen-atmosphere white dwarf crossing the star would produce a net "
                  f"brightening of {rows[23]['median']} ppm in a 10-minute exposure. The joint fit allows "
                  "several pulse times. The source of the light remains uncertain, and TESS shows no secure "
                  "secondary eclipse. We retain the self-lensing candidate classification.", width=103)
        image(fig, "fit.png", .035, .80, .93)
        paragraph(fig, .488, "Figure 1. The fit uses 2,385 points in 11 primary windows, 1,519 in six secondary "
                  "windows, 645 along-scan positions in 73 transits and 29 radial velocities. Black TESS points "
                  "average 20 minutes after removing quadratic baselines. One representative orbit sets the fold "
                  "and residuals. Blue bands give 68% and 95% intervals after centering each draw on its own "
                  "conjunction. Open circles show predictions for each Gaia transit. The inset shows the sky orbit.",
                  size=9, width=114)
        image(fig, "timing.png", .078, .383, .844)
        fig.text(.06, .196, "How well do we know the pulse time?", size=13, weight="bold", color=BLUE)
        paragraph(fig, .179, f"Figure 2. The dashed line marks the survey prediction at BTJD {diag['ref_tess_btjd']:.5f}. "
                  f"{100*diag['within_3p6h']:.1f}% of draws fall within 3.6 hours of it. Another group reaches "
                  "the early boundary of the fitted interval. The bars count draws in 15-minute bins. This "
                  "distribution depends on the ±0.6-day timing range and the assumed foreground crossing. "
                  "It cannot establish a detection. The survey estimate of +318 ± 58 ppm used 12 windows "
                  "with fixed timing, including Sector 20, which lacks enough baseline for this fit.", width=102)
        pdf.savefig(fig)
        plt.close(fig)

        fig = page(2, "Joint parameter estimates")
        paragraph(fig, .876, "Table 1. Marginal posterior percentiles conditional on the crossing model. The period, "
                  "mass and 10-minute peak on the candidate page are the medians below. BTJD is BJD (TDB) minus 2,457,000.",
                  size=9, width=112)
        xx = [.07, .553, .699, .809, .929]
        def line(y, labels, bold=False):
            for i, label in enumerate(labels):
                fig.text(xx[i], y, label, ha="left" if i < 2 else "right", size=8.7, color=NAVY,
                         weight="bold" if bold or i == 3 else "normal")
        line(.824, ["Parameter", "Unit", "16th", "Median", "84th"], True)
        section = ""
        y = .802
        for r in rows:
            if section != r["section"]:
                section = r["section"]
                fig.add_artist(Rectangle((.06, y-.003), .88, .017, fc="#e2f2f4", lw=0))
                fig.text(.07, y, section, size=8.8, color=TEAL, weight="bold")
                y -= .017
            line(y, [r[k].replace("-", "−") if k in ("p16","median","p84") else r[k]
                     for k in ("parameter", "unit", "p16", "median", "p84")])
            y -= .0167
        fig.text(.06, .146, "Assumptions and checks", color=BLUE, weight="bold", size=11)
        paragraph(fig, .132, "One eccentric orbit predicts both conjunctions, photocentre motion and radial velocity. "
                  "The model uses Montréal thick-hydrogen cooling tracks, DA spectra, correlated TESS noise and both "
                  "inclination signs. "
                  f"{diag['chains']} Metropolis chains retained {diag['retained']:,} draws each. Maximum rank R̂ was "
                  f"{diag['max_rhat']:.4f} and the minimum bulk or tail effective sample size was {int(diag['min_ess']):,}. "
                  "The white dwarf temperature and eclipse depth depend on the assumed atmosphere and priors.",
                  size=8.7, width=118)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    build()

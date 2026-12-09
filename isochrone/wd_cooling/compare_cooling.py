"""Compare WD cooling grids with the two independently fitted primary ages."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
MODELS = {
    "Montreal_thick": ("Montréal · thick H", "#006b75", "-"),
    "Montreal_thin": ("Montréal · thin H", "#9c4e08", (0, (5, 2.6))),
    "BaSTI_DA_C07": ("BaSTI · H atmosphere", "#514098", (0, (2, 2))),
}
BAND = "#96c8c7"
ZERO_LIFETIME_TITLE = "Assuming zero progenitor lifetime"


def cooling_age(tracks, mass, teff):
    """Interpolate log age in log Teff on each cooling branch, then in WD mass."""
    masses = np.unique(tracks.wd_mass_msun)
    if not masses[0] <= mass <= masses[-1]:
        raise ValueError(f"WD mass {mass} outside the cooling grid")
    hi = min(np.searchsorted(masses, mass, side="right"), len(masses)-1)
    lo = hi - 1
    ages = []
    for m in masses[[lo, hi]]:
        seq = tracks[tracks.wd_mass_msun == m].sort_values("teff_k")
        if np.min(teff) < seq.teff_k.min() or np.max(teff) > seq.teff_k.max():
            raise ValueError(f"WD temperature outside the cooling sequence at {m}")
        ages.append(np.interp(np.log(teff), np.log(seq.teff_k), np.log(seq.cooling_age_gyr)))
    weight = (mass-masses[lo]) / (masses[hi]-masses[lo])
    return np.exp((1-weight)*ages[0] + weight*ages[1])


def progenitor_mass(final_mass):
    """Invert the three MIST IFMR segments of Cummings et al. (2018), Eqs. 4–6."""
    # Rounded adjacent fits differ by <= 0.0011 Msun in final mass at a join.
    join1 = ((0.080*2.85 + 0.489) + (0.187*2.85 + 0.184)) / 2
    join2 = ((0.187*3.60 + 0.184) + (0.107*3.60 + 0.471)) / 2
    return np.select([final_mass <= join1, final_mass <= join2],
                     [(final_mass-0.489)/0.080, (final_mass-0.184)/0.187],
                     default=(final_mass-0.471)/0.107)


def age_measurements(star, age_draws, lifetimes):
    rng = np.random.default_rng(int(star.tic))
    masses = rng.normal(star.wd_mass_msun, star.wd_mass_sigma_msun, 400_000)
    initial = progenitor_mass(masses)
    grid = lifetimes.initial_mass_msun
    good = (initial >= max(0.83, grid.min())) & (initial <= min(7.20, grid.max()))
    def lifetime(m):
        return np.exp(np.interp(np.log(m), np.log(grid), np.log(lifetimes.pre_wd_age_gyr),
                                left=np.nan, right=np.nan))
    nominal_initial = float(progenitor_mass(star.wd_mass_msun))
    nominal_tau = float(lifetime(nominal_initial))
    tau = lifetime(initial[good])
    iso16, iso50, iso84 = np.quantile(age_draws, [.16, .5, .84])
    delta = rng.choice(age_draws, size=tau.size) - tau
    q16, q50, q84 = np.quantile(delta, [.16, .5, .84])
    t16, t50, t84 = np.quantile(tau, [.16, .5, .84])
    return dict(tic=int(star.tic), iso_q16=iso16, iso_q50=iso50, iso_q84=iso84,
                progenitor_mass_nominal=nominal_initial, progenitor_gyr_nominal=nominal_tau,
                progenitor_q16=t16, progenitor_q50=t50, progenitor_q84=t84,
                corrected_nominal=iso50-nominal_tau, corrected_q16=q16, corrected_q50=q50,
                corrected_q84=q84, fraction_outside_model=1-good.mean(),
                fraction_nonpositive_corrected=np.mean(delta <= 0))


def track_curves(model_groups, m, sigma, temperature_k):
    main = model_groups["Montreal_thick"]
    low, high = m-sigma, m+sigma
    grid_m = np.unique(main.wd_mass_msun)
    band_masses = np.r_[low, grid_m[(grid_m>low) & (grid_m<high)], high]
    edges = np.array([cooling_age(main, mass, temperature_k) for mass in band_masses])
    centers = {name: cooling_age(grid, m, temperature_k) for name, grid in model_groups.items()}
    return centers, edges


def draw_measurement(ax, star, point, q16, q84, xmin, color, marker):
    teff = star.wd_teff_k / 1000
    left = max(q16, xmin*1.02)
    ax.errorbar(point, teff, xerr=[[point-left], [q84-point]],
                yerr=[[star.teff_minus_k/1000], [star.teff_plus_k/1000]],
                fmt=marker, color=color, mfc="white", mew=1.6, ms=6.7, lw=1.25, capsize=3, zorder=5)
    if q16 < xmin:
        ax.plot(left, teff, marker="<", color=color, ms=6, zorder=6)


def plot(star, age, model_groups):
    massive = star.wd_mass_msun > 1.0
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=.082, right=.98, top=.755, bottom=.22, wspace=.12)
    fig.text(.082,.95,f"TIC {int(star.tic)}",fontsize=20,weight="bold")
    fig.text(.082,.893,rf"WD companion    $M = {star.wd_mass_msun:.3f} \pm {star.wd_mass_sigma_msun:.3f}\,M_\odot$"
             + rf"     $T_{{\rm eff}} = {star.wd_teff_k:.0f}^{{+{star.teff_plus_k:.0f}}}_{{-{star.teff_minus_k:.0f}}}$ K",
             fontsize=12)
    yrange = (5.8, 20.) if massive else (3.6, 14.)
    y = np.linspace(*yrange, 650)
    xlim = (.18, 10.8) if not massive else (.18, 5.4)
    centers, edges = track_curves(model_groups, star.wd_mass_msun, star.wd_mass_sigma_msun, y*1000)
    panels = [(ZERO_LIFETIME_TITLE, age["iso_q50"], age["iso_q16"], age["iso_q84"]),
              ("Subtracting the progenitor lifetime", age["corrected_nominal"],
               age["corrected_q16"], age["corrected_q84"])]
    for ax,(title, point, q16, q84) in zip(axes,panels):
        ax.fill_betweenx(y, edges.min(axis=0), edges.max(axis=0), color=BAND, alpha=.40, lw=0)
        for name, x in centers.items():
            _, color, pattern = MODELS[name]
            ax.plot(x,y,color=color,linestyle=pattern,lw=1.9)
        ax.set_xscale("log")
        ax.set(xlim=xlim, ylim=yrange)
        ax.set_title(title, fontsize=11.4, pad=10, loc="left", weight="bold")
        ticks = [.2, .5, 1, 2, 5] + ([10] if not massive else [])
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="both",direction="out",colors="#334754")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="both",alpha=.17,lw=.65)
        ax.set_axisbelow(True)
        draw_measurement(ax, star, point, q16, q84, xlim[0], "#17212b", "o")
        ax.text(.97,.95, f"{point:.2f} Gyr",ha="right",va="top",
                transform=ax.transAxes,fontsize=10,color="#17212b")
    axes[0].set_ylabel(r"WD $T_{\rm eff}$  ($10^3$ K)",fontsize=12)
    axes[0].set_xlabel("System age (Gyr)", fontsize=12)
    axes[1].set_xlabel("WD cooling age (Gyr)", fontsize=12)
    handles=[Line2D([],[],color=color,linestyle=pattern,lw=2,label=label)
             for label,color,pattern in MODELS.values()]
    handles.append(Patch(facecolor=BAND, alpha=.55, edgecolor="none",label=r"Thick H: $M_{\rm WD}\pm1\sigma$"))
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.077,.866),frameon=False,
               ncol=4,fontsize=9.7,handlelength=2.3,columnspacing=1.35,borderaxespad=0)
    note = "Points use the nominal WD mass; error bars show 16th–84th percentiles."
    if age["corrected_q16"] < xlim[0]:
        note += f"  Corrected lower bound: {age['corrected_q16']:.2f} Gyr (off scale)."
    fig.text(.082,.057,note,fontsize=9,color="#465260")
    for ext in ("png","pdf"):
        fig.savefig(ROOT / f"TIC{int(star.tic)}_cooling.{ext}", dpi=190, facecolor="white")
    plt.close(fig)


def plot_by_correction(stars, ages, model_groups):
    ordered = stars.set_index("tic").loc[[272090787, 382044802]].reset_index()
    age_by_tic = {age["tic"]: age for age in ages}
    scenarios = [
        ("uncorrected", ZERO_LIFETIME_TITLE, "System age (Gyr)",
         "iso_q50", "iso_q16", "iso_q84"),
        ("corrected", "With progenitor lifetime correction", "WD cooling age (Gyr)",
         "corrected_nominal", "corrected_q16", "corrected_q84"),
    ]
    temp = np.linspace(4., 19., 650)
    xlim = (.18, 10.8)
    legend = [Line2D([], [], color=color, ls=pattern, lw=1.9, label=label)
              for label, color, pattern in MODELS.values()]
    legend.append(Patch(facecolor=BAND, alpha=.5, lw=0, label=r"Thick H: WD mass $\pm1\sigma$"))
    for slug, title, xlabel, point_key, low_key, high_key in scenarios:
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.55), sharex=True, sharey=True)
        fig.subplots_adjust(left=.082, right=.979, top=.716, bottom=.194, wspace=.13)
        fig.text(.082, .955, title, fontsize=19, weight="bold", va="top")
        fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.077, .843),
                   ncol=4, frameon=False, fontsize=9.9, borderaxespad=0, columnspacing=1.6)
        note = "Error bars show the 16th–84th percentiles."
        for ax, star in zip(axes, ordered.itertuples(index=False), strict=True):
            age = age_by_tic[star.tic]
            point, low, high = (age[key] for key in (point_key, low_key, high_key))
            curves, edges = track_curves(model_groups, star.wd_mass_msun,
                                         star.wd_mass_sigma_msun, temp*1000)
            ax.fill_betweenx(temp, edges.min(axis=0), edges.max(axis=0), color=BAND, alpha=.4, lw=0)
            for name, curve in curves.items():
                _, color, pattern = MODELS[name]
                ax.plot(curve, temp, color=color, linestyle=pattern, lw=1.9)
            draw_measurement(ax, star, point, low, high, xlim[0], "#17212b", "o")
            ax.annotate(f"{point:.2f} Gyr", (point, star.wd_teff_k/1000),
                        xytext=(8, 9), textcoords="offset points", fontsize=10,
                        bbox=dict(facecolor="white", alpha=.85, edgecolor="none", pad=.7))
            ax.set_title(f"TIC {star.tic}", loc="left", pad=9, fontsize=13, weight="bold")
            ax.set_title(rf"$ {star.wd_mass_msun:.3f} \pm {star.wd_mass_sigma_msun:.3f}\,M_\odot$",
                         loc="right", pad=9, fontsize=10)
            ax.set(xscale="log", xlim=xlim, ylim=(4, 19))
            ax.set_xticks([.2, .5, 1, 2, 5, 10])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_yticks(np.arange(4, 19, 2))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.17, lw=.65)
            ax.set_axisbelow(True)
            if low < xlim[0]:
                note += f"  Arrow: TIC {star.tic}, lower bound {low:.2f} Gyr (off scale)."
        axes[0].set_ylabel(r"WD $T_{\rm eff}$  ($10^3$ K)", fontsize=12)
        fig.text(.53, .102, xlabel, fontsize=12, ha="center")
        fig.text(.082, .04, note, fontsize=9, color="#465260")
        for ext in ("png", "pdf"):
            fig.savefig(ROOT / f"WD_cooling_{slug}.{ext}", dpi=190, facecolor="white")
        plt.close(fig)


def main():
    stars = pd.read_csv(INPUT / "companions.csv")
    tracks = pd.read_csv(INPUT / "cooling_tracks.csv")
    groups = {name: tracks[tracks.model == name] for name in MODELS}
    lifetimes = pd.read_csv(INPUT / "progenitor_lifetimes.csv").sort_values("initial_mass_msun")
    ages, cooling = [], []
    with np.load(INPUT / "mist_age_draws.npz") as samples:
        for s in stars.itertuples(index=False):
            age = age_measurements(s, samples[f"tic{s.tic}"].ravel(), lifetimes)
            ages.append(age)
            for name, grid in groups.items():
                temps = [s.wd_teff_k+s.teff_plus_k, s.wd_teff_k, s.wd_teff_k-s.teff_minus_k]
                hot, nominal, cold = cooling_age(grid, s.wd_mass_msun, temps)
                cooling.append((s.tic, name, nominal, hot, cold))
            plot(s, age, groups)
    plot_by_correction(stars, ages, groups)
    pd.DataFrame(ages).to_csv(ROOT / "age_comparison.csv",index=False,float_format="%.8g")
    pd.DataFrame(cooling,columns=["tic","model","cooling_nominal_gyr","cooling_at_hot_teff_gyr",
                                  "cooling_at_cold_teff_gyr"]).to_csv(
        ROOT / "cooling_ages.csv",index=False,float_format="%.8g")


if __name__ == "__main__":
    main()

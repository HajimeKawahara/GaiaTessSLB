"""Fold the original TESS light curves of SLB6 (TIC 382044802).

Dependencies: python -m pip install numpy matplotlib astropy
Run from any directory:
    python /path/to/human/slb6_tess.py pdcsap  # Zoom in on self-lensing.
    python /path/to/human/slb6_tess.py sap     # Two cycles, showing beaming.
    python /path/to/human/slb6_tess.py sap --save beaming.png
Without --save, the figure opens with matplotlib.pyplot.show().

data/ links to 40 unmodified SPOC/TESS-SPOC light-curve FITS files from MAST
in ../data/raw/lightcurves/ (relative to human/); no data are duplicated.
Original filenames, headers, cadences, fluxes, errors and flags are retained.
Both modes use QUALITY=0 and finite, positive selected fluxes/errors, with
no flux clipping or additional CROWDSAP correction. Times are BTJD (TDB).
PDCSAP: display 20-minute bins over the full orbit; initially zoom to +/-0.5 day.
Inside that window, retain the local pulse baselines: fit a line within +/-1 day,
excluding +/-0.2 day, with coverage of the pulse and both baseline sides.
Outside it, bin the sector-normalized flux without a local baseline subtraction.
SAP: subtract a line per sector, retain every phase, and use 220 phase bins.
Both modes repeat the same bins over phases [-1, 1] for display; SAP initially
shows this full range. The secondary near +/-0.5 is continuous in this view.
Bins use inverse-variance means within each event (local pulse view) or sector
(all other phases), then equal group weights. Error bars are their standard error.
This is a data display, not a binary-model fit or a beaming significance test.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

# Median period and primary epoch from slb6_secondary_DA_v4_20261208.
PERIOD = 21.70529533220768  # days
T0 = 1345.3040023124881  # BJD_TDB - 2457000
DATA = Path(__file__).resolve().parent / "data"


def read_lightcurve(path, column):
    with fits.open(path) as hdus:
        table, header = hdus[1].data, hdus[1].header
        assert hdus[0].header["TICID"] == 382044802, path
        assert header["TIMESYS"] == "TDB" and header["BJDREFI"] == 2457000
        time, flux, error = [np.asarray(table[key], dtype=float)
                             for key in ["TIME", column, column + "_ERR"]]
        good = ((table["QUALITY"] == 0) & np.isfinite(time)
                & np.isfinite(flux) & (flux > 0)
                & np.isfinite(error) & (error > 0))
    time, flux, error = time[good], flux[good], error[good]
    norm = np.median(flux)
    return time, flux / norm - 1, error / norm


def subtract_line(time, flux, error, baseline):
    x = time - np.mean(time)
    line = np.polyfit(x[baseline], flux[baseline], 1, w=1 / error[baseline])
    return flux - np.polyval(line, x)


def bin_flux(phase, flux, error, centres, wrap=False):
    step = centres[1] - centres[0]
    index = np.floor((phase - centres[0]) / step + .5).astype(int)
    if wrap:
        index %= len(centres)
    use = (index >= 0) & (index < len(centres))
    weight = 1 / error[use]**2
    total = np.bincount(index[use], weights=weight, minlength=len(centres))
    value = np.bincount(index[use], weights=weight * flux[use], minlength=len(centres))
    return np.divide(value, total, out=np.full(len(centres), np.nan), where=total > 0)


def combine_bins(groups, centres):
    groups = np.asarray(groups)
    count = np.sum(np.isfinite(groups), axis=0)
    keep = count > 1
    mean = np.nanmean(groups[:, keep], axis=0)
    error = np.nanstd(groups[:, keep], axis=0, ddof=1) / np.sqrt(count[keep])
    return centres[keep], mean, error


def fold_lightcurves(mode):
    centres = (np.arange(-36, 37) * (20 / 1440) / PERIOD if mode == "pdcsap"
               else np.arange(220) / 220 - .5)
    paths = sorted(DATA.glob("*.fits"))
    if not paths:
        raise FileNotFoundError(f"No original FITS light curves in {DATA}")
    groups, full_groups = [], []
    half_bins = int(np.ceil(.5 * PERIOD / (20 / 1440)))
    full_centres = np.arange(-half_bins, half_bins + 1) * (20 / 1440) / PERIOD
    for path in paths:
        time, flux, error = read_lightcurve(path, mode.upper() + "_FLUX")
        phase = ((time - T0) / PERIOD + .5) % 1 - .5
        if mode == "sap":
            detrended = subtract_line(time, flux, error, np.ones(len(time), dtype=bool))
            groups.append(bin_flux(phase, detrended, error, centres, wrap=True))
        else:
            full_groups.append(bin_flux(phase, flux, error, full_centres))
            cycles = np.floor((time - T0) / PERIOD + .5).astype(int)
            for cycle in np.unique(cycles):
                dt = time - (T0 + cycle * PERIOD)
                use = np.abs(dt) < 1
                x, y, e = dt[use], flux[use], error[use]
                if (np.sum(x < -.2) < 10 or np.sum(x > .2) < 10
                        or np.sum(np.abs(x) < .1) < 3):
                    continue
                detrended = subtract_line(x, y, e, np.abs(x) > .2)
                groups.append(bin_flux(x / PERIOD, detrended, e, centres))
    if not groups:
        raise ValueError("No light curves with sufficient baseline and pulse coverage")
    phase, mean, error = combine_bins(groups, centres)
    if mode == "pdcsap":
        full_phase, full_mean, full_error = combine_bins(full_groups, full_centres)
        outside = np.abs(full_phase) > .5 / PERIOD
        phase = np.concatenate([phase, full_phase[outside]])
        mean = np.concatenate([mean, full_mean[outside]])
        error = np.concatenate([error, full_error[outside]])
    order = np.argsort(phase)
    print(f"{len(paths)} FITS files; {len(groups)} {'events' if mode == 'pdcsap' else 'sectors'}; "
          f"{len(phase)} phase bins")
    return phase[order], mean[order] * 1e6, error[order] * 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flux", choices=["pdcsap", "sap"], nargs="?", default="pdcsap")
    parser.add_argument("--save", type=Path, help="Save a figure instead of opening a window")
    args = parser.parse_args()
    phase, flux, error = fold_lightcurves(args.flux)
    phase = np.concatenate([phase - 1, phase, phase + 1])
    flux, error = np.tile(flux, 3), np.tile(error, 3)
    display = np.abs(phase) <= 1
    phase, flux, error = phase[display], flux[display], error[display]
    plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.errorbar(phase, flux, yerr=error, fmt=".", color="C0", elinewidth=.8)
    ax.axhline(0, color="0.7", linewidth=.7)
    limit = .5 / PERIOD if args.flux == "pdcsap" else 1.
    if args.flux == "pdcsap":
        visible = np.abs(phase) <= limit
        low, high = np.min(flux[visible] - error[visible]), np.max(flux[visible] + error[visible])
        padding = .05 * (high - low)
        ax.set_ylim(low - padding, high + padding)
    ax.set(xlim=(-limit, limit), xlabel="Orbital phase (primary pulse = 0)",
           ylabel="Relative flux (ppm)", title=f"SLB6 / TIC 382044802 ({args.flux.upper()})")
    if args.save:
        fig.savefig(args.save, dpi=180)
        plt.close(fig)
        print(args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()

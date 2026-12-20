"""Independent Koester (2010) surface spectra near the published SED solution.

Re-evaluate specific nominal points in the same atmospheric family. The
published PHOENIX primary, SED weights and PHOEBE constraints are not refit.
"""

from pathlib import Path
import argparse
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import RegularGridInterpolator
from astropy.io.votable import parse_single_table
from astropy.constants import sigma_sb
from astropy.io import fits
from . import WORK, RAW
from .common import read, save, table
from .predict import posterior
from .spectra import weights, absolute, AA, BANDS
from .orbit import GSUN, EARTH
from .fetch_koester import filename, TEMPS, GRAVITIES


def grid():
    cells = []
    norm = []
    for g in GRAVITIES:
        temp = []
        for t in TEMPS:
            v = parse_single_table(RAW / filename(t, g))
            keys = {p.name: p.value for p in v.params}
            assert float(keys["teff"]) == t and float(keys["logg"]) == g
            assert keys["Char_FluxAxis_Unit"] == "ERG/CM2/S/A"
            s = v.to_table()
            w, flam = (np.array(s[k], float) for k in ["WAVELENGTH", "FLUX"])
            assert w.min() < 1340 and w.max() > 11270 and np.all(np.diff(w) > 0)
            bol = np.trapezoid(flam, w) / (sigma_sb.cgs.value * t**4)
            # Wavelength grid is finite. Check for a missing pi or unit conversion.
            assert 0.91 < bol < 1.05
            norm.append(bol)
            temp.append(weights(w, 0.09) @ (flam * w**2 / AA))
        cells.append(temp)
    return RegularGridInterpolator((GRAVITIES, TEMPS), np.log(cells)), norm


def solution(model, m, plx, xp, obs, third):
    rows = []

    def flux(t, r, fixed=None):
        logg = fixed if fixed is not None else np.log10(GSUN * m / (EARTH * r) ** 2)
        return absolute(np.exp(model([[logg, t]])[0]), r * EARTH, plx)

    def record(name, t, r, fixed=None):
        y = flux(t, r, fixed)
        g = fixed if fixed is not None else np.log10(GSUN * m / (EARTH * r) ** 2)
        rows.append(
            dict(
                method=name,
                m2=m,
                plx=plx,
                T=t,
                radius=r,
                logg=g,
                **dict(zip(BANDS, y)),
                depth=1.0e6 * y[2] / xp["TESS"] / (1 + third),
                no_third=1.0e6 * y[2] / xp["TESS"],
                g_percent=100 * y[4] / xp["g"],
            )
        )

    record("SED point", 10900.0, 1.54)
    record("SED point at log g 8", 10900.0, 1.54, 8.0)
    for anchor in [["FUV", "TESS"], ["FUV", "NUV"], ["FUV", "g"], ["TESS"], ["FUV"]]:
        idx = [BANDS.index(b) for b in anchor]
        target = np.array([obs[b] for b in anchor])

        def residual(q):
            t, r = (q[0] * 1e4, q[1]) if len(q) == 2 else (10900.0, q[0])
            return np.log(flux(t, r)[idx] / target)

        bounds = np.sqrt(GSUN * m / 10 ** np.array(GRAVITIES)[[-1, 0]]) / EARTH
        guess = [1.1, 1.3] if len(anchor) == 2 else [1.3]
        limits = ([0.95, bounds[0]], [1.25, bounds[1]]) if len(anchor) == 2 else bounds
        fit = least_squares(
            residual, guess, bounds=limits, xtol=1e-13, gtol=1e-13, ftol=1e-13
        )
        assert fit.success and max(abs(fit.fun)) < 1.0e-6
        record(
            "+".join(anchor), fit.x[0] * 1e4 if len(anchor) == 2 else 10900.0, fit.x[-1]
        )
    return rows


def dilution(sol):
    """Catalog crowding applies only to the SPOC aperture, not to PRF fits."""
    spoc = []
    for source in sorted((RAW / "lightcurves").glob("hlsp_tess-spoc*fits")):
        head = fits.getheader(source, 1)
        spoc.append(
            dict(
                sector=fits.getheader(source)["SECTOR"],
                crowdsap=head["CROWDSAP"],
                flfrcsap=head["FLFRCSAP"],
            )
        )
    assert len(spoc) == 3
    p = posterior("no_pulse")
    binary_fraction = np.median(p["d_ppm"]) / sol[0]["no_third"]
    return dict(
        spoc=spoc,
        required_binary_fraction=binary_fraction,
        required_extra_over_binary=1 / binary_fraction - 1,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WORK / "koester")
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    a = read(WORK / "thermal/thermal.json")
    ext = read(WORK / "external/checks.json")
    xp = ext["xp"][0]["microjy"]
    obs = {k: v["median"] for k, v in a["observations"].items()}
    obs["NUV"] -= a["primary_nuv_microjy"]
    base = posterior("no_pulse")
    model, bol = grid()
    sol = solution(
        model, 1.08, np.median(base["parallax"]), xp, obs, np.median(base["third"])
    )
    table(out / "koester.csv", sol)
    save(
        out / "koester.json",
        dict(
            spectra=len(bol),
            dilution=dilution(sol),
            bolometric_ratio=[min(bol), max(bol)],
            observations=obs,
            solutions=sol,
        ),
    )
    for row in sol:
        print(
            row["method"],
            *[
                round(row[k], 4)
                for k in [
                    "T",
                    "radius",
                    "logg",
                    "FUV",
                    "NUV",
                    "TESS",
                    "no_third",
                    "g_percent",
                ]
            ],
        )


if __name__ == "__main__":
    main()

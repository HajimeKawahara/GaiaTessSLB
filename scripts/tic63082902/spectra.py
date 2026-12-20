"""Photon integrals in the observed frame. Flux densities in cgs per Hz."""

from functools import lru_cache
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from astropy.io import fits
from astropy.io.votable import parse_single_table
from astropy.constants import R_sun, pc
from slb5_epochs.atmosphere import spectra
from . import RAW, ROOT

BANDS = ["FUV", "NUV", "TESS", "G", "g", "r", "i"]
C = 299792.458
AA = C * 1.0e13
SOLAR_PC = (R_sun / pc).value


def dust(w):
    """CCM (1989) with R_V = 3.1. Wavelength in Angstroms."""
    x = 1e4 / w
    assert x.min() >= 0.3 and x.max() <= 8
    y = x - 1.82
    a = np.polyval(
        [0.32999, -0.77530, 0.01979, 0.72085, -0.02427, -0.50447, 0.17699, 1], y
    )
    b = np.polyval(
        [-2.09002, 5.30260, -0.62251, -5.38434, 1.07233, 2.28305, 1.41338, 0], y
    )
    z = np.maximum(x - 5.9, 0.0)
    u = (
        1.752
        - 0.316 * x
        - 0.104 / ((x - 4.67) ** 2 + 0.341)
        - 0.04473 * z * z
        - 0.009779 * z**3
    )
    v = (
        -3.09
        + 1.825 * x
        + 1.206 / ((x - 4.62) ** 2 + 0.263)
        + 0.213 * z * z
        + 0.1207 * z**3
    )
    return np.where(
        x > 3.3,
        u + v / 3.1,
        np.where(x < 1.1, (0.574 - 0.527 / 3.1) * x**1.61, a + b / 3.1),
    )


@lru_cache(None)
def filt(name):
    if name in ("G", "TESS"):
        path = (
            ROOT
            / "data/raw/wd_model"
            / ("tess_response.xml" if name == "TESS" else "gaia_g_response.xml")
        )
    else:
        path = RAW / ((("ztf_" + name) if name in "gri" else name) + ".xml")
    data = parse_single_table(path).to_table()
    w, t = np.array(data["Wavelength"], float), np.array(data["Transmission"], float)
    assert np.all(np.diff(w) > 0) and np.all(t >= 0)
    return w, t


@lru_cache(None)
def stellar():
    spec = []
    temps = np.arange(3750, 5001, 250)
    for met in ["ckm05", "ckp00"]:
        g = []
        for t in temps:
            tab = fits.getdata(RAW / f"{met}_{t}.fits", 1)
            w = np.array(tab["WAVELENGTH"], float)
            g.append([tab[f"g{j}"] for j in (40, 45, 50)])
        spec.append(g)
    grid = RegularGridInterpolator(
        ([-0.5, 0.0], temps, [4.0, 4.5, 5.0]), np.array(spec, float)
    )
    return w, grid


def primary(temp=4400, gravity=4.6, metal=-0.09):
    w, g = stellar()
    return w, g([[metal, temp, gravity]])[0] * w**2 / AA


def bb(w, t):
    return (
        2 * np.pi * 6.62607015e-27 * AA * 1e16 / w**3 / np.expm1(1.4387768775e8 / w / t)
    )


def coefficient(w, fn, band="TESS", av=0.09, speed=73.0, n=22401):
    fw, ft = filt(band)
    v = np.linspace(fw[0], fw[-1], n)
    weight = np.interp(v, fw, ft) / v * 10 ** (-0.4 * av * dust(v))
    b = speed / C
    d = np.sqrt((1 + b) / (1 - b))

    def integrate(shift):
        return np.trapezoid(weight * shift**3 * np.interp(v * shift, w, fn), v)

    return (integrate(d) - integrate(1.0 / d)) / (2 * b * integrate(1.0))


def weights(w, av):
    """Response-weight Fnu on the union of the model and filter wavelengths."""
    rows = []
    for band in BANDS:
        fw, ft = filt(band)
        assert w[0] < fw[0] and w[-1] > fw[-1]
        u = np.union1d(w[(w >= fw[0]) & (w <= fw[-1])], fw)
        d = np.diff(u) / 2
        wt = (np.r_[d, 0] + np.r_[0, d]) * np.interp(u, fw, ft) / u
        wt *= 10 ** (-0.4 * av * dust(u)) / np.sum(wt)
        i = np.searchsorted(w, u)
        z = (u - w[i - 1]) / (w[i] - w[i - 1])
        rows.append(
            np.bincount(i - 1, weights=wt * (1 - z), minlength=len(w))
            + np.bincount(i, weights=wt * z, minlength=len(w))
        )
    return np.asarray(rows)


def surface_star(t=4400, g=4.6, met=-0.09, av=0.09, blackbody=False):
    w, fn = primary(t, g, met)
    if blackbody:
        fn = bb(w, t)
    return weights(w, av) @ fn


def absolute(fn, r_solar, parallax):
    """AB flux in microJy with parallax in milliarcsec."""
    return 1.0e29 * fn * (r_solar * SOLAR_PC * parallax / 1e3) ** 2


@lru_cache(None)
def white(kind="DA", av=0.09):
    """Eddington Hnu -> 4 pi Hnu once, linear interpolation of log flux."""
    rows = spectra(kind)
    if not rows:
        raise ValueError(f"Empty {kind} atmosphere grid")
    temperatures = np.array(sorted(rows[0][2]))
    rates = []
    for g, w, m in rows:
        np.testing.assert_array_equal(np.array(sorted(m)), temperatures)
        waves = w * 1e10
        grid = 4 * np.pi * np.array([m[i] for i in temperatures])
        band = grid @ weights(waves, av).T
        assert np.all(band > 0)
        rates.append(band)
    return RegularGridInterpolator(
        ([r[0] for r in rows], temperatures), np.log(np.array(rates))
    )


def surface_wd(t, g, av=0.09, kind="DA"):
    return np.exp(white(kind, av)(np.stack(np.broadcast_arrays(g, t), axis=-1)))

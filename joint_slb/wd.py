"""Finite-temperature WD radii and approximate photon-counting band fluxes.

Radii use the cached Montreal / Bedard et al. (2020) CO-core, thick-H tracks.
Fluxes deliberately use blackbodies, not WD or main-sequence atmospheres.
Gaia DR3 G is a proxy response for DR4. The derived temperature therefore has
an atmosphere/passband systematic not represented by statistical errors.
See data/raw/wd_model/provenance.json for source URLs and checksums.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy.constants import R_sun, h, c, k_B
from astropy.io.votable import parse_single_table

DATA = Path(__file__).resolve().parents[1] / 'data/raw/wd_model'
MASS_BOUNDS = (0.4, 1.2)
TEMPERATURE_BOUNDS = (3000., 40000.)
FLUX_APPROXIMATION = 'Blackbody, photon-weighted; Gaia DR3 G response proxies DR4 G; no extinction.'


@lru_cache(maxsize=1)
def _tracks():
    tracks = []
    for path in sorted(DATA.glob('seq_*_thick.txt')):
        mass = int(path.name.split('_')[1]) / 100.
        # Every model occupies three lines; first line is index, Teff, log g, R, age, L.
        rows = np.array([[float(x) for x in line.split()]
                         for line in path.read_text().splitlines()[5::3]])
        if rows.shape[1] != 6 or not np.all(np.diff(rows[:, 1]) < 0):
            raise ValueError(f'Unexpected cooling sequence layout: {path}')
        if rows[:, 1].min() > TEMPERATURE_BOUNDS[0] or rows[:, 1].max() < TEMPERATURE_BOUNDS[1]:
            raise ValueError(f'Cooling sequence does not cover the adopted temperature domain: {path}')
        tracks.append((mass, np.log(rows[::-1, 1]), np.log(rows[::-1, 3] / R_sun.cgs.value)))
    if len(tracks) != 17 or (tracks[0][0], tracks[-1][0]) != MASS_BOUNDS:
        raise ValueError('Expected 17 cached thick-H cooling sequences from 0.4 to 1.2 Msun')
    return tracks


def radius_solar(mass_msun, teff_K):
    """Rwd/Rsun at mass and Teff; broadcast inputs; reject extrapolation.

    Interpolate log(radius) linearly in log(Teff) on each bracketing mass track,
    then interpolate log(radius) linearly in mass. Domain: 0.4--1.2 Msun,
    3000--40000 K. The CO-core assumption excludes helium-core ELM remnants.
    """
    mass, temp = np.broadcast_arrays(np.asarray(mass_msun, float), np.asarray(teff_K, float))
    if (np.any(~np.isfinite(mass)) or np.any(~np.isfinite(temp))
            or np.any((mass < MASS_BOUNDS[0]) | (mass > MASS_BOUNDS[1]))
            or np.any((temp < TEMPERATURE_BOUNDS[0]) | (temp > TEMPERATURE_BOUNDS[1]))):
        raise ValueError('WD mass/temperature outside [0.4, 1.2] Msun x [3000, 40000] K')
    tracks = _tracks()
    masses = np.array([r[0] for r in tracks])
    hi = np.clip(np.searchsorted(masses, mass.ravel(), side='right'), 1, len(masses)-1)
    lo = hi-1
    values = np.stack([np.interp(np.log(temp.ravel()), t, r) for _, t, r in tracks])
    j = np.arange(mass.size)
    weight = (mass.ravel()-masses[lo])/(masses[hi]-masses[lo])
    radius = np.exp((1-weight)*values[lo, j]+weight*values[hi, j]).reshape(mass.shape)
    return float(radius) if radius.ndim == 0 else radius


@lru_cache(maxsize=2)
def _bandpass(band):
    names = {'TESS': 'tess_response.xml', 'G': 'gaia_g_response.xml'}
    if band not in names:
        raise ValueError(f'Unsupported passband {band!r}; choose TESS or G')
    table = parse_single_table(DATA / names[band]).to_table()
    wavelength = np.asarray(table['Wavelength'].quantity.to_value('m'))
    throughput = np.asarray(table['Transmission'], float)
    if (not np.all(np.diff(wavelength) > 0) or not np.all(np.isfinite(throughput))
            or np.any(throughput < 0) or np.any(throughput > 1)):
        raise ValueError('Invalid cached throughput')
    return wavelength, throughput


def surface_photon_flux(teff_K, band='TESS'):
    """Blackbody photon flux per emitting area, integrated over the response.

    Returns SI photons / (s m^2), including hemispheric pi. Absolute calibration
    cancels in flux_ratio. The response is photon-counting; lambda/(h c) is
    applied exactly once. Broadcasting is supported in the temperature axis.
    """
    temp = np.asarray(teff_K, float)
    if np.any(~np.isfinite(temp)) or np.any(temp <= 0):
        raise ValueError('Temperature must be finite and positive')
    wavelength, throughput = _bandpass(band)
    exponent = h.value*c.value/(wavelength*k_B.value*temp[..., None])
    with np.errstate(over='ignore'):
        photons = 2*np.pi*c.value/(wavelength**4*np.expm1(exponent))
    flux = np.trapezoid(photons*throughput, wavelength, axis=-1)
    return float(flux) if flux.ndim == 0 else flux


def flux_ratio(m1, r1, t1, m2, t2, band='TESS'):
    """Unocculted WD/primary flux ratio, coupling Rwd to the same Mwd, Twd.

    Masses and radii are solar units, temperatures K. Primary mass m1 is checked
    but has no spectral role in the blackbody approximation. No third light or
    interstellar extinction is included; dilution belongs in the joint model.
    """
    m1, r1 = np.asarray(m1, float), np.asarray(r1, float)
    if np.any(~np.isfinite(m1)) or np.any(~np.isfinite(r1)) or np.any(m1 <= 0) or np.any(r1 <= 0):
        raise ValueError('Primary mass and radius must be finite and positive')
    result = (radius_solar(m2, t2)/r1)**2*surface_photon_flux(t2, band)/surface_photon_flux(t1, band)
    return float(result) if np.ndim(result) == 0 else result

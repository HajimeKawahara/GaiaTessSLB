"""phot.py -- small synthetic-photometry / model-reading library for the star + white-dwarf analysis (own code).

Filter curves: STScI TRDS (*_syn.fits), TESS response function v2.0 (HEASARC), Swift/UVOT effective areas (CALDB).
All band integrals are photon-counting:  <f_lam> = int f lam T dlam / int lam T dlam.
"""
import os
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
FILT = os.path.join(HERE, 'cache/filters')
C_A = 2.99792458e18          # A/s
RSUN = 6.957e10; PC = 3.0856775814913673e18; LSUN = 3.828e33; SIGMA = 5.670374419e-5; AU = 1.495978707e13
G = 6.67430e-8; MSUN = 1.98841e33
MAS = np.pi / 180 / 3600e3

TRDS = {'FUV': 'galex_fuv_001', 'NUV': 'galex_nuv_001', 'U': 'johnson_u_004', 'B': 'johnson_b_004', 'V': 'johnson_v_004',
        'Rc': 'cousins_r_004', 'Ic': 'cousins_i_004', 'J': '2mass_j_001', 'H': '2mass_h_001', 'Ks': '2mass_ks_001',
        'W1': 'wise_w1_001', 'W2': 'wise_w2_001', 'W3': 'wise_w3_001', 'W4': 'wise_w4_001',
        'u': 'sdss_u_005', 'g': 'sdss_g_005', 'r': 'sdss_r_005', 'i': 'sdss_i_005', 'z': 'sdss_z_005',
        'G': 'gaia_g_001', 'BP': 'gaia_gbp_001', 'RP': 'gaia_grp_001'}
UVOT = {'uvw2': 'swuw2_20041120v105.arf', 'uvm2': 'swum2_20041120v105.arf', 'uvw1': 'swuw1_20041120v106.arf',
        'uvot_u': 'swuuu_20041120v104.arf', 'uvot_b': 'swubb_20041120v104.arf', 'uvot_v': 'swuvv_20041120v104.arf'}
# Vega-system zero points as mean F_lambda [erg/s/cm2/A] (Cohen et al. 2003 for 2MASS; Jarrett et al. 2011 for WISE)
FLAM0 = {'J': 3.129e-10, 'H': 1.133e-10, 'Ks': 4.283e-11, 'W1': 8.1787e-12, 'W2': 2.4150e-12, 'W3': 6.5151e-14,
         'W4': 5.0901e-15}
_cache = {}


def filt(name):
    if name in _cache:
        return _cache[name]
    if name == 'TESS':
        rows = []
        for line in open(os.path.join(FILT, 'tess-response-function-v2.0.csv')):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            a, b = line.split(',')[:2]
            rows.append((float(a) * 10.0, float(b)))
        a = np.array(rows); w, t = a[:, 0], a[:, 1]
    elif name in UVOT:
        d = fits.open(os.path.join(FILT, UVOT[name]))[1].data
        w = 0.5 * (np.array(d['WAVE_MIN'], float) + np.array(d['WAVE_MAX'], float)); t = np.array(d['SPECRESP'], float)
        o = np.argsort(w); w, t = w[o], t[o]
    else:
        d = fits.open(os.path.join(FILT, TRDS[name] + '_syn.fits'))[1].data
        w, t = np.array(d['WAVELENGTH'], float), np.array(d['THROUGHPUT'], float)
    m = t > 1e-5 * t.max()
    i0, i1 = max(np.argmax(m) - 1, 0), min(len(m) - np.argmax(m[::-1]) + 1, len(m))
    _cache[name] = (w[i0:i1], np.clip(t[i0:i1], 0, None))
    return _cache[name]


def _integ(y, x):
    return np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))


def band_flam(w, f, name):
    """photon-weighted mean F_lambda through a band; the spectrum must cover the band"""
    fw, ft = filt(name)
    m = (w >= fw[0]) & (w <= fw[-1])
    ww = np.union1d(w[m], fw)
    ff = np.interp(ww, w, f); tt = np.interp(ww, fw, ft)
    return _integ(ff * tt * ww, ww) / _integ(tt * ww, ww)


def band_fnu(w, f, name):
    fw, ft = filt(name)
    m = (w >= fw[0]) & (w <= fw[-1])
    ww = np.union1d(w[m], fw)
    ff = np.interp(ww, w, f); tt = np.interp(ww, fw, ft)
    return _integ(ff * tt * ww, ww) / _integ(tt * C_A / ww, ww)


def abmag(w, f, name):
    return -2.5 * np.log10(band_fnu(w, f, name)) - 48.60


def pivot(name):
    fw, ft = filt(name)
    return np.sqrt(_integ(ft * fw, fw) / _integ(ft / fw, fw))


_vega = None


def vega():
    global _vega
    if _vega is None:
        d = fits.open(os.path.join(FILT, 'alpha_lyr_stis_011.fits'))[1].data
        _vega = (np.array(d['WAVELENGTH'], float), np.array(d['FLUX'], float))
    return _vega


def vegamag(w, f, name, vega_mag=None):
    """Vega-system magnitude.  2MASS/WISE use tabulated zero-point fluxes; optical bands use CALSPEC Vega with
    V(Vega)=0.03 and all colours 0 (Bessell & Murphy 2012 convention to ~0.01 mag)."""
    if name in FLAM0:
        return -2.5 * np.log10(band_flam(w, f, name) / FLAM0[name])
    vw, vf = vega()
    zp = band_flam(vw, vf, name)
    return -2.5 * np.log10(band_flam(w, f, name) / zp) + (0.03 if vega_mag is None else vega_mag)


def ccm89(w_A, rv=3.1):
    """A(lambda)/A(V): Cardelli, Clayton & Mathis (1989) with the O'Donnell (1994) optical coefficients."""
    x = 1e4 / np.asarray(w_A, float)
    a = np.zeros_like(x); b = np.zeros_like(x)
    m = x < 1.1
    a[m] = 0.574 * x[m] ** 1.61; b[m] = -0.527 * x[m] ** 1.61
    m = (x >= 1.1) & (x < 3.3)
    y = x[m] - 1.82
    a[m] = 1 + 0.104 * y - 0.609 * y ** 2 + 0.701 * y ** 3 + 1.137 * y ** 4 - 1.718 * y ** 5 - 0.827 * y ** 6 + 1.647 * y ** 7 - 0.505 * y ** 8
    b[m] = 1.952 * y + 2.908 * y ** 2 - 3.989 * y ** 3 - 7.985 * y ** 4 + 11.102 * y ** 5 + 5.491 * y ** 6 - 10.805 * y ** 7 + 3.347 * y ** 8
    m = (x >= 3.3) & (x < 8.0)
    xx = x[m]
    fa = np.where(xx > 5.9, -0.04473 * (xx - 5.9) ** 2 - 0.009779 * (xx - 5.9) ** 3, 0.0)
    fb = np.where(xx > 5.9, 0.2130 * (xx - 5.9) ** 2 + 0.1207 * (xx - 5.9) ** 3, 0.0)
    a[m] = 1.752 - 0.316 * xx - 0.104 / ((xx - 4.67) ** 2 + 0.341) + fa
    b[m] = -3.090 + 1.825 * xx + 1.206 / ((xx - 4.62) ** 2 + 0.263) + fb
    m = x >= 8.0
    xx = x[m] - 8.0
    a[m] = -1.073 - 0.628 * xx + 0.137 * xx ** 2 - 0.070 * xx ** 3
    b[m] = 13.670 + 4.257 * xx - 0.420 * xx ** 2 + 0.374 * xx ** 3
    return a + b / rv


def redden(w, f, ebv, rv=3.1):
    return f * 10 ** (-0.4 * ccm89(w, rv) * rv * ebv)


def planck(w_A, T):
    """B_lambda [erg/s/cm2/A/sr]"""
    w = np.asarray(w_A, float) * 1e-8
    x = 1.438776877 / (w * T)
    return 1.191042972e-5 / w ** 5 / np.expm1(np.clip(x, 1e-8, 700)) * 1e-8


# ----------------------------------------------------------------------------- PHOENIX (Husser et al. 2013)
_phx = {}


def phoenix(teff, feh, step=2.0):
    """surface F_lambda [erg/s/cm2/A] on a coarse vacuum-wavelength grid (boxcar-averaged), logg 4.5.
    Linear interpolation in Teff (100 K grid) and [Fe/H] (0.0, +0.5)."""
    def one(t, z):
        key = (t, z)
        if key not in _phx:
            d = os.path.join(HERE, 'cache/phoenix')
            w = fits.open(os.path.join(d, 'WAVE_PHOENIX-ACES-AGSS-COND-2011.fits'))[0].data.astype(float)
            zs = '-0.0' if z == 0.0 else '+0.5'
            f = fits.open(os.path.join(d, 'lte%05d-4.50%s.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits' % (t, zs)))[0].data.astype(float) * 1e-8
            edges = np.concatenate([np.arange(900, 12000, step), np.exp(np.arange(np.log(12000), np.log(54990), 0.002))])
            idx = np.searchsorted(w, edges)
            cs = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(w))])
            fb = (cs[idx[1:]] - cs[idx[:-1]]) / (w[idx[1:]] - w[idx[:-1]])
            _phx[key] = (0.5 * (edges[1:] + edges[:-1]), fb)
        return _phx[key]
    t0 = int(np.clip(np.floor(teff / 100.0) * 100, 5300, 5800)); t1 = t0 + 100
    wt = (teff - t0) / 100.0; wz = np.clip(feh / 0.5, 0, 1)
    w, f00 = one(t0, 0.0); _, f10 = one(t1, 0.0); _, f01 = one(t0, 0.5); _, f11 = one(t1, 0.5)
    return w, (1 - wz) * ((1 - wt) * f00 + wt * f10) + wz * ((1 - wt) * f01 + wt * f11)


# ----------------------------------------------------------------------------- white-dwarf spectra (Warwick grids)
def _read_grid(fn):
    with open(fn) as fh:
        txt = fh.read().split('\n')
    n = int(txt[0].split()[0])
    vals = []; i = 1
    while len(vals) < n:
        vals += [float(x) for x in txt[i].split()]; i += 1
    wave = np.array(vals[:n])
    models = {}
    while i < len(txt):
        line = txt[i]
        if 'Effective temperature' in line:
            p = line.replace('=', ' ').split()
            teff = float(p[2]); grav = float(p[4])
            vals = []; i += 1
            while len(vals) < n:
                vals += [float(x) for x in txt[i].split()]; i += 1
            models[teff] = np.array(vals[:n])
        else:
            i += 1
    return wave, models


_wdg = {}


def wd_spectrum(teff, logg, kind='DA'):
    """surface F_lambda [erg/s/cm2/A] = 4 pi H_nu c / lam^2, interpolated linearly in Teff and logg.
    kind: 'DA' (1D pure-H NLTE, Tremblay et al. 2011), 'DA3D' (3D pure-H, Tremblay et al. 2013/2015),
          'He' (1D pure-He, Cukanovaite et al. 2021).  Wavelength in A (air for 1D grids, vacuum for 3D)."""
    base = os.path.join(HERE, 'cache/wd/warwick')

    def grid(lg):
        key = (kind, lg)
        if key not in _wdg:
            if kind == 'DA':
                fn = os.path.join(base, 'grid_ir/grid_IR/%d_LyA_IR' % lg)
            elif kind == 'DA3D':
                fn = os.path.join(base, 'grid_3d/%d_3D' % lg)
            else:
                fn = os.path.join(base, 'he_grid/models/%d_300_ML125' % lg)
            _wdg[key] = _read_grid(fn)
        return _wdg[key]
    l0 = int(np.clip(np.floor(logg * 2) / 2 * 100, 700, 850)); l1 = l0 + 50
    out = []
    for lg in (l0, l1):
        w, mods = grid(lg)
        ts = np.array(sorted(mods))
        j = np.clip(np.searchsorted(ts, teff) - 1, 0, len(ts) - 2)
        a = (teff - ts[j]) / (ts[j + 1] - ts[j])
        hnu = np.exp((1 - a) * np.log(np.clip(mods[ts[j]], 1e-300, None)) + a * np.log(np.clip(mods[ts[j + 1]], 1e-300, None)))
        out.append((w, hnu))
    b = (logg * 100 - l0) / 50.0
    w = out[0][0]
    hnu = np.exp((1 - b) * np.log(out[0][1]) + b * np.log(np.interp(w, out[1][0], out[1][1])))
    flam = 4 * np.pi * hnu * C_A / w ** 2
    return w, flam


# ----------------------------------------------------------------------------- Montreal cooling tables
_mt = {}


def montreal(mass, atm='H'):
    """Bedard et al. (2020) sequences as tabulated on the Montreal site (Table_Mass_X.X): returns dict of arrays
    Teff, logg, age[yr], Mbol and synthetic absolute magnitudes for one mass (0.5, 0.6, 0.7, ...)."""
    key = (mass, atm)
    if key in _mt:
        return _mt[key]
    fn = os.path.join(HERE, 'cache/wd/tables/Table_Mass_%.1f' % mass)
    lines = open(fn).read().split('\n')
    blocks = [i for i, l in enumerate(lines) if 'grid' in l]
    i0 = blocks[0] if atm == 'H' else blocks[1]
    i1 = blocks[1] if atm == 'H' else len(lines)
    names = lines[i0 + 1].replace('log g', 'logg').split()
    # duplicate names (J H / g r i z appear twice: 2MASS+MKO, SDSS+PS1) -> make unique
    seen = {}; un = []
    for nme in names:
        seen[nme] = seen.get(nme, 0) + 1
        un.append(nme if seen[nme] == 1 else nme + '_%d' % seen[nme])
    rows = [l.split() for l in lines[i0 + 2:i1] if len(l.split()) == len(un)]
    a = np.array(rows, float)
    _mt[key] = {n: a[:, j] for j, n in enumerate(un)}
    return _mt[key]


def wd_cool(mass, teff, atm='H'):
    """logg, radius [Rsun], cooling age [yr], Mbol at (mass, teff): linear interpolation in mass between the
    0.1-Msun tables and in log Teff along each table."""
    m0 = np.clip(np.floor(mass * 10) / 10, 0.4, 1.1); m1 = m0 + 0.1
    res = []
    for m in (m0, m1):
        t = montreal(round(m, 1), atm)
        lt = np.log10(t['Teff'])
        res.append((np.interp(np.log10(teff), lt, t['logg']), np.interp(np.log10(teff), lt, np.log10(np.clip(t['Age'], 1.0, None))),
                    np.interp(np.log10(teff), lt, t['Mbol'])))
    a = (mass - m0) / 0.1
    logg = (1 - a) * res[0][0] + a * res[1][0]
    lage = (1 - a) * res[0][1] + a * res[1][1]
    mbol = (1 - a) * res[0][2] + a * res[1][2]
    rad = np.sqrt(G * mass * MSUN / 10 ** logg) / RSUN
    return logg, rad, 10 ** lage, mbol


def wd_tablemag(mass, teff, band, atm='H'):
    m0 = np.clip(np.floor(mass * 10) / 10, 0.4, 1.1); m1 = m0 + 0.1
    v = []
    for m in (m0, m1):
        t = montreal(round(m, 1), atm)
        v.append(np.interp(np.log10(teff), np.log10(t['Teff']), t[band]))
    a = (mass - m0) / 0.1
    return (1 - a) * v[0] + a * v[1]

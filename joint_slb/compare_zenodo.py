"""Compare saved NUTS results with Aryg's local reproduction archive.

Run with .venv-nuts/bin/python -m joint_slb.compare_zenodo.
Reads saved products only; does not execute archive code or refit either model.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from astropy.constants import R_sun, pc, h, c, k_B
from scipy.ndimage import gaussian_filter

from .wd import _bandpass, radius_solar, surface_photon_flux

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'zenodo/tic272090787-self-lensing-binary'
PRODUCTS = ARCHIVE / 'products/slb_paper'
OWN = ROOT / 'results/full_sample/candidate_272090787/joint_model'
OUT = OWN / 'zenodo_comparison'
BLUE, ORANGE, PURPLE = '#0072B2', '#D55E00', '#AA4499'


def read_json(path):
    return json.loads(path.read_text())


def summary(x, weights=None, quantiles=(.16, .5, .84)):
    x = np.asarray(x, dtype=float).ravel()
    if weights is None:
        lo, med, hi = np.quantile(x, quantiles)
    else:
        weights = np.asarray(weights, dtype=float).ravel()
        good = np.isfinite(x) & np.isfinite(weights) & (weights > 0)
        order = np.argsort(x[good])
        xs, ws = x[good][order], weights[good][order]
        cdf = (np.cumsum(ws) - .5 * ws) / ws.sum()
        lo, med, hi = np.interp(quantiles, cdf, xs)
    return dict(median=float(med), minus=float(med-lo), plus=float(hi-med))


def from_saved(s):
    if 'q16' in s:
        return dict(median=s['median'], minus=s['median']-s['q16'], plus=s['q84']-s['median'])
    return dict(median=s.get('median', s.get('value')), minus=s['minus'], plus=s['plus'])


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_archive():
    """Integrity against the supplied manifest, not validation of the science."""
    count = 0
    for line in (ARCHIVE / 'MANIFEST.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        digest, size, relative = line.split(maxsplit=2)
        path = ARCHIVE / relative
        if path.stat().st_size != int(size) or checksum(path) != digest:
            raise ValueError(f'Archive manifest mismatch: {relative}')
        count += 1
    return count


def contour(ax, x, y, weights, color):
    # Constant-area histogram; thresholds enclose 68% and 95% of smoothed mass.
    hist, xe, ye = np.histogram2d(
        x, y, bins=(120, 100), range=((5000, 12000), (9, 15.5)), weights=weights)
    density = gaussian_filter(hist.T, 1.2)
    ordered = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(ordered) / ordered.sum()
    levels = np.sort(np.interp([.68, .95], cumulative, ordered))
    xx, yy = (xe[:-1]+xe[1:])/2, (ye[:-1]+ye[1:])/2
    ax.contourf(xx, yy, density, levels=[levels[0], levels[1], density.max()*1.001],
                colors=[color, color], alpha=.12)
    ax.contour(xx, yy, density, levels=levels, colors=color,
               linewidths=[1.0, 1.6], linestyles=['--', '-'])


def parameter_figure(ours, other, w, derived, wd, joint, free):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), layout='constrained',
                             gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axes[0]
    contour(ax, ours['t2'], derived['rwd_solar']*1000, None, BLUE)
    contour(ax, other['teff'], other['rwd']*1000, w, ORANGE)
    for key, color, marker in [('DA', '#333333', 'o'), ('DB_He', PURPLE, 's')]:
        t, r = wd[key]['teff'], wd[key]['R']
        ax.errorbar(t['median'], r['median']*1000,
                    xerr=[[t['minus']], [t['plus']]],
                    yerr=[[r['minus']*1000], [r['plus']*1000]],
                    color=color, marker=marker, markersize=4, capsize=2, lw=1.1)
    ax.set(xlabel=r'$T_{\rm WD}$ (K)', ylabel=r'$R_{\rm WD}$ ($10^{-3}\,R_\odot$)',
           xlim=(5500, 10800), ylim=(10.6, 14.0), title='Temperature and radius')
    handles = [Line2D([], [], color=BLUE, label='Our joint fit (blackbody)'),
               Line2D([], [], color=ORANGE, label='Aryg joint C0 (DA)'),
               Line2D([], [], color='#333333', marker='o', label='Aryg atmosphere MC (DA)'),
               Line2D([], [], color=PURPLE, marker='s', label='Aryg atmosphere MC (He)')]
    ax.legend(handles=handles, loc='upper right', fontsize=8.3, frameon=False)
    ax = axes[1]
    rows = [(summary(derived['rwd_solar']), BLUE, 'Our joint fit'),
            (wd['DA']['R'], '#333333', 'Aryg DA'),
            (wd['DB_He']['R'], PURPLE, 'Aryg He'),
            (from_saved(joint['rwd']), ORANGE, 'Aryg joint C0'),
            (from_saved(free['R_WD_from_amplitude']), '#666666', 'Aryg pulse amplitude\n(no WD M–R relation)')]
    for y, (s, color, label) in enumerate(rows):
        ax.errorbar(s['median']*1000, y,
                    xerr=[[s['minus']*1000], [s['plus']*1000]],
                    fmt='o', color=color, capsize=3, markersize=4, lw=1.5)
    ax.axhline(3.5, color='.8', lw=.8)
    ax.set(yticks=range(len(rows)), yticklabels=[v[2] for v in rows],
           ylim=(4.65, -.6), xlim=(8.6, 17.1),
           xlabel=r'$R_{\rm WD}$ ($10^{-3}\,R_\odot$)', title='Radius constraints')
    for ax in axes:
        ax.tick_params(direction='in', top=True, right=True)
        ax.grid(alpha=.12)
    for extension in ['png', 'pdf']:
        fig.savefig(OUT / f'wd_temperature_radius_comparison.{extension}', dpi=220)
    plt.close(fig)


def blackbody_earth(wavelength_angstrom, temperature, radius, distance):
    """Unreddened f_lambda in erg s^-1 cm^-2 Angstrom^-1."""
    wavelength = np.asarray(wavelength_angstrom) * 1e-10
    exponent = h.value*c.value/(wavelength*k_B.value*np.asarray(temperature)[..., None])
    surface = 2*np.pi*h.value*c.value**2/wavelength**5/np.expm1(exponent)
    scale = (np.asarray(radius)*R_sun.value/(np.asarray(distance)*pc.value))**2
    return surface * scale[..., None] * 1e-7


def spectral_comparison(ours, derived, wd):
    paths = {name: PRODUCTS / f'star_wd/data/{name}' for name in (
        'primary_sed_composite_dereddened.csv', 'wd_spectrum_DA_earth_dereddened.csv',
        'wd_spectrum_DB_He_earth_dereddened.csv')}
    spectra = {name: np.loadtxt(path, delimiter=',') for name, path in paths.items()}
    primary, da, he = spectra.values()
    wave, response = _bandpass('TESS')

    def photons(spec):
        f = np.interp(wave*1e10, spec[:, 0], spec[:, 1])
        return float(np.trapezoid(f*1e7*wave/(h.value*c.value)*response, wave))

    f1_archive, fwd_da, fwd_he = [photons(s) for s in (primary, da, he)]
    distance = 1000/ours['parallax']
    f1 = surface_photon_flux(ours['t1']) * (ours['r1']*R_sun.value/(distance*pc.value))**2
    fwd = surface_photon_flux(ours['t2']) * (derived['rwd_solar']*R_sun.value/(distance*pc.value))**2
    med = {k: float(np.median(v)) for k, v in ours.items()}
    rm = radius_solar(med['m2'], med['t2'])
    dm = 1000/med['parallax']
    f1m = surface_photon_flux(med['t1'])*(med['r1']*R_sun.value/(dm*pc.value))**2
    fwm = surface_photon_flux(med['t2'])*(rm*R_sun.value/(dm*pc.value))**2
    result = dict(
        convention='Unreddened, same cached photon-counting TESS response. Spectra are model predictions; no UV eclipse measurements.',
        archive_primary_photons_s_m2=f1_archive, archive_DA_photons_s_m2=fwd_da,
        archive_He_photons_s_m2=fwd_he,
        own_at_parameter_medians_primary_photons_s_m2=float(f1m),
        own_at_parameter_medians_WD_photons_s_m2=float(fwm),
        primary_flux_ratio_own_to_archive_at_medians=float(f1m/f1_archive),
        WD_flux_ratio_own_to_DA_at_medians=float(fwm/fwd_da),
        own_primary_flux_ratio_posterior=summary(f1/f1_archive),
        own_WD_flux_ratio_posterior=summary(fwd/fwd_da))
    wav = np.geomspace(1300, 60000, 700)
    wd_draws = blackbody_earth(wav, ours['t2'], derived['rwd_solar'], distance)
    wd_lo, wd_med, wd_hi = np.quantile(wd_draws, [.16, .5, .84], axis=0)
    own_wd = blackbody_earth(wav, med['t2'], rm, dm)
    own_primary = blackbody_earth(wav, med['t1'], med['r1'], dm)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.6, 7.1), layout='constrained',
                             gridspec_kw={'height_ratios': [1.6, 1]})
    ax = axes[0]
    ax.loglog(primary[:, 0]/1e4, primary[:, 0]*primary[:, 1], color='.35', lw=.9,
              label='Primary: archive Gaia XP + extension')
    ax.loglog(wav/1e4, wav*own_primary, '--', color='.45', lw=1.2, label='Primary: our blackbody')
    ax.fill_between(wav/1e4, wav*wd_lo, wav*wd_hi, color=BLUE, alpha=.15)
    ax.loglog(wav/1e4, wav*own_wd, color=BLUE, label='WD: our blackbody, 7932 K')
    for spectrum, color, label in [(da, ORANGE, 'WD: Aryg DA, 8028 K'),
                                    (he, PURPLE, 'WD: Aryg He, 8264 K')]:
        ax.loglog(spectrum[:, 0]/1e4, spectrum[:, 0]*spectrum[:, 1], color=color, lw=1.1, label=label)
    ax.set(ylabel=r'$\lambda f_\lambda$ (erg s$^{-1}$ cm$^{-2}$)',
           ylim=(2e-15, 2.7e-9), title='Unreddened spectra')
    ax.legend(fontsize=8.2, frameon=False, loc='lower right')
    ax = axes[1]
    ax.loglog(wav/1e4, 100*own_wd/(own_wd+own_primary), color=BLUE)
    for spectrum, color in [(da, ORANGE), (he, PURPLE)]:
        f1 = np.interp(spectrum[:, 0], primary[:, 0], primary[:, 1])
        ax.loglog(spectrum[:, 0]/1e4, 100*spectrum[:, 1]/(f1+spectrum[:, 1]), color=color, lw=1.1)
    ax.set(xlabel=r'Wavelength ($\mu$m)', ylabel='Intrinsic WD flux fraction (%)',
           xlim=(.13, 6), ylim=(.008, 100), title='Model predictions')
    ax.set_xticks([.2, .3, .5, 1, 2, 5], labels=['0.2', '0.3', '0.5', '1', '2', '5'])
    for ax in axes:
        ax.axvspan(.6, 1, color='#E3BD67', alpha=.14, zorder=-1)
        ax.tick_params(which='both', direction='in', top=True, right=True)
    axes[0].text(.78, 1.6e-9, 'TESS', ha='center', fontsize=9)
    for extension in ['png', 'pdf']:
        fig.savefig(OUT / f'wd_spectral_comparison.{extension}', dpi=220)
    plt.close(fig)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    verified = verify_archive()
    analysis = read_json(OWN / 'nuts_gpu_analysis/analysis.json')
    wd = read_json(PRODUCTS / 'star_wd/data/wd.json')
    results = read_json(PRODUCTS / 'joint_v4/v02_results.json')
    cfg = results['configs']['C_broad']
    joint, free = cfg['item6']['C0_no_gaia'], cfg['item4']['free']
    with np.load(OWN / 'nuts_gpu_samples.npz', allow_pickle=False) as f:
        ours = {k: f[k].ravel() for k in ['m1', 'r1', 't1', 'm2', 't2', 'parallax', 'third_light']}
    with np.load(OWN / 'nuts_gpu_analysis/derived_samples.npz', allow_pickle=False) as f:
        derived = {k: f[k].ravel() for k in f.files}
    with np.load(PRODUCTS / 'joint_v4/v02_samples_C_broad.npz', allow_pickle=False) as f:
        other = {k: f['C0_'+k] for k in ['teff', 'rwd', 'M2']}
        w = f['C0_w']
    checks = {}
    for key in other:
        recalculated = summary(other[key], w, quantiles=(.15865, .5, .84135))
        saved = from_saved(joint[key])
        # Archive samples are float32 (v02_solve.py:373); the JSON used float64.
        tolerance = 2*np.finfo(np.float32).eps*abs(saved['median'])
        np.testing.assert_allclose(list(recalculated.values()), list(saved.values()), rtol=0, atol=tolerance)
        checks['archive_C0_'+key] = True
    np.testing.assert_allclose(radius_solar(ours['m2'], ours['t2']), derived['rwd_solar'], rtol=1e-9)
    for key in ['m1', 'r1', 't1', 'm2', 't2', 'rwd_solar']:
        vals = ours[key] if key in ours else derived[key]
        np.testing.assert_allclose(list(summary(vals).values()), list(from_saved(analysis['parameters'][key]).values()), rtol=1e-9)
    checks['own_saved_marginals_and_radius_model'] = True
    table = []

    def add(solution, quantity, unit, s, note):
        table.append(dict(solution=solution, quantity=quantity, unit=unit, **from_saved(s), note=note))

    for key, quantity, unit in [('m2', 'M_WD', 'Msun'), ('t2', 'T_WD', 'K'),
                                ('rwd_solar', 'R_WD', 'Rsun'), ('m1', 'M_primary', 'Msun'),
                                ('r1', 'R_primary', 'Rsun'), ('t1', 'T_primary', 'K'),
                                ('period', 'period', 'd'), ('K_kms', 'K_primary', 'km/s'),
                                ('secondary_full_depth_ppm', 'occultation_depth_diluted', 'ppm')]:
        add('our_joint', quantity, unit, analysis['parameters'][key], '16/50/84 percentiles; statistical conditional posterior')
    add('our_joint', 'occultation_depth_intrinsic', 'ppm',
        summary(1e6*derived['f_tess']/(1+derived['f_tess'])), 'Residual third light removed for comparison with archive dilution-corrected depth')
    for solution in ['DA', 'DB_He']:
        for key, quantity, unit in [('m2', 'M_WD', 'Msun'), ('teff', 'T_WD', 'K'), ('R', 'R_WD', 'Rsun')]:
            add('Aryg_atmosphere_'+solution, quantity, unit, wd[solution][key],
                '15.87/50/84.13 percentiles; M_WD input N(0.615,0.021); conservative occultation errors')
    for key, quantity, unit in [('M2', 'M_WD', 'Msun'), ('teff', 'T_WD', 'K'), ('rwd', 'R_WD', 'Rsun'),
                                ('M1', 'M_primary', 'Msun'), ('R1', 'R_primary', 'Rsun'),
                                ('P', 'period', 'd'), ('K1', 'K_primary', 'km/s')]:
        add('Aryg_joint_C0', quantity, unit, joint[key], 'Weighted 15.865/50/84.135 percentiles; C_broad; no Gaia orbital elements')
    add('Aryg_atmosphere_input', 'occultation_depth_intrinsic', 'ppm',
        dict(median=wd['inputs']['delta_ppm'][0], plus=wd['inputs']['delta_ppm_plus_minus'][0],
             minus=wd['inputs']['delta_ppm_plus_minus'][1]), 'Rounded conservative adopted value supplied to WD atmosphere MC')
    add('Aryg_free_radius', 'R_WD', 'Rsun', free['R_WD_from_amplitude'],
        'GR lens mass=dynamical mass; no WD M-R constraint; retains primary M/R priors; conditional on R^2>0')
    with (OUT / 'comparison.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    parameter_figure(ours, other, w, derived, wd, joint, free)
    spectral = spectral_comparison(ours, derived, wd)
    da = wd['DA']
    own_med = {k: float(np.median(v)) for k, v in ours.items()}
    mr = dict(
        own_radius_at_Aryg_M_T=radius_solar(.615, da['teff']['median']),
        own_radius_at_own_M_Aryg_T=radius_solar(own_med['m2'], da['teff']['median']),
        archive_DA_radius=da['R']['median'],
        own_corr_Mwd_Rwd=float(np.corrcoef(ours['m2'], derived['rwd_solar'])[0, 1]))
    inputs = [OWN / 'nuts_gpu_samples.npz', OWN / 'nuts_gpu_analysis/derived_samples.npz',
              OWN / 'nuts_gpu_analysis/analysis.json', OWN / 'input_manifest.json',
              PRODUCTS / 'star_wd/data/wd.json', PRODUCTS / 'joint_v4/v02_results.json',
              PRODUCTS / 'joint_v4/v02_samples_C_broad.npz', ARCHIVE / 'MANIFEST.txt',
              Path(__file__), ROOT / 'joint_slb/wd.py']
    comparison = dict(archive_version='1.0, prepared 2026-11-24 (README; not an independently verified upload date)',
        archive_doi='10.5281/zenodo.24505735', archive_files_matching_manifest=verified,
        checks=checks, rows=table, radius_crosscheck=mr, spectral_crosscheck=spectral,
        archive_free_radius={k: free[k] for k in ['R_WD_from_amplitude', 'R_WD_95_upper', 'P_rw2_le_0', 'finite_disc_sigma']},
        input_sha256={str(p.relative_to(ROOT)): checksum(p) for p in inputs},
        notes=['Shared TESS observations and shared WD cooling models: do not interpret errors as independent.',
               'DA atmosphere MC and C0 joint posterior are separate products; do not mix their errors.',
               'Fine WD radius precision is conditional on a cooling-track mass-radius relation in both main fits.',
               'Contours enclose 68% and 95% of smoothed 2D histogram mass; error bars show marginal intervals.',
               'The archive SED figure contains predicted UV eclipse depths, not UV eclipse detections.',
               'No new fit; archive analysis scripts were inspected but not executed.'])
    (OUT / 'comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
    print(json.dumps(dict(output=str(OUT), archive_files_verified=verified, checks=checks,
                          radius_crosscheck=mr, spectral_crosscheck=spectral), indent=2))


if __name__ == '__main__':
    main()

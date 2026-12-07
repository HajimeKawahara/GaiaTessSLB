"""Replot the saved joint fit with primary pulse/dip components at median parameters.

Run with ``python -m joint_slb.plot_pulsedip``. Uses the existing posterior bands
and baseline treatment from analyze_nuts; does not refit or overwrite joint_fit.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_solve

from . import model
from .analyze_nuts import conjunction
from .data import BASE, load_data
from .fit import KEYS


def primary_components(time, p, exposure=10 / 1440, oversample=31, nrad=48):
    """Additive fractional lensing and geometric-transit signals around primary.

    This splits the two primary terms of model.light_curve, with identical
    apparent positions, limb darkening, WD radius, dilution and integration.
    The negative term is the WD crossing the luminous star, not the secondary
    occultation of the WD. Both components have zero out-of-event baseline.
    """
    time = np.asarray(time, dtype=float)
    exposure = np.broadcast_to(exposure, time.shape)
    q, weights = model.quadrature(oversample)
    times = time[..., None] + exposure[..., None] * (q - .5)
    derived = model.derived(p)
    primary, wd = model.apparent_positions(times, p, derived)
    separation = primary - wd
    if not np.all(separation[..., 2] > 0):
        raise ValueError('Component decomposition requires the WD in front of the primary.')
    stellar_radius_au = p['r1'] * model.RSUN_AU
    impact = np.linalg.norm(separation[..., :2], axis=-1) / stellar_radius_au
    einstein_ratio = np.sqrt(
        4 * model.GM * p['m2'] * separation[..., 2] / model.C_AUDAY**2
    ) / stellar_radius_au
    radius_ratio = derived['rwd_solar'] / p['r1']
    root_q1 = np.sqrt(p['q1'])
    u1, u2 = 2 * root_q1 * p['q2'], root_q1 * (1 - 2 * p['q2'])
    dilution = (1 + derived['f_tess']) * (1 + p['third_light'])
    pulse = 2 * model.blocked_flux(impact, einstein_ratio, u1, u2, nrad) / dilution
    dip = -model.blocked_flux(impact, radius_ratio, u1, u2, nrad) / dilution
    pulse, dip = (np.sum(weights * component, axis=-1) for component in (pulse, dip))
    total = model.light_curve(time, p, exposure, oversample, nrad) - 1
    if not np.allclose(pulse + dip, total, atol=2e-12, rtol=0):
        raise RuntimeError('Pulse + dip does not reproduce the original median-parameter model.')
    if np.any(pulse < 0) or np.any(dip > 0):
        raise RuntimeError('Unexpected sign in the primary flux components.')
    return pulse, dip, total


def corrected_events(data, p, primary_center, secondary_center):
    """Use exactly the dense conditional-baseline calculation in analyze_nuts."""
    events = []
    for event in data['phot']:
        time = event['time']
        x = time - event['center']
        physical = model.light_curve(time, p, event['exposure'])
        design = physical[:, None] * np.column_stack([np.ones(len(time)), x, x*x])
        red = np.exp(2*p['log_red_amp']) * np.exp(
            -np.abs(time[:, None] - time[None, :]) / np.exp(p['log_red_tau'])
        )
        variance = event['error']**2 + np.exp(2*p['log_phot_jitter'])
        covariance = np.diag(variance) + red + .02**2 * design @ design.T
        residual = 1 + event['flux'] - physical
        alpha = cho_solve((np.linalg.cholesky(covariance), True), residual)
        baseline = design @ (.02**2 * design.T @ alpha)
        center = primary_center if event['kind'] == 'primary' else secondary_center
        events.append(dict(
            kind=event['kind'], sector=event['sector'], cycle=event['cycle'],
            dt=time - (center + event['cycle']*p['period']),
            corrected=event['flux'] - baseline, model=physical - 1,
            variance=variance,
        ))
    return events


def draw_figure(events, bands, rv, p, primary_center, pulse_ppm, dip_ppm):
    """Keep joint_fit's panels and components, without the overall heading."""
    grid = bands['dt_days']
    fb, rb = bands['phot_quantiles_ppm'], bands['rv_quantiles_kms']
    rv_phase = bands['rv_phase']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 170, 'figure.facecolor': 'white'})
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout='constrained',
                             gridspec_kw={'height_ratios': [2, 1]})
    for col, kind in enumerate(['primary', 'secondary']):
        selected = [e for e in events if e['kind'] == kind]
        x = np.concatenate([e['dt'] for e in selected])
        y = np.concatenate([e['corrected'] for e in selected]) * 1e6
        residual = np.concatenate([e['corrected'] - e['model'] for e in selected]) * 1e6
        variance = np.concatenate([e['variance'] for e in selected])
        ax = axes[0, col]
        ax.scatter(x, y, s=3, c='#64748b', alpha=.2, rasterized=True)
        offset = col * len(grid)
        b = fb[:, offset:offset + len(grid)]
        ax.fill_between(grid, b[0], b[4], color='#0891b2', alpha=.15)
        ax.fill_between(grid, b[1], b[3], color='#0891b2', alpha=.35)
        ax.plot(grid, b[2], color='#075985', lw=1.8)
        if col == 0:
            # The thick total curve is the existing pointwise posterior median;
            # these thin components are evaluated at componentwise parameter medians.
            ax.plot(grid, pulse_ppm, color='#d97706', lw=.85, zorder=4,
                    label='Pulse (lensing)')
            ax.plot(grid, dip_ppm, color='#be185d', lw=.85, zorder=4,
                    label='Dip (WD transit)')
            ax.legend(loc='upper left', frameon=False, fontsize=8,
                      title='Median-parameter components', title_fontsize=8)
        edges = np.arange(-.32, .321, 20/1440)
        bx, by, br = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (x >= lo) & (x < hi)
            if mask.any():
                weights = 1 / variance[mask]
                bx.append(np.average(x[mask], weights=weights))
                by.append(np.average(y[mask], weights=weights))
                br.append(np.average(residual[mask], weights=weights))
        ax.scatter(bx, by, s=15, c='#0f172a', zorder=5)
        ax.set(title='Primary lensing pulse' if col == 0 else 'Secondary occultation',
               ylabel='Flux (ppm)', xlim=(-.32, .32))
        axes[1, col].scatter(x, residual, s=3, c='#64748b', alpha=.2, rasterized=True)
        axes[1, col].scatter(bx, br, s=15, c='#0f172a')
        axes[1, col].axhline(0, color='#0891b2', lw=1)
        axes[1, col].set(xlim=(-.32, .32), xlabel='Days from fitted conjunction',
                         ylabel='Residual (ppm)')
    phase = ((rv['time'] - primary_center) / p['period']) % 1
    rv_residual = rv['velocity'] - model.radial_velocity(rv['time'], p)
    rv_variance = rv['error']**2 + np.exp(2*p['log_rv_jitter'])
    ax = axes[0, 2]
    ax.fill_between(rv_phase, rb[0], rb[4], color='#0891b2', alpha=.15)
    ax.fill_between(rv_phase, rb[1], rb[3], color='#0891b2', alpha=.35)
    ax.plot(rv_phase, rb[2], color='#075985')
    ax.errorbar(phase, rv['velocity'], yerr=rv['error'], fmt='.', color='#0f172a', ms=5)
    ax.set(title='Shared RV orbit', ylabel='RV (km/s)')
    axes[1, 2].errorbar(phase, rv_residual, yerr=np.sqrt(rv_variance), fmt='.',
                        color='#0f172a', ms=5)
    axes[1, 2].axhline(0, color='#0891b2')
    axes[1, 2].set(xlabel='Orbital phase', ylabel='Residual (km/s)')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path, default=BASE/'joint_model/nuts_gpu')
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    out = prefix.parent / (prefix.name + '_analysis')
    sample_path = Path(str(prefix) + '_samples.npz')
    stored = json.loads(Path(str(prefix) + '_summary.json').read_text())
    with np.load(sample_path) as samples:
        p50 = {key: float(np.median(samples[key])) for key in KEYS}
    analysis = json.loads((out/'analysis.json').read_text())
    for key in KEYS:
        if not np.isclose(p50[key], analysis['parameters'][key]['median'], atol=1e-10, rtol=0):
            raise ValueError(f'Posterior no longer matches the saved analysis: {key}')
    with np.load(out/'model_bands.npz') as archive:
        bands = {key: archive[key].copy() for key in archive.files}
    data = load_data(include_other=stored['include_other'], write_manifest=False)
    primary_center, secondary_center = conjunction(p50, 0.), conjunction(p50, .5)
    events = corrected_events(data, p50, primary_center, secondary_center)
    # The reconstructed data/residuals must match the original figure's audit.
    with (out/'event_diagnostics.csv').open() as stream:
        original_events = {(int(e['sector']), e['kind'], int(e['cycle'])): e
                           for e in csv.DictReader(stream)}
    if len(events) != len(original_events):
        raise ValueError('Event selection no longer matches the original analysis.')
    for event in events:
        original = original_events[event['sector'], event['kind'], event['cycle']]
        rms = 1e6 * np.sqrt(np.mean((event['corrected'] - event['model'])**2))
        if not np.isclose(rms, float(original['rms_after_baseline_ppm']), atol=1e-6, rtol=0):
            raise ValueError('Baseline-corrected data differ from the original joint_fit.')
    pulse, dip, total = primary_components(primary_center + bands['dt_days'], p50)
    fig = draw_figure(events, bands, data['rv'], p50, primary_center, 1e6*pulse, 1e6*dip)
    figure_path = out/'joint_fit_pulsedip.png'
    fig.savefig(figure_path, bbox_inches='tight')
    plt.close(fig)
    np.savetxt(out/'joint_fit_pulsedip_components.csv',
               np.column_stack([bands['dt_days'], pulse*1e6, dip*1e6, total*1e6]),
               delimiter=',', comments='',
               header='dt_days,pulse_ppm,dip_ppm,total_at_median_parameters_ppm')
    report = {
        'figure': str(figure_path), 'parameters': p50,
        'component_definition': 'Additive lensing amplification and negative WD transit, relative to the diluted out-of-event flux.',
        'representative': 'Componentwise posterior medians, with 10-minute exposure integration; the original thick total curve remains the pointwise posterior median.',
        'pulse_peak_ppm': float(pulse.max()*1e6), 'dip_minimum_ppm': float(dip.min()*1e6),
        'sum_check_max_error_ppm': float(np.max(np.abs(pulse + dip - total))*1e6),
        'baseline_check': 'Each event RMS agrees with the original analysis within 1e-6 ppm.',
        'samples_sha256': hashlib.sha256(sample_path.read_bytes()).hexdigest(),
        'bands_sha256': hashlib.sha256((out/'model_bands.npz').read_bytes()).hexdigest(),
        'reproduce': 'python -m joint_slb.plot_pulsedip',
    }
    (out/'joint_fit_pulsedip.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in
                     ('figure', 'pulse_peak_ppm', 'dip_minimum_ppm', 'sum_check_max_error_ppm')}, indent=2))


if __name__ == '__main__':
    main()

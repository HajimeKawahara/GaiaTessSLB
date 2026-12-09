"""Summarize the frozen joint posteriors for both blocks of manuscript Figure 2.

Use the same 512 chain-balanced draws and display reference frame as the earlier
figures. No likelihood, sampling, baseline subtraction, or data selection changes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.figures.slb6_secondary import sha, save

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/figure2_pointwise_medians_20261209'
STEMS = {'slb6': 'tic382044802_joint_fit_orbit_inset',
         'slb5': 'tic272090787_joint_fit_pulsedip_epochs'}
LEVELS = [.025, .16, .5, .84, .975]


def read_arrays(path):
    with np.load(path) as archive:
        return {key: archive[key].copy() for key in archive.files}


def prepare(target, out):
    import jax
    import jax.numpy as jnp
    from slb5_epochs.analyze import batch
    from scripts.common.source_layout import verify_sources
    from scripts.figures.slb5_manuscript import phase_bins

    if target == 'slb6':
        from slc6 import secondary as model, model as orbit
        run = ROOT / 'results/runs/slb6_secondary_DA_v4_20261208'
        base = sky_base = run / 'figure2'
        seed = 382044807
        data = model.load_data()
        like = model.Likelihood(data, 'DA', 15)
        positions = orbit.positions
        radial_velocity = orbit.radial_velocity
    else:
        from slb5_epochs import model
        from slb5_epochs.data import load_data
        from slb5_epochs.likelihood import Likelihood
        run = ROOT / 'results/full_sample/candidate_272090787/epoch_refit_20261208/full_DA'
        base = ROOT / 'results/doc_slb6_slb5_20261208'
        sky_base = ROOT / 'results/doc_slb6_slb5_orbit_inset_20261208'
        seed = 272090791
        data = load_data(full=True, write=False)
        like = Likelihood(data, 'DA')
        positions = model.positions
        radial_velocity = model.radial_velocity
    stem = STEMS[target]
    previous = json.loads((sky_base / (stem + '.json')).read_text())
    summary = json.loads((run / 'nuts_gpu_summary.json').read_text())
    assert summary['status'] == 'complete' and summary['diagnostics']['passes_scoped_thresholds']
    verify_sources(summary['source_sha256'])
    assert sha(run / 'nuts_gpu_samples.npz') == previous['samples_sha256']
    manifest = run / 'input_manifest.json' if target == 'slb6' else run.parent / 'full_input_manifest.json'
    assert sha(manifest) == summary['input_manifest_sha256']
    assert data['manifest'] == json.loads(manifest.read_text())
    assert sha(base / (stem + '_display.npz')) == previous['original_display_sha256']
    d = read_arrays(base / (stem + '_display.npz'))
    s = read_arrays(sky_base / (stem + '_sky_display.npz'))
    p = previous['representative']
    centers = previous['conjunction_btjd']
    rng = np.random.default_rng(seed)
    with np.load(run / 'nuts_gpu_samples.npz') as archive:
        shape = archive['m2'].shape
        assert shape[0] == 4
        chosen = np.concatenate([i * shape[1] + rng.choice(shape[1], 128, replace=False)
                                 for i in range(4)])
        draws = {key: archive[key].ravel()[chosen] for key in like.transform.keys}

    # Reuse one compiled shape across display grids and all actual exposure times.
    phot = jax.jit(jax.vmap(lambda q, t, ex: jnp.stack(
        model.light_curve(t, q, ex, 15, 40, 'DA', True)) * 1e6,
        in_axes=(0, None, None)))

    def phot_summary(times, exposures):
        bands, components = [], []
        times = np.asarray(times)
        exposures = np.broadcast_to(exposures, times.shape)
        for start in range(0, len(times), 256):
            count = min(256, len(times) - start)
            t = np.pad(times[start:start + count], (0, 256 - count), mode='edge')
            ex = np.pad(exposures[start:start + count], (0, 256 - count), mode='edge')
            curves = np.concatenate([np.asarray(phot(
                {k: v[i:i + 16] for k, v in draws.items()}, t, ex))[..., :count]
                for i in range(0, len(chosen), 16)])
            assert np.isfinite(curves).all()
            bands.append(np.quantile(curves.sum(axis=1), LEVELS, axis=0))
            components.append(np.median(curves, axis=0))
        return np.concatenate(bands, axis=1), np.concatenate(components, axis=1)

    checks = {}
    for kind in ('primary', 'secondary'):
        bands, components = phot_summary(centers[kind] + d[kind + '_grid'], 10 / 1440)
        np.testing.assert_allclose(bands, d[kind + '_bands'], atol=2e-7, rtol=0)
        d[kind + '_curve'] = bands[2]
        d[kind + '_components'] = components
        # A median of sums is generally not a sum of medians.
        checks[kind + '_component_median_sum_difference_ppm'] = float(
            np.max(abs(components.sum(axis=0) - bands[2])))
        events = [event for event in data['phot'] if event['kind'] == kind]
        times = np.concatenate([event['time'] for event in events])
        exposures = np.concatenate([np.broadcast_to(event['exposure'], event['time'].shape)
                                   for event in events])
        print(target, kind, 'observation predictions:', len(times), flush=True)
        obs_bands, _ = phot_summary(times, exposures)
        points = d[kind + '_points']
        np.testing.assert_allclose(points[:, 0],
            (times - centers[kind] + .5 * p['period']) % p['period'] - .5 * p['period'],
            atol=1e-10, rtol=0)
        d[kind + '_observation_time'] = times
        d[kind + '_observation_median'] = obs_bands[2]
        points[:, 2] = points[:, 1] - obs_bands[2]
        d[kind + '_bins'] = phase_bins(*[points[:, j] for j in range(4)])
        checks[kind + '_observations'] = len(times)

    # These cached quantiles include the conditional linear astrometric draws.
    d['astrometry'][:, 2] = d['astrometry_bands'][2]
    d['rv_curve'] = d['rv_bands'][2]
    rv = data['rv']
    rv_predictions = batch(lambda q: radial_velocity(rv['time'], q), draws, 64)
    d['rv_observation_time'] = rv['time']
    d['rv_observation_median'] = np.median(rv_predictions, axis=0)
    d['rv_points'][:, 2] = d['rv_points'][:, 1] - d['rv_observation_median']

    # Reproduce the sign draws used for the existing AL posterior intervals.
    probability = batch(lambda q: jax.nn.softmax(like.astrometry_loglikes(q))[1], draws, 64)
    signed = {**draws, 'cosi': draws['cosi'] * np.where(rng.random(len(chosen)) < probability, -1., 1.)}

    def sky(q, time):
        derived = model.derived(q, 'DA')
        one, two = positions(time, q, derived)
        return (((1 - derived['beta_g']) * one + derived['beta_g'] * two)
                * q['parallax'])[..., jnp.array([1, 0])]

    phase = s['phase']
    s['sky'] = np.median(batch(lambda q: sky(q, centers['primary'] + phase * p['period']), signed, 64), axis=0)
    ast = data['ast']
    ccd_sky = batch(lambda q: sky(q, ast['time']), signed, 64)
    theta = np.deg2rad(ast['theta_deg'])
    vectors = np.column_stack([np.sin(theta), np.cos(theta)])
    projected = np.sum(ccd_sky * vectors, axis=2)
    direct = batch(lambda q: model.photocentre_al(ast['time'], theta, q, 'DA'), signed, 64)
    np.testing.assert_allclose(projected, direct, atol=1e-12, rtol=0)
    projection_differences = []
    for i, (time, observed, prediction, error) in enumerate(d['astrometry']):
        selected = ast['transit_index'] == i
        weights = 1 / (ast['error'][selected]**2 + np.exp(2 * p['log_astrom_white']))
        weights /= weights.sum()
        v = weights @ vectors[selected]
        r = np.median(np.einsum('t,ntc->nc', weights, ccd_sky[:, selected]), axis=0)
        residual = observed - prediction
        # Display the AL-panel residual along the scan, anchored to the separately
        # summarized median sky position. This is a residual diagram, not a
        # single orbit whose projection must equal the marginalized AL median.
        anchor = r + residual * v / (v @ v)
        sigma = error * v / (v @ v)
        s['constraints'][i] = [time, *r, *v, *anchor, *(v / np.linalg.norm(v)), residual, error, *sigma]
        projection_differences.append(float(r @ v - np.median(projected[:, selected] @ weights)))
    c = s['constraints']
    np.testing.assert_allclose(np.sum((c[:, 5:7] - c[:, 1:3]) * c[:, 3:5], axis=1),
                               d['astrometry'][:, 1] - d['astrometry'][:, 2], atol=1e-12, rtol=0)
    assert len(c) == (77 if target == 'slb6' else 74)
    checks.update(all_transits_retained=len(c), draw_projection_max_error_mas=float(np.max(abs(projected - direct))),
        median_projection_noncommutation_max_mas=max(abs(np.array(projection_differences))),
        sky_endpoint_difference_mas=float(np.max(abs(s['sky'][0] - s['sky'][-1]))))
    # The plotted endpoint spans the fixed reference period; posterior periods
    # differ, so coordinatewise medians need not form an exactly closed orbit.
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / (stem + '_display.npz'), **d)
    np.savez_compressed(out / (stem + '_sky_display.npz'), **s)
    for suffix, values, header in [
        ('_sky.csv', np.column_stack([phase, s['sky']]), 'phase_from_primary,photocentre_east_mas,photocentre_north_mas'),
        ('_sky_constraints.csv', c, 'time_btjd,model_east_mas,model_north_mas,weighted_scan_east,weighted_scan_north,locus_anchor_east_mas,locus_anchor_north_mas,al_unit_east,al_unit_north,al_residual_mas,al_error_mas,error_vector_east_mas,error_vector_north_mas')]:
        np.savetxt(out / (stem + suffix), values, delimiter=',', header=header, comments='')
    receipt = dict(target=target, central_statistic='Pointwise posterior predictive median',
        posterior_draws=512, draws_per_chain=128, seed=seed, selected_flat_indices=chosen,
        run=str(run.relative_to(ROOT)), samples_sha256=previous['samples_sha256'],
        input_manifest_sha256=summary['input_manifest_sha256'], fit_source_sha256=summary['source_sha256'],
        previous_figure_receipt=str((sky_base / (stem + '.json')).relative_to(ROOT)),
        previous_figure_receipt_sha256=sha(sky_base / (stem + '.json')),
        preparation_source_sha256=sha(__file__), checks=checks,
        display_reference='Earlier baseline subtraction, QLP signal scale, phase reference, transit weights and error bars retained. Photometric and RV residuals subtract predictive medians evaluated at actual observation times and exposure durations. AL medians and intervals include conditional linear nuisance uncertainty in the fixed display frame.',
        components='Each thin component curve is its own median; the thick curve is the median of the total prediction.',
        sky_inset=dict(construction='Coordinatewise medians of the photocentre at each time, with both inclination signs sampled from their posterior probabilities. Each AL-panel residual is displayed along its scan about the independently summarized median sky position. These summaries need not describe one Keplerian orbit; projection and marginal medians do not commute.',
                       geometry_checks=checks),
        cached_inputs_sha256={suffix: sha(out / (stem + suffix)) for suffix in ('_display.npz', '_sky_display.npz')})
    save(out / (stem + '.json'), receipt)
    print('PREPARED', target, checks, flush=True)


def plot(target, out):
    if target == 'slb6':
        from scripts.figures import slb6_secondary as figure
    else:
        from scripts.figures import slb5_orbit_inset as figure
        figure.BASE = out
    figure.OUT = out
    figure.plot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=tuple(STEMS))
    parser.add_argument('--outdir', type=Path)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    out = args.outdir or OUT / args.target
    if not args.plot_only:
        prepare(args.target, out)
    plot(args.target, out)


if __name__ == '__main__':
    main()

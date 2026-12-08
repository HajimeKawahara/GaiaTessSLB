"""Repeat the TIC 272090787 / Kawahara et al. (2018) per-pulse centroid test.

Use the same Fitter, image windows, per-pixel weights, and injection procedure.
The target-specific duration and injection amplitude come from the pulse search.
No sector stacking or common-position/common-amplitude image fit is performed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scripts.common.archive import ROOT
from scripts.pixels.inspect_prf_centroids import Fitter, windows, difference, sky_matrix
from scripts.pixels.inspect_382044802_pixels import (
    BASE, OUT as SECTOR_OUT, PERIOD, EPOCH, DURATION, INJECTION_PPM,
    NMOCK, PAPER, get_prf, dump,
)
from scripts.common.pulse_search import template

OUT = BASE/'prf_centroids_per_event'


def run_sector(sector):
    previous = json.loads((SECTOR_OUT/f's{sector:04d}.json').read_text())
    if not previous['event_count']:
        return []
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    path = ROOT/previous['cutout_path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == previous['cutout_sha256']
    with fits.open(path) as hdus:
        data = hdus[1].data
        good = (data['QUALITY'] == 0) & np.isfinite(data['TIME'])
        good &= np.all(np.isfinite(data['FLUX']), axis=(1, 2))
        good &= np.all(np.isfinite(data['FLUX_ERR']) & (data['FLUX_ERR'] > 0), axis=(1, 2))
        time = data['TIME'][good].astype(float)
        cube = data['FLUX'][good].astype(float)
        noise = np.median(data['FLUX_ERR'][good], axis=0).astype(float)
        wcs = WCS(hdus[2].header)
    xy = np.asarray(previous['catalogue_pixel'])
    yy, xx = np.indices((9, 9))
    cube -= np.median(cube[:, np.hypot(xx-xy[0], yy-xy[1]) > 3.5], axis=1)[:, None, None]
    phase = (time-EPOCH+PERIOD/2) % PERIOD-PERIOD/2
    reference = cube[abs(phase) > DURATION].mean(axis=0)
    prf, refs, _ = get_prf(previous['camera'], previous['ccd'], sector,
                           previous['detector_column'], previous['detector_row'])
    fitter = Fitter(prf, noise)
    ref = fitter.fit(reference, xy)
    assert ref['success'] and not ref['boundary']
    assert np.max(abs(ref['xy']-previous['reference_pixel'])) < 1e-5
    J = sky_matrix(wcs, ref['xy'])
    cadence = previous['cadence_days']
    valid = np.array([float(t) for t in time[::max(1, int(.05/cadence))]
                      if abs((t-EPOCH+PERIOD/2) % PERIOD-PERIOD/2) > 3*DURATION
                      and windows(time, float(t), DURATION, cadence) is not None])
    assert len(valid) >= NMOCK
    source = prf.locate(*ref['xy'], (9, 9))
    displaced = ref['xy'] + np.array([.55, -.35])
    recovered = fitter.fit(2*prf.locate(*displaced, (9, 9)), ref['xy'])
    recovery_error = float(np.linalg.norm(J @ (recovered['xy']-displaced)))
    assert recovered['success'] and recovery_error < .02, (sector, recovery_error)
    rows = []
    for event in previous['events']:
        center = event['center_btjd']
        cycle = int(round((center-EPOCH)/PERIOD))
        key = f'primary_s{sector:04d}_n{cycle:03d}'
        saved = OUT/(key+'.json')
        if saved.exists() and (OUT/(key+'.npz')).exists():
            cached = json.loads(saved.read_text())
            if cached.get('code_sha256') == code_hash:
                rows.append(cached)
                continue
        masks = windows(time, center, DURATION, cadence)
        assert masks is not None
        image = difference(cube, masks)
        observed = fitter.fit(image, ref['xy'])
        noise_factor = float(np.sqrt(1/masks[0].sum()+.25/masks[1].sum()+.25/masks[2].sum()))
        delta = observed['xy']-ref['xy']
        offset = J @ delta
        rng = np.random.default_rng(382044802+1000*sector+cycle)
        mock_times = rng.choice(valid, size=NMOCK, replace=False)
        mocks, mock_images = [], []
        for mock_center in mock_times:
            m = windows(time, mock_center, DURATION, cadence)
            shape = template(time, mock_center, DURATION)
            response = shape[m[0]].mean()-.5*(shape[m[1]].mean()+shape[m[2]].mean())
            injected = difference(cube, m)+INJECTION_PPM*1e-6*ref['amplitude']*response*source
            fitted = fitter.fit(injected, ref['xy'])
            sky = J @ (fitted['xy']-ref['xy'])
            mocks.append(dict(center_btjd=float(mock_center), offset_arcsec=sky.tolist(),
                              fit_success=fitted['success'], fit_boundary=fitted['boundary']))
            mock_images.append(injected)
        offsets = np.array([m['offset_arcsec'] for m in mocks])
        median = np.median(offsets, axis=0)
        radii = np.linalg.norm(offsets-median, axis=1)
        record = dict(event_id=key, input_event_id=event['event_id'], sector=sector,
                      cycle=cycle, center_btjd=center, duration_days=DURATION,
                      window_counts=[int(m.sum()) for m in masks],
                      reference_pixel=ref['xy'].tolist(), reference_flux=ref['amplitude'],
                      difference_pixel=observed['xy'].tolist(), offset_arcsec=offset.tolist(),
                      offset_radius_pixel=float(np.linalg.norm(delta)),
                      difference_fraction_ppm=observed['amplitude']/ref['amplitude']*1e6,
                      difference_reduced_chi2=observed['chi2']/noise_factor**2/(81-6),
                      formal_amplitude_snr=observed['amplitude']/observed['base_amplitude_error']/noise_factor,
                      fit_success=observed['success'], fit_boundary=observed['boundary'],
                      injection_peak_ppm=INJECTION_PPM, mock_count=NMOCK,
                      mock_median_offset_arcsec=median.tolist(),
                      mock_offset_std_arcsec=np.std(offsets, axis=0, ddof=1).tolist(),
                      mock_radius95_arcsec=float(np.quantile(radii, .95)),
                      empirical_radial_tail_fraction=float((1+(radii >= np.linalg.norm(offset-median)).sum())/(NMOCK+1)),
                      mocks=mocks, cutout_path=previous['cutout_path'],
                      cutout_sha256=previous['cutout_sha256'], prf_files=refs,
                      coordinate_recovery_error_arcsec=recovery_error,
                      method_reference=PAPER, code_sha256=code_hash)
        np.savez_compressed(OUT/(key+'.npz'), reference=reference, difference=image,
                            model=observed['model'], residual=image-observed['model'],
                            fit_noise=noise, difference_noise=noise*noise_factor,
                            sky_matrix=J, mock_images=np.array(mock_images))
        dump(saved, record)
        print(key, 'offset', np.round(offset, 2), 'tail', round(record['empirical_radial_tail_fraction'], 3),
              'failed mocks', sum(not m['fit_success'] for m in mocks), flush=True)
        rows.append(record)
    return rows


def sector_styles(sectors):
    colors = ['#0072B2', '#E69F00', '#009E73', '#D55E00',
              '#CC79A7', '#56B4E9', '#8C6D31', '#333333']
    markers = ['^', 'v', 's', 'o']
    return {sector: dict(color=colors[i % len(colors)], marker=markers[i // len(colors)])
            for i, sector in enumerate(sorted(sectors))}


def plot(rows, sky_panel=None):
    sectors = sorted({r['sector'] for r in rows})
    styles = sector_styles(sectors)
    observed = np.array([r['offset_arcsec'] for r in rows])
    mocks = np.array([m['offset_arcsec'] for r in rows for m in r['mocks']])
    mean = observed.mean(axis=0)
    extent = np.ceil(np.max(abs(np.vstack([observed, mocks])))/10)*10+5
    with_field = sky_panel is not None
    with plt.rc_context({'font.size': 12 if with_field else 11, 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(1, 3 if with_field else 2, figsize=(13.2, 5.6) if with_field else (11, 5.8))
        if with_field:
            sky_panel(axes[0], extent)
        for ax, limit, title in zip(axes[-2:], [extent, 35], ['All offsets', 'Central view']):
            for r in rows:
                style = styles[r['sector']]
                m = np.array([v['offset_arcsec'] for v in r['mocks']])
                ax.scatter(m[:, 0], m[:, 1], s=12, alpha=.18, linewidths=0, **style)
                ax.scatter(*r['offset_arcsec'], s=70, edgecolor='k', linewidth=.6, zorder=4, **style)
                if np.linalg.norm(r['offset_arcsec']) > 35 and title == 'All offsets':
                    ax.annotate(f"S{r['sector']} (n={r['cycle']})", r['offset_arcsec'],
                                xytext=(4, 4), textcoords='offset points', fontsize=8)
            ax.scatter(*mean, marker='+', s=170, linewidth=2, color='purple', zorder=5)
            ax.axhline(0, color='.6', linewidth=.7)
            ax.axvline(0, color='.6', linewidth=.7)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect='equal', title=title,
                   xlabel='East offset (arcsec)' if with_field else 'East from sector-mean centroid (arcsec)',
                   ylabel='North offset (arcsec)' if with_field else 'North from sector-mean centroid (arcsec)')
        if with_field:
            from matplotlib.patches import Rectangle
            axes[1].add_patch(Rectangle((-35, -35), 70, 70, fill=False, linestyle='--', linewidth=.8, edgecolor='.4'))
        # Matplotlib fills legend columns first; show each marker family in a row.
        legend_sectors = [sectors[i] for column in range(8)
                          for i in range(column, len(sectors), 8)]
        handles = [Line2D([], [], **styles[s], markeredgecolor='k', markersize=7,
                          markeredgewidth=.6, linestyle='none', label=f'S{s}') for s in legend_sectors]
        fig.legend(handles=handles, loc='lower center', ncol=8, frameon=False,
                   fontsize=11 if with_field else 9, bbox_to_anchor=(.5, .015), columnspacing=1.5)
        fig.subplots_adjust(left=.055 if with_field else .08, right=.99 if with_field else .98,
                            bottom=.33 if with_field else .31, top=.97, wspace=.28 if with_field else .34)
        name = 'centroid_offsets_with_field' if with_field else 'centroid_offsets'
        for extension in ['pdf', 'png']:
            fig.savefig(OUT/f'{name}.{extension}', dpi=170, bbox_inches='tight')
        plt.close(fig)


def summarize(rows):
    rows = sorted(rows, key=lambda r: r['center_btjd'])
    run = json.loads((SECTOR_OUT/'run_summary.json').read_text())
    assert len(rows) == run['events'] == 35 and len({r['sector'] for r in rows}) == 31
    assert all(len(r['mocks']) == 67 for r in rows)
    summary = dict(tic_id='382044802', method_reference=PAPER,
                   method='Individual in-minus-adjacent-out PRF centroids relative to the pulse-masked sector mean, using the TIC 272090787 Fitter and median FLUX_ERR weights. Each event is compared with 67 single-pulse injections in its own sector.',
                   duration_days=DURATION, injection_peak_ppm=INJECTION_PPM,
                   attempted_events=run['attempted_events'], events=len(rows), sectors=31,
                   mocks=sum(len(r['mocks']) for r in rows), excluded=run['excluded'],
                   selection='Complete QUALITY == 0 in-pulse and two adjacent out-of-pulse windows; no amplitude, S/N, centroid or residual cut.',
                   mean_offset_arcsec=np.mean([r['offset_arcsec'] for r in rows], axis=0).tolist(),
                   observed_fit_failures=[r['event_id'] for r in rows if not r['fit_success']],
                   observed_boundary_fits=[r['event_id'] for r in rows if r['fit_boundary']],
                   mock_fit_failures=sum(not m['fit_success'] for r in rows for m in r['mocks']),
                   mock_boundary_fits=sum(m['fit_boundary'] for r in rows for m in r['mocks']),
                   maximum_coordinate_recovery_error_arcsec=max(r['coordinate_recovery_error_arcsec'] for r in rows),
                   limitations=['The unweighted observed mean is descriptive; no common source position or amplitude is fitted.',
                                'Random mock windows may overlap, including across events in the same sector; mock ranks are not calibrated p-values or detection false-alarm rates.',
                                'Injection at the fitted reference PRF does not calibrate PRF model error, unresolved blends or absolute astrometry. Boundary fits are not reliable source localizations.'],
                   code_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                                [str(Path(__file__).relative_to(ROOT)), 'scripts/pixels/inspect_prf_centroids.py', 'scripts/pixels/inspect_382044802_pixels.py', 'scripts/common/pulse_search.py']})
    dump(OUT/'summary.json', summary)
    fields = ['event_id', 'sector', 'cycle', 'center_btjd', 'formal_amplitude_snr',
              'difference_fraction_ppm', 'difference_reduced_chi2', 'offset_radius_pixel',
              'empirical_radial_tail_fraction', 'mock_radius95_arcsec', 'fit_success', 'fit_boundary']
    with (OUT/'centroid_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields+['east_arcsec', 'north_arcsec'], lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} | dict(east_arcsec=r['offset_arcsec'][0], north_arcsec=r['offset_arcsec'][1]) for r in rows)
    plot(rows)
    print(json.dumps({k: v for k, v in summary.items() if k not in ['code_sha256', 'limitations', 'excluded']}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sector', type=int)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--plot-only', action='store_true', help='Rebuild summary and figures from saved per-event fits.')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.plot_only:
        rows = [json.loads(p.read_text()) for p in sorted(OUT.glob('primary_*.json'))]
    else:
        sectors = [args.sector] if args.sector is not None else sorted({int(r['sector']) for r in csv.DictReader((BASE/'all_predicted_pulses.csv').open())})
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [r for group in pool.map(run_sector, sectors) for r in group]
    if args.sector is None:
        summarize(rows)


if __name__ == '__main__':
    main()

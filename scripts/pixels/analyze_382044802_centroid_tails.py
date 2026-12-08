"""Compare the largest observed centroid offset with saved artificial pulses.

This is a conditional empirical localization diagnostic, not a calibrated
false-alarm probability or a fresh pixel/PRF fit. No manuscript files are edited.
"""
from collections import defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom, binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'results/compact_pilot_20261207/tic382044802'
INPUT = BASE/'prf_centroids_per_event'
OUT = BASE/'centroid_tail_review_20261208'


def counts(rows, threshold, omit_boundary=False):
    trials, hits = [], []
    for row in rows:
        mocks = [m for m in row['mocks'] if not omit_boundary or not m['fit_boundary']]
        trials.append(len(mocks))
        hits.append(sum(np.linalg.norm(m['offset_arcsec']) >= threshold for m in mocks))
    rates = np.asarray(hits)/trials
    p0 = float(np.prod(1-rates))
    return dict(mock_exceedances=int(sum(hits)), mock_trials=sum(trials),
                pooled_fraction=float(sum(hits)/sum(trials)),
                expected_count=float(rates.sum()), probability_at_least_one=1-p0,
                probability_exactly_one=float(p0*np.sum(rates/(1-rates))),
                event_counts=[dict(event_id=r['event_id'], exceedances=int(k), trials=n)
                              for r, k, n in zip(rows, hits, trials)])


def main():
    paths = sorted(INPUT.glob('primary_*.json'))
    rows = [json.loads(p.read_text()) for p in paths]
    summary = json.loads((INPUT/'summary.json').read_text())
    assert len(rows) == summary['events'] == 35
    assert all(r['fit_success'] and all(m['fit_success'] for m in r['mocks']) for r in rows)
    observed = np.array([np.linalg.norm(r['offset_arcsec']) for r in rows])
    radii = np.array([[np.linalg.norm(m['offset_arcsec']) for m in r['mocks']] for r in rows])
    largest = int(np.argmax(observed)); threshold = float(observed[largest])
    assert rows[largest]['event_id'] == 'primary_s0039_n047'
    assert radii.shape == (35, 67)
    primary = counts(rows, threshold)
    boundary = counts(rows, threshold, omit_boundary=True)
    assert primary['mock_exceedances'] == 28 and boundary['mock_exceedances'] == 16
    groups = defaultdict(list)
    for row in rows:
        groups[row['sector']].append(row)
    distinct = {}
    for sector, events in groups.items():
        unique = {}
        for row in events:
            for mock in row['mocks']:
                time = mock['center_btjd']
                if time in unique:
                    np.testing.assert_allclose(mock['offset_arcsec'], unique[time]['offset_arcsec'], atol=1e-9)
                    assert mock['fit_boundary'] == unique[time]['fit_boundary']
                unique[time] = mock
        distinct[sector] = sorted(unique.items())
    rates = []
    unique_hits = 0
    for sector, entries in distinct.items():
        k = int(sum(np.linalg.norm(m['offset_arcsec']) >= threshold for _, m in entries))
        unique_hits += k
        rates.extend([k/len(entries)]*len(groups[sector]))
    deduplicated = dict(unique_mocks=sum(len(v) for v in distinct.values()), exceedances=unique_hits,
                        probability_at_least_one=float(1-np.prod(1-np.array(rates))))
    # Adjacent in/out windows occupy [t-1.5D, t+1.5D]. Retained windows do not overlap.
    span = 3*rows[0]['duration_days']; thinned = []
    for phase in np.linspace(0, span, 21, endpoint=False):
        rates = []; kept_total = hit_total = 0
        for sector, entries in distinct.items():
            last = entries[0][0]+phase-span; kept = []
            for time, mock in entries:
                if time-last >= span-1e-10:
                    kept.append(mock); last = time
            k = int(sum(np.linalg.norm(m['offset_arcsec']) >= threshold for m in kept))
            kept_total += len(kept); hit_total += k
            rates.extend([k/len(kept)]*len(groups[sector]))
        thinned.append(dict(start_phase_days=float(phase), retained_mocks=kept_total,
                            exceedances=hit_total, probability_at_least_one=float(1-np.prod(1-np.array(rates)))))
    event_table = []
    for row, radius, mocks in zip(rows, observed, radii):
        offset = np.asarray(row['offset_arcsec']); median = np.asarray(row['mock_median_offset_arcsec'])
        centered = np.linalg.norm(np.array([m['offset_arcsec'] for m in row['mocks']])-median, axis=1)
        centered_observed = np.linalg.norm(offset-median)
        k = int(sum(centered >= centered_observed))
        np.testing.assert_allclose((k+1)/68, row['empirical_radial_tail_fraction'])
        event_table.append(dict(event_id=row['event_id'], sector=row['sector'], cycle=row['cycle'],
            offset_arcsec=float(radius), mock_centered_radius_arcsec=float(centered_observed),
            own_mock_radius95_arcsec=row['mock_radius95_arcsec'], own_centered_tail_count=k,
            own_centered_rank=(k+1)/68, common_s39_threshold_mock_count=int(sum(mocks >= threshold))))
    # Direct artificial experiments independently select one saved mock per observed event.
    rng = np.random.default_rng(382044802)
    simulated = np.column_stack([rng.choice(x, 100000, replace=True) for x in radii])
    maxima = simulated.max(axis=1)
    simulated_p = float(np.mean(maxima >= threshold))
    p = primary['probability_at_least_one']
    assert abs(simulated_p-p) < 5*np.sqrt(p*(1-p)/len(maxima))
    outside95 = sum(r['mock_centered_radius_arcsec'] > r['own_mock_radius95_arcsec'] for r in event_table)
    ci = binomtest(primary['mock_exceedances'], primary['mock_trials']).proportion_ci(method='exact')
    report = dict(target='TIC 382044802', gaia_source_id='4763604543604790272',
        generated_utc=datetime.now(timezone.utc).isoformat(),
        statistic='Maximum Euclidean centroid offset from the pulse-masked sector-mean PRF centroid; one draw from each observed event.',
        denominator=dict(coverage_selected=summary['attempted_events'], usable_observed=len(rows), sectors=len(groups), artificial=radii.size),
        threshold_arcsec=threshold, largest_observed_event=rows[largest]['event_id'],
        observed_exceedances=int(sum(observed >= threshold)), observed_fraction=float(np.mean(observed >= threshold)),
        all_mocks=primary, omit_boundary_mocks=boundary, deduplicated_same_sector_times=deduplicated,
        nonoverlapping_windows=dict(span_days=span, selection='Greedy time ordering with 21 start phases over one support span; a sensitivity range, not a confidence interval.',
                                    trials=thinned, probability_range=[min(x['probability_at_least_one'] for x in thinned), max(x['probability_at_least_one'] for x in thinned)]),
        direct_simulation=dict(experiments=len(maxima), seed=382044802, probability_at_least_one=simulated_p, agrees_with_product_formula=True),
        local95=dict(observed_outside=outside95, expected_under_nominal_independent_5pct=len(rows)*.05,
                     probability_two_or_more_nominal=float(binom.sf(1,len(rows),.05)),
                     scope='Illustration at a nominal 5-percent rate; not a calibrated test of finite-sample mock quantiles.'),
        binomial_interval_if_iid=dict(lower=float(ci.low),upper=float(ci.high),confidence_level=.95,
                                     scope='Clopper-Pearson illustration only. Overlapping windows violate the iid assumption; do not use this as a calibrated uncertainty interval.'),
        method_reference='https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html',
        interval_reference='https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html',
        formula='P(maximum >= threshold) = 1 - product_i(1 - k_i/n_i), conditional on independent draws from the saved event distributions.',
        input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[INPUT/'summary.json']},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), events=event_table,
        interpretation='The maximum observed offset is compatible with the empirical localization tail. S39 alone does not require an off-target interpretation. The two per-event 95-percent excursions are not evidence of a significant ensemble inconsistency.',
        limitations=['Each event has only 67 artificial pulses; overlapping windows and shared sector data correlate the reference samples.',
                     'The product formula assumes independent observed-event draws from stationary, representative sector noise. The quoted probability is a conditional diagnostic, not a calibrated false-alarm rate.',
                     'Non-overlapping thinning removes shared cadences but not all longer-term systematics; its range is not a confidence interval.',
                     'The single S39 n047 artificial pulse beyond 99.9 arcsec is a boundary fit; the global non-boundary sensitivity result is therefore also reported.',
                     'Artificial signals share the reference PRF and fixed 323 ppm peak. PRF errors, unresolved blends, absolute astrometry and different true pulse amplitudes are not fully calibrated.',
                     'Compatibility with centroid scatter does not prove on-target origin or establish a compact companion. No PRF refit or manuscript edit is performed.'])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (OUT/'events.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(event_table[0]),lineterminator='\n');writer.writeheader();writer.writerows(event_table)
    grid=np.linspace(0,150,1201)
    with plt.rc_context({'font.size':11,'pdf.fonttype':42}):
        fig, axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
        for values,label,color in [(observed,'Observed (35)','#D55E00'),(radii.ravel(),'Artificial (2345)','#0072B2')]:
            survival=np.mean(values[:,None]>=grid,axis=0)
            axes[0].step(grid,np.where(survival>0,survival,np.nan),where='post',label=label,color=color)
        axes[0].set(yscale='log',ylim=(3e-4,1.1),xlim=(0,150),xlabel='Centroid offset (arcsec)',ylabel='Fraction at or above offset',title='Individual offsets')
        axes[0].legend()
        axes[1].hist(maxima,bins=np.linspace(0,150,51),density=True,color='#56B4E9',alpha=.8)
        axes[1].axvspan(threshold,150,color='#E69F00',alpha=.18)
        axes[1].set(xlim=(0,150),xlabel='Largest offset in 35 artificial events (arcsec)',ylabel='Probability density',title='Independent empirical draws')
        axes[1].text(.04,.94,f'P(maximum >= {threshold:.1f} arcsec) = {p:.1%}',transform=axes[1].transAxes,va='top')
        for ax in axes:ax.axvline(threshold,color='k',ls='--',lw=1,label='Observed maximum (S39)')
        fig.savefig(OUT/'centroid_tail_comparison.pdf');fig.savefig(OUT/'centroid_tail_comparison.png',dpi=170);plt.close(fig)
    print(json.dumps(dict(threshold_arcsec=threshold,observed=len(rows),artificial=radii.size,
                         tail_count=primary['mock_exceedances'],probability_any=p,
                         nonboundary_probability=boundary['probability_at_least_one'],
                         thinning_probability_range=report['nonoverlapping_windows']['probability_range'],
                         simulation_probability=simulated_p,output=str(OUT)),indent=2))


if __name__ == '__main__':
    main()

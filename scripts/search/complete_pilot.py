"""Audit the original 19-target completion and replace its aggregate rows."""
import csv
import hashlib
import json
from collections import Counter
import numpy as np
from scripts.common.archive import ROOT
from scripts.search.complete_summary import coverage_mask
from scripts.search.finish_sample import OUT, VERSION, dump
from scripts.common.pulse_search import write_csv
from scripts.search.review_batch import event_id


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row['source_id'], int(row['sector'])


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert OUT.name == 'pilot_completion', 'Set GAIA_TESS_BATCH=pilot_completion'
    selection = json.loads((OUT / 'selection.json').read_text())
    for path, expected in selection['baseline_files'].items():
        assert digest(ROOT / path) == expected, path
    assert selection['search_code_sha256'] == VERSION
    targets = read(OUT / 'targets.csv')
    ids = {row['source_id'] for row in targets}
    assert len(targets) == len(ids) == selection['target_count'] == 19
    original = read(ROOT / 'results/searched_sectors.csv')
    assert ids == {row['source_id'] for row in original}
    old_keys = {key(row) for row in original}
    old_products = [r for r in read(ROOT / 'results/tess_products.csv') if r['source_id'] in ids]
    old_available = {key(row) for row in old_products}
    assert len(old_keys) == selection['previous_sectors']
    assert len(old_available) == selection['previous_available_sectors']
    matches = {r['source_id']: r for r in read(OUT / 'tess_matches.csv')}
    assert set(matches) == ids
    for name in ['query_errors', 'download_errors', 'search_errors', 'pixel_errors']:
        assert json.loads((OUT / (name + '.json')).read_text()) == [], name
    products = read(OUT / 'tess_products.csv')
    manifest = read(OUT / 'download_manifest.csv')
    sectors = read(OUT / 'searched_sectors.csv')
    current = {key(row) for row in products}
    assert old_available <= current
    assert len(products) == len(manifest) == len(sectors) == len(current)
    assert current == {key(r) for r in manifest} == {key(r) for r in sectors}
    assert {(key(r), r['uri']) for r in products} == {(key(r), r['uri']) for r in manifest}
    checkpoints = []
    for row in manifest:
        sid, sector = key(row)
        path = OUT / 'sectors' / f'{sid}_s{sector:04d}.json'
        result = json.loads(path.read_text())
        assert result['complete'] and result['version'] == VERSION
        assert result['sha256'] == row['sha256'] == digest(ROOT / row['path'])
        assert key(result['sector']) == key(row) and result['sector']['uri'] == row['uri']
        checkpoints.append(result)
    events = [e for r in checkpoints for e in r['events'] if e['sign'] == 1 and e['score'] >= 6]
    decisions = read(OUT / 'vetting_decisions.csv')
    assert len(decisions) == len(events) == len({event_id(e) for e in events})
    assert {e['event_id'] for e in decisions} == {event_id(e) for e in events}
    pixel_ids = set()
    for event in decisions:
        assert event['vetting'] in {'rejected', 'retained'} and event['reason']
        assert event['vetting_category'] != 'pending' and event['manual_lightcurve_review'] == 'True'
        for name in ['lightcurve_diagnostic', 'native_lightcurve_diagnostic', 'orbital_timing_diagnostic', 'pixel_diagnostic']:
            if event.get(name):
                assert (OUT / event[name]).is_file(), event[name]
        if event.get('pixel_diagnostic'):
            assert event['manual_pixel_review'] == 'True'
            result = json.loads((OUT / 'pixels' / (event['event_id'] + '.json')).read_text())
            assert result['complete']
            pixel_ids.add(event['event_id'])
    assert pixel_ids == {r['event_id'] for r in read(OUT / 'pixel_summary.csv')}
    rows = []
    for target in targets:
        sid = target['source_id']
        observed = [r for r in sectors if r['source_id'] == sid]
        assert len(observed) == int(matches[sid]['available_lc_sectors']) > 0
        ev = [e for e in decisions if e['source_id'] == sid]
        with np.load(ROOT / 'data/orbit_samples' / (sid + '.npz')) as data:
            sample = dict(data)
        union = np.zeros(len(sample['period']), dtype=bool)
        for sector in observed:
            with np.load(ROOT / 'data/processed' / (sector['label'] + '.npz')) as data:
                union |= coverage_mask(sample, data['time'], float(sector['search_bin_days']))
        candidates = sum(e['vetting'] == 'retained' and e['vetting_category'] == 'candidate' for e in ev)
        singles = sum(e['vetting'] == 'retained' and e['vetting_category'] == 'unclassified single event' for e in ev)
        rows.append({**matches[sid], 'assessment_complete': True, 'batch': OUT.name,
            'searched_sectors': len(observed), 'previously_searched_sectors': sum(k[0] == sid for k in old_keys),
            'newly_searched_sectors': sum(k[0] == sid for k in current - old_keys),
            'searched_sector_numbers': ' '.join(map(str, sorted(int(r['sector']) for r in observed))),
            'unusable_supplied_sectors': 0, 'gaia_geometry_fraction': float(np.mean(sample['impact'] < 1)),
            'geometry_and_sampled_window_fraction': float(union.mean()),
            'window_fraction_given_usable_geometry': float(union.sum() / sample['usable'].sum()),
            'median_point_to_point_ppm': float(np.median([float(r['point_to_point_ppm']) for r in observed])),
            'expected_duration_resolved_in_some_sector': any(float(target['duration_days']) >= 4 * float(r['search_bin_days']) for r in observed),
            'usable_binned_points': sum(int(r['usable_30min_bins']) for r in observed),
            'positive_triggers_ge6': len(ev), 'image_vetted_triggers': sum(e['event_id'] in pixel_ids for e in ev),
            'surviving_slb_candidates': int(candidates > 0), 'candidate_events': candidates,
            'unclassified_single_events': singles, 'no_data_reason': '',
            'wd_estimate_injections': '', 'wd_estimate_recovered': '', '1000ppm_injections': '', '1000ppm_recovered': '',
            'historical_injection_reference': 'results/target_summary.csv',
            'search_scope': 'All selected available supplied-lightcurve sectors; completion-batch cadence and duration policy; no geometry/window cut.',
            'status': 'retained periodic candidate' if candidates else 'unclassified single event' if singles else
                      'searched; positive triggers rejected' if ev else 'searched; no positive trigger above threshold'})
    replacements = {r['source_id']: r for r in rows}
    aggregates = {}
    for name, count in [('all250_status.csv', 250), ('all_assessed_status.csv', 3355)]:
        path = ROOT / 'results' / name
        previous = read(path)
        assert len(previous) == len({r['source_id'] for r in previous}) == count
        assert ids <= {r['source_id'] for r in previous}
        merged = [{**r, **replacements[r['source_id']]} if r['source_id'] in ids else r for r in previous]
        backup = OUT / 'history' / name
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        aggregates[name] = merged
    write_csv(OUT / 'target_summary.csv', rows)
    write_csv(OUT / 'newly_searched_sectors.csv', [r for r in sectors if key(r) not in old_keys])
    write_csv(OUT / 'newly_available_sectors.csv', [r for r in products if key(r) not in old_available])
    for name, merged in aggregates.items():
        write_csv(ROOT / 'results' / name, merged)
    all_rows = aggregates['all_assessed_status.csv']
    summary = {**selection, 'targets_assessed': len(rows), 'targets_searched': len(rows),
        'supplied_products_downloaded': len(manifest), 'sectors_searched': len(sectors),
        'newly_searched_sectors': len(current - old_keys), 'newly_available_sectors': len(current - old_available),
        'targets_with_newly_searched_sectors': len({sid for sid, _ in current - old_keys}),
        'positive_triggers_ge6': len(decisions), 'targets_with_positive_triggers': len({e['source_id'] for e in decisions}),
        'image_vetted_triggers': len(pixel_ids), 'vetting_categories': dict(Counter(e['vetting_category'] for e in decisions)),
        'surviving_slb_candidates': sum(r['surviving_slb_candidates'] for r in rows),
        'unclassified_single_events': sum(r['unclassified_single_events'] for r in rows),
        'searched_sector_provenance': dict(Counter(r['provenance'] for r in sectors)),
        'targets_with_nonzero_sampled_conjunction_coverage': sum(r['geometry_and_sampled_window_fraction'] > 0 for r in rows),
        'median_expected_pulse_ppm': float(np.median([float(r['pulse_ppm']) for r in rows])),
        'median_target_point_to_point_ppm': float(np.median([r['median_point_to_point_ppm'] for r in rows])),
        'unresolved_processing_errors': 0, 'raw_file_hashes_verified': len(manifest),
        'overall_targets_assessed': len(all_rows),
        'overall_targets_with_searched_lightcurves': sum(int(r['searched_sectors']) > 0 for r in all_rows),
        'overall_sectors_searched': sum(int(r['searched_sectors']) for r in all_rows),
        'search_driver_sha256': digest(ROOT / 'scripts/search/finish_sample.py'),
        'report_code_sha256': digest(ROOT / 'scripts/search/complete_pilot.py'),
        'limitations': ['This closes the selected supplied-sector gap of the original 19 targets, not a survey completeness assessment.',
            'Score 6 is an exploratory threshold, not a calibrated global false-alarm probability.',
            'Timing diagnostics are conditional on the selected Gaia orbit and finite Gaussian covariance samples.',
            'The failed earlier SLB3 blind control and historical injection results still limit sensitivity claims.']}
    dump(OUT / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

"""Prepare the fixed 474-source uncertainty-overlap extension of the search."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.common.archive import ROOT, RAW
from scripts.search.rank_candidates import draws, mass_root, number
from scripts.common.pulse_search import write_csv

OUT = ROOT / 'results/mass_boundary474'


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    history = OUT / 'history'
    history.mkdir(exist_ok=True)
    audit_path = ROOT / 'results/selection_relaxation_audit.json'
    audit = json.loads(audit_path.read_text())
    prior_path = history / 'all_assessed_status.csv'
    if not prior_path.exists():
        current = ROOT / 'results/all_assessed_status.csv'
        assert digest(current) == audit['input_sha256']['results/all_assessed_status.csv']
        prior_path.write_bytes(current.read_bytes())
    assert digest(prior_path) == audit['input_sha256']['results/all_assessed_status.csv']
    for name, expected in audit['input_sha256'].items():
        if name != 'results/all_assessed_status.csv':
            assert digest(ROOT / name) == expected, name
    prior = {r['source_id'] for r in read(prior_path)}
    selected = {sid for sid in audit['new_source_ids']['drop_nominal_companion_mass_cut']
                if audit['results'][sid]['usable_count'] > 0 and sid not in prior}
    assert len(prior) == 3355 and len(selected) == 474
    raw = {}
    for catalogue, name in [('main', 'full_main_assembled.csv'), ('supp', 'pilot_supp.csv')]:
        for row in read(RAW / name):
            raw.setdefault(row['source_id'], {**row, 'catalogue': catalogue})
    targets = []
    for sid in sorted(selected, key=int):
        row = raw[sid]
        m = number(row, 'mass_flame'); radius = number(row, 'radius_flame')
        assert .5 < m < 2.5 and .4 < radius < 3
        parallax = number(row, 'parallax') - number(row, 'tentative_parallax_bias', 0.)
        f = (number(row, 'semi_major_axis') / parallax)**3 / (number(row, 'period') / 365.25)**2
        m2 = float(mass_root(np.array([f]), np.array([m]))[0])
        assert not (.3 < m2 < 1.4)
        sample, physical = draws(row)
        good = sample['usable']
        previous = audit['results'][sid]
        assert good.sum() == previous['usable_count'] and len(good) == previous['draw_count']
        amplitude = float(np.median(sample['amplitude'][good]))
        duration = float(np.median(sample['duration'][good]))
        prob = float(good.mean())
        sigma = .0004 * 10**(.2 * (number(row, 'phot_g_mean_mag') - 10.5))
        snr = amplitude / sigma * np.sqrt(duration * 48)
        np.testing.assert_allclose([amplitude * 1e6, duration, prob, snr],
            [previous['pulse_ppm'], previous['duration_days'], previous['transit_positive_fraction'], previous['rough_snr']])
        path = ROOT / 'data/orbit_samples' / (sid + '.npz')
        if path.exists():
            with np.load(path) as cached:
                assert set(cached.files) == set(sample)
                for name, values in sample.items():
                    np.testing.assert_array_equal(cached[name], values)
        else:
            np.savez_compressed(path, **sample)
        targets.append({'source_id': sid, 'catalogue': row['catalogue'], 'solution_type': row['solution_type'],
            'ra': row['ra'], 'dec': row['dec'], 'g_mag': row['phot_g_mean_mag'], 'period_days': row['period'],
            'eccentricity': row['eccentricity'], 'inclination_deg': row['inclination'],
            'inclination_error_deg': row['inclination_error'], 'primary_mass_msun': m, 'primary_radius_rsun': radius,
            'dark_companion_mass_msun': m2, 'transit_positive_fraction': prob, 'physical_draw_fraction': physical,
            'pulse_ppm': amplitude * 1e6, 'duration_days': duration, 'rough_snr': snr,
            'preliminary_score': prob * min(1., 50 / number(row, 'period')) * min(1., (snr / 8)**2),
            'nss_flags': row['flags'], 'stellar_flags': row.get('flags_flame', ''),
            'conditional_sampled_companion_mass_msun': float(np.median(sample['m2'][good])),
            'selection_rule': 'No nominal companion-mass cut; at least one sampled positive transit with 0.3 <= M2 <= 1.4 solar masses.'})
    targets.sort(key=lambda r: r['preliminary_score'], reverse=True)
    target_path = OUT / 'targets.csv'
    if target_path.exists():
        assert [r['source_id'] for r in read(target_path)] == [r['source_id'] for r in targets]
    write_csv(target_path, targets)
    selection = {'batch': OUT.name, 'new_targets': len(targets), 'previously_assessed_targets': len(prior),
        'prior_ledger': str(prior_path.relative_to(ROOT)), 'prior_ledger_sha256': digest(prior_path),
        'selection': audit['scenario_definitions']['drop_nominal_companion_mass_cut'],
        'scope': 'All other Gaia, stellar, covariance and sampled positive-transit criteria remain those of the full sample. Search every selected available supplied sector, with image fallback for missing or unusable products.',
        'audit_path': str(audit_path.relative_to(ROOT)), 'audit_sha256': digest(audit_path),
        'targets_sha256': digest(target_path), 'raw_source_files': ['data/raw/full_main_assembled.csv', 'data/raw/pilot_supp.csv'],
        'ranking_code_sha256': digest(ROOT / 'scripts/search/rank_candidates.py'),
        'search_code_sha256': digest(ROOT / 'scripts/common/pulse_search.py'),
        'search_driver_sha256': digest(ROOT / 'scripts/search/finish_sample.py'),
        'nominal_mass_below_03': sum(r['dark_companion_mass_msun'] <= .3 for r in targets),
        'nominal_mass_above_14': sum(r['dark_companion_mass_msun'] >= 1.4 for r in targets)}
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    print(json.dumps(selection, indent=2))


if __name__ == '__main__':
    main()

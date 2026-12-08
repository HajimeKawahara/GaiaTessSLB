"""Targeted scientific checks for the compact-companion pilot."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.search.expand_compact import mass_root, sample_orbit, SBORDER
from scripts.search.search_compact import harmonic_residual, periodic_search


def main():
    tests = {}
    masses = np.array([.3, 1.3, 3., 20., 100.])
    m1 = np.array([.5, 1., 3., 10., 30.])
    np.testing.assert_allclose(mass_root(masses**3/(m1+masses)**2, m1), masses, rtol=1e-12)
    tests['mass_root_to_100_msun'] = True
    row = dict(source_id='123456789', solution_type='SB1', center_of_mass_velocity='20',
               period='3', semi_amplitude_primary=str((.889/(1.036149e-7*3))**(1/3)),
               eccentricity='0', arg_periastron='0', t_periastron='0', mass_flame='1',
               radius_flame='1', ref_epoch='2017.5', correlations='('+','.join(['0']*15)+')')
    for key in SBORDER:
        row[key+'_error'] = '0'
    sample, physical = sample_orbit(row, 'NS_BH')
    good = sample['usable']
    assert good.sum() > 30 and set(sample['branch']) == {0}
    assert 1.8 < np.median(sample['m2'][good]) < 2.2 and np.all(sample['detached'][good])
    tests['sb1_circular_inclination_prior'] = {'usable_draws': int(good.sum()),
        'conditional_mass_msun': float(np.median(sample['m2'][good]))}
    rng = np.random.default_rng(1234)
    for period, duration in [(3., .08), (.5, .03)]:
        time = np.arange(0, 54, 1/144)
        time = time[(time < 25) | (time > 27)]
        phase = (time-.2+period/2) % period-period/2
        pulse = (abs(phase) < duration/2)*.0015
        flux = (.01*np.sin(2*np.pi*time/period)+.004*np.cos(4*np.pi*time/period)
                +pulse+rng.normal(0, .0003, len(time)))
        residual, coefficients = harmonic_residual(time, flux, period)
        fit = periodic_search(time, residual, period, .0001, duration, 1/144)
        assert abs(fit['period_days']-period) < .0005
        assert abs(fit['amplitude_ppm']/1500-1) < .15 and fit['formal_depth_snr'] > 15
        tests['injected_period_'+str(period)] = fit
    control = []
    for event in csv.DictReader(Path('results/full_sample/candidate_events.csv').open()):
        with np.load(Path('data/orbit_samples')/(event['source_id']+'.npz')) as z:
            period = z['period']
            distance = abs((float(event['center_btjd'])-z['t0']+period/2) % period-period/2)
            foreground = z['usable'] & (z['branch'] == 0)
            background = z['usable'] & (z['branch'] == 1)
            assert distance[foreground].min() < .03 and distance[background].min() > 30
            control.append({'center_btjd': float(event['center_btjd']),
                            'foreground_minimum_phase_distance': float(distance[foreground].min()),
                            'background_minimum_phase_distance': float(distance[background].min())})
    tests['known_272090787_foreground_control'] = control
    record = {'checks': tests, 'code_sha256': {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in ['scripts/search/expand_compact.py', 'scripts/search/search_compact.py', 'scripts/common/archive.py']},
        'scope': 'Analytic roots, injected short-period pulses, SB1 geometry, and a known-source foreground control. Not a survey completeness test.'}
    Path('results/compact_extension_20261207/validation.json').write_text(json.dumps(record, indent=2)+'\n')
    print('Passed', len(tests), 'targeted scientific checks')


if __name__ == '__main__':
    main()

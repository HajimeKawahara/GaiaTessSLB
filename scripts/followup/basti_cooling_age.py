"""Propagate the adopted joint WD posteriors through BaSTI, auditing extrapolation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'isochrone/wd_cooling'
RUNS = {
    'SLB5': ('results/full_sample/candidate_272090787/epoch_refit_20261208/full_DA',
             'dd6b3237de6c8db0d029c7b9ed4ca83955bb472e79f9e5243d86a52fe221d230'),
    'SLB6': ('results/runs/slb6_secondary_DA_v4_20261208',
             '139fa3ed2f4da98057884febcb5cfcd803349e14cf3d1e4a5ee47c0c0b3571ee'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantiles(values):
    return dict(zip(['p16', 'median', 'p84'], np.quantile(values, [.16, .5, .84]).tolist()))


class BastiGrid:
    def __init__(self):
        with (SOURCE / 'inputs/cooling_tracks.csv').open() as stream:
            self.rows = np.array([(float(r['wd_mass_msun']), float(r['teff_k']),
                                   float(r['cooling_age_gyr'])) for r in csv.DictReader(stream)
                                  if r['model'] == 'BaSTI_DA_C07'])
        self.masses = np.unique(self.rows[:, 0])

    def age(self, mass, temperature, extrapolation='linear'):
        m, t = np.broadcast_arrays(np.atleast_1d(mass), np.atleast_1d(temperature))
        m, t = m.ravel(), t.ravel()
        assert np.all(np.isfinite(m) & np.isfinite(t) & (m > 0) & (t > 0))
        logt = np.log(t)
        values, outside_temperature = [], []
        for mass_node in self.masses:
            track = self.rows[self.rows[:, 0] == mass_node]
            track = track[np.argsort(track[:, 1])]
            x, y = np.log(track[:, 1]), np.log(track[:, 2])
            assert np.all(np.diff(x) > 0) and np.all(np.diff(y) < 0)
            age = np.interp(logt, x, y)
            low, high = logt < x[0], logt > x[-1]
            age[low] = y[0] + (logt[low]-x[0])*(y[1]-y[0])/(x[1]-x[0])
            age[high] = y[-1] + (logt[high]-x[-1])*(y[-1]-y[-2])/(x[-1]-x[-2])
            values.append(age)
            outside_temperature.append(low | high)
        values, outside_temperature = np.asarray(values), np.asarray(outside_temperature)
        hi = np.clip(np.searchsorted(self.masses, m, side='right'), 1, len(self.masses)-1)
        lo, j = hi-1, np.arange(len(m))
        weight = (m-self.masses[lo])/(self.masses[hi]-self.masses[lo])
        age = (1-weight)*values[lo, j] + weight*values[hi, j]
        outside_mass = (m < self.masses[0]) | (m > self.masses[-1])
        if extrapolation == 'logmass':
            k = outside_mass
            weight = np.log(m[k]/self.masses[lo[k]]) / np.log(self.masses[hi[k]]/self.masses[lo[k]])
            age[k] = (1-weight)*values[lo[k], j[k]] + weight*values[hi[k], j[k]]
        elif extrapolation == 'quadratic':
            for k, indices in [(m < self.masses[0], [0, 1, 2]),
                               (m > self.masses[-1], [-3, -2, -1])]:
                x, y = self.masses[indices], values[indices][:, k]
                age[k] = sum(y[a]*np.prod([(m[k]-x[b])/(x[a]-x[b])
                                          for b in range(3) if b != a], axis=0) for a in range(3))
        elif extrapolation != 'linear':
            raise ValueError(extrapolation)
        return np.exp(age), outside_mass, outside_temperature[lo, j] | outside_temperature[hi, j]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, required=True)
    out = parser.parse_args().outdir
    grid = BastiGrid()
    with (SOURCE / 'inputs/companions.csv').open() as stream:
        stars = {r['tic']: r for r in csv.DictReader(stream)}
    with (SOURCE / 'cooling_ages.csv').open() as stream:
        nominal = {r['tic']: float(r['cooling_nominal_gyr']) for r in csv.DictReader(stream)
                   if r['model'] == 'BaSTI_DA_C07'}
    inputs = [SOURCE / p for p in ['inputs/cooling_tracks.csv', 'inputs/companions.csv',
                                  'cooling_ages.csv', 'prepare_models.py']]
    targets, arrays = {}, {}
    for name, (run, digest) in RUNS.items():
        path = ROOT / run / 'nuts_gpu_samples.npz'
        assert sha(path) == digest
        inputs.append(path)
        with np.load(path) as source:
            mass, temperature = source['m2'].ravel(), source['t2'].ravel()
        age, outside_m, outside_t = grid.age(mass, temperature)
        outside = outside_m | outside_t
        variants = {method: quantiles(grid.age(mass, temperature, method)[0])
                    for method in ['logmass', 'quadratic']}
        adopted = quantiles(age)
        sensitivity = max(abs(v[k]-adopted[k]) for v in variants.values() for k in adopted)
        tic = '382044802' if name == 'SLB6' else '272090787'
        star = stars[tic]
        point = float(grid.age(float(star['wd_mass_msun']), float(star['wd_teff_k']))[0][0])
        assert abs(point/nominal[tic]-1) < 5e-8
        targets[name] = dict(tic=tic, draws=len(age), cooling_age_Gyr=adopted,
            nominal_cooling_age_Gyr=point, grid_only_Gyr=quantiles(age[~outside]),
            outside_mass_count=int(outside_m.sum()), outside_temperature_count=int(outside_t.sum()),
            outside_grid_count=int(outside.sum()), outside_grid_fraction=float(outside.mean()),
            mass_range_msun=[float(mass.min()), float(mass.max())],
            alternative_extrapolations_Gyr=variants, max_quantile_change_Gyr=sensitivity,
            mass_temperature_correlation=float(np.corrcoef(mass, temperature)[0, 1]))
        arrays[name+'_age_Gyr'], arrays[name+'_outside_grid'] = age, outside
    result = dict(model='BaSTI-IAC CO-core, H atmosphere; C07 conductive opacities; Z02 distribution series',
        citation_key='Salaris2022WD', doi='10.1093/mnras/stab3359',
        collaborator_commit='854fb0db363fcdf49f8e6a529bf93bb61c3981ad',
        mass_domain_msun=[float(grid.masses[0]), float(grid.masses[-1])], targets=targets,
        method='Interpolate log age in log temperature and linearly in mass. Outside the supplied grid, continue the nearest two-point slope in each coordinate. Preserve the joint mass-temperature samples.',
        sensitivity='Only mass extrapolation changes in the logmass and quadratic variants; interpolation inside the grid is identical.',
        scope='Post-processing of the adopted Montreal-radius WD fits, not a BaSTI refit. Intervals include measured parameter uncertainty conditional on extrapolation; model and extrapolation systematics are not calibrated.',
        validation=dict(nominal_ages_match_collaborator_table=True, sample_hashes_match=True,
                        no_samples_dropped_or_clipped=True, correlated_mass_temperature_samples=True),
        inputs_sha256={str(p.relative_to(ROOT)): sha(p) for p in inputs}, source_sha256=sha(Path(__file__)))
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'basti_age_samples.npz', **arrays)
    (out / 'basti_comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(targets, indent=2))


if __name__ == '__main__':
    main()

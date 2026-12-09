"""Export manuscript ages from Kento Masuda's saved isochrone posteriors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE_COMMIT = '854fb0db363fcdf49f8e6a529bf93bb61c3981ad'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, required=True)
    out = parser.parse_args().outdir
    out.mkdir(parents=True, exist_ok=False)
    for target, tic in [('slb6', '382044802'), ('slb5', '272090787')]:
        base = ROOT / 'isochrone' / f'tic{tic}'
        post = base / 'posterior'
        metadata = json.loads((post / 'run.json').read_text())
        run = metadata['run']
        for name, item in metadata['files'].items():
            assert sha(post / name) == item['sha256'], name
        assert sha(base / 'inputs/mistgrid_iso.npz') == run['model']['physical_model']['sources'][0]['sha256']
        diagnostics = json.loads((post / 'diagnostics.json').read_text())
        mode_check = json.loads((post / 'mode_check.json').read_text())
        with h5py.File(post / 'posterior.nc') as archive:
            age = archive['posterior/age'][...]
            assert archive['posterior/age'].attrs['units'] == 'Gyr'
            divergences = int(archive['sample_stats/diverging'][...].sum())
        assert age.shape == (4, 5000) and np.isfinite(age).all()
        assert divergences == diagnostics['divergences'] == 0
        quantiles = np.quantile(age, [.16, .5, .84])
        with (post / 'intervals.csv').open() as stream:
            row = next(row for row in csv.DictReader(stream) if row['parameter'] == 'age')
        np.testing.assert_allclose(quantiles, [float(row[k]) for k in ['q16', 'median', 'q84']], rtol=0, atol=1e-12)
        inputs = [post / name for name in ['posterior.nc', 'run.json', 'summary.csv', 'intervals.csv', 'diagnostics.json', 'mode_check.json']]
        inputs += [base / 'requirements.txt', base / 'inputs/mistgrid_iso.npz']
        result = dict(
            target=target.upper(), tic=tic, source_commit=SOURCE_COMMIT,
            model_kwargs=run['model']['arguments'],
            observations=run['model']['observations'], sampling=run['sampling'],
            software=run['software'], implementation_sha256=run['source_sha256'],
            posterior=dict(age=dict(zip(['p16', 'median', 'p84'], map(float, quantiles)))),
            reported_diagnostics=diagnostics, reported_mode_check=mode_check,
            inputs_sha256={str(p.relative_to(ROOT)): sha(p) for p in inputs},
            exporter_sha256=sha(Path(__file__)),
            validation=dict(chain_and_summary_hashes_match=True, grid_hash_matches=True,
                            age_quantiles_match=True, four_chains_5000_draws=True,
                            zero_divergences=True),
            scope='Saved-chain export only; no new sampling or independent global-mode validation.')
        (out / f'{target}_isochrone_age_summary.json').write_text(json.dumps(result, indent=2) + '\n')
        print(target.upper(), dict(zip(['p16', 'median', 'p84'], quantiles)))


if __name__ == '__main__':
    main()

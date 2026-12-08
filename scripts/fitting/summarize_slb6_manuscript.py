"""Derive the remaining manuscript quantities from the completed SLB6 DA fit."""
import argparse
import json
from pathlib import Path
import numpy as np
from slb5_epochs.analyze import batch, quantiles
from slb5_epochs.data import ROOT, save, sha
from slc6 import secondary as model
from scripts.common.source_layout import verify_sources
from scripts.fitting.analyze_slb6_secondary import conjunction
from scripts.fitting.run_slb6_secondary import source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    analysis = json.loads((run/'analysis.json').read_text())
    summary = json.loads((run/'nuts_gpu_summary.json').read_text())
    assert analysis['status'] == summary['status'] == 'complete'
    assert summary['diagnostics']['passes_scoped_thresholds']
    verify_sources(summary['source_sha256'], current=source_hashes())
    assert sha(run/'nuts_gpu_samples.npz') == analysis['samples_sha256']
    assert sha(run/'input_manifest.json') == summary['input_manifest_sha256']
    with np.load(run/'nuts_gpu_samples.npz') as archive:
        draws = {k:archive[k].ravel().copy() for k in model.Transform.keys}
        shape = archive['m2'].shape
    config = summary['configuration']
    atmosphere = config['case'].split('_')[-1]
    peak = batch(lambda p:1e6*(model.light_curve(conjunction(p), p, 1/144,
        config['oversample'], config['order'], atmosphere)-1), draws)
    derived = dict(primary_peak_10min_ppm=peak, distance_pc=1000/draws['parallax'],
        absolute_tilt_from_edge_on_deg=np.degrees(np.arcsin(abs(draws['cosi']))),
        periastron_equivalent_period_days=draws['period']*(1-np.hypot(draws['h'],draws['k']))**1.5)
    assert all(np.isfinite(v).all() for v in derived.values())
    inputs = [run/name for name in ['analysis.json','nuts_gpu_summary.json','nuts_gpu_samples.npz','input_manifest.json']]
    sources = [Path(__file__), ROOT/'scripts/fitting/analyze_slb6_secondary.py', ROOT/'slb5_epochs/analyze.py']
    save(run/'manuscript_numbers.json', dict(
        run=str(run.relative_to(ROOT)), chains=shape[0], draws_per_chain=shape[1],
        posterior={k:quantiles(v) for k,v in derived.items()},
        mass_correlation=float(np.corrcoef(draws['m1'],draws['m2'])[0,1]),
        primary_peak_definition='DA total light curve at apparent primary conjunction, averaged over a 10-minute exposure with the fitted quadrature; all retained draws.',
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        sampling_sources_verified=len(summary['source_sha256'])))
    print(run/'manuscript_numbers.json', flush=True)


if __name__ == '__main__':
    main()

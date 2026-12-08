"""Pin the completed secondary-inclusive posterior for the SAP prediction check."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .inputs import ROOT, InputBundle


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    run, out = args.run.resolve(), args.outdir.resolve()
    assert out.is_relative_to(ROOT/'results')
    inputs = InputBundle(); manifest = inputs.verify()
    summary = json.loads((run/'nuts_gpu_summary.json').read_text())
    analysis = json.loads((run/'analysis.json').read_text())
    assert summary['status'] == analysis['status'] == 'complete'
    assert summary['configuration']['case'] == 'slb6_primary_secondary_DA'
    assert summary['diagnostics']['passes_scoped_thresholds']
    assert sha(run/'nuts_gpu_samples.npz') == analysis['samples_sha256']
    assert sha(run/'input_manifest.json') == summary['input_manifest_sha256']
    from slc6 import secondary as model
    from slb5_epochs.analyze import batch
    from scripts.fitting.analyze_slb6_secondary import conjunction
    from scripts.fitting.run_slb6_secondary import source_hashes
    from scripts.common.source_layout import verify_sources
    verify_sources(summary['source_sha256'], current=source_hashes())
    with np.load(run/'nuts_gpu_samples.npz') as archive:
        draws = {k:archive[k].ravel().copy() for k in model.Transform.keys}
    def quantities(p):
        d = model.derived(p, 'DA')
        return {**{k:d[k] for k in ['f_tess','a_au','K_kms','e']},
                'primary_epoch_cycle_zero_btjd':conjunction(p)-47*p['period']}
    derived = batch(quantities, draws)
    for key in ['f_tess','a_au','K_kms','e']:
        expected = analysis['posterior'][key]
        np.testing.assert_allclose(np.quantile(derived[key],[.16,.5,.84]),
            [expected['q16'],expected['median'],expected['q84']], rtol=1e-10, atol=1e-12)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/'derived.npz', **derived)
    replacements = {'posterior.npz':run/'nuts_gpu_samples.npz', 'derived.npz':out/'derived.npz',
        'fit_definition.json':run/'input_manifest.json', 'fiducial_manifest.json':run/'input_manifest.json',
        'sampling_summary.json':run/'nuts_gpu_summary.json'}
    for record in manifest['files']:
        path = replacements.get(record['snapshot'])
        if path:
            record.update(source=str(path.relative_to(ROOT)),sha256=sha(path),bytes=path.stat().st_size)
    manifest.update(origin='Secondary-inclusive SLB6 DA posterior; original SAP sectors and spectral assumptions retained.',
        posterior_model=str(run.relative_to(ROOT)),
        selection='Exclude all 40 primary and 36 secondary fitted +/-1-day windows before binning; retain uniform primary and secondary conjunction guards.',
        wd_spectrum='DA flux ratio from the joint fit; the negligible WD beaming coefficient retains the blackbody approximation.',
        preparation_source_sha256={str(p.relative_to(ROOT)):sha(p) for p in
            [Path(__file__),ROOT/'scripts/fitting/analyze_slb6_secondary.py',ROOT/'slb5_epochs/analyze.py']},
        sampling_source_sha256=summary['source_sha256'])
    (out/'input_sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(out/'input_sources.json',flush=True)


if __name__ == '__main__':
    main()

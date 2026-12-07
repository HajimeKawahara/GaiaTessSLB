"""Validate saved SLB6 NS-case products and write their independent evidence index."""
import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


ROOT = Path(__file__).resolve().parent
BASE = ROOT/'results/compact_pilot_20261207/tic382044802'
OUT = BASE/'joint_primary_epochs_ns'
WD = BASE/'joint_primary_epochs'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-log', type=Path, required=True)
    args = parser.parse_args()
    run = read(OUT/'nuts_gpu_ns_summary.json')
    report = read(OUT/'analysis/analysis.json')
    manifest = read(OUT/'input_manifest.json')
    definition = read(OUT/'fit_definition.json')
    preflight = read(OUT/'preflight.json')
    wd_report = read(WD/'nuts_gpu_primary_epochs_final_analysis/analysis.json')
    with np.load(OUT/'nuts_gpu_ns_samples.npz') as archive:
        samples = {k:archive[k].copy() for k in archive.files}
    checkpoints = [ast.literal_eval(line[len('CHUNK_DONE '):])
                   for line in args.run_log.read_text().splitlines()
                   if line.startswith('CHUNK_DONE ')]
    checks = {}
    checks['completed_gpu_run'] = run['status']=='complete' and run['runtime']['backend']=='gpu'
    checks['two_successive_passing_checkpoints'] = len(checkpoints)>=2 and all(
        x['diagnostics']['passes_scoped_thresholds'] for x in checkpoints[-2:])
    checks['checkpoint_matches_saved_result'] = checkpoints[-1]==run
    checks['preflight_13_passed'] = len(preflight['checks'])==13 and all(preflight['checks'].values())
    checks['sampling_sources_unchanged'] = all(sha(ROOT/k)==v for k,v in run['source_sha256'].items())
    checks['sampling_source_snapshots_match'] = all(sha(OUT/'source_snapshot'/k)==v for k,v in run['source_sha256'].items())
    checks['analysis_source_matches'] = sha(ROOT/'analyze_slb6_ns.py')==report['analysis_code_sha256']==sha(OUT/'analysis/analysis_source.py')
    checks['input_manifests_identical'] = manifest==read(WD/'input_manifest.json')
    checks['original_inputs_unchanged'] = all(sha(ROOT/k)==v for k,v in manifest['files'].items())
    checks['posterior_hash_matches_analysis'] = sha(OUT/'nuts_gpu_ns_samples.npz')==report['samples_sha256']
    keys = list(definition['parameter_specifications'])
    checks['twenty_parameters_without_temperatures'] = len(keys)==20 and not {'t1','t2'} & set(keys)
    checks['four_chains_with_all_retained_draws'] = all(samples[k].shape==(4,run['retained_per_chain']) for k in keys)
    checks['finite_saved_arrays'] = all(np.isfinite(v).all() for v in samples.values())
    checks['mass_prior_not_limited_to_wd_grid'] = definition['parameter_specifications']['m2']['upper']==3.
    checks['posterior_summary_reproduces'] = all(np.allclose(
        np.quantile(samples[r['parameter']],[.025,.16,.5,.84,.975]),
        [r[k] for k in ['p025','p16','median','p84','p975']],atol=1e-12,rtol=1e-12)
        for r in report['parameters'])
    checks['analysis_diagnostics_reproduced'] = all(run['diagnostics'][k]==v for k,v in report['diagnostics'].items())
    old = {r['parameter']:r for r in wd_report['parameters']+wd_report['derived']}
    new = {r['parameter']:r for r in report['parameters']+report['derived']}
    checks['comparison_matches_both_posteriors'] = all(
        all(row[f'{case}_{q}']==source[row['parameter']][q]
            for case,source in [('wd',old),('ns',new)] for q in ['median','p16','p84'])
        for row in report['comparison_with_wd'])
    counts = {}
    for name,want,observed,model,residual in [
        ('primary_points.csv',10877,'flux_ppm','model_ppm','residual_ppm'),
        ('epoch_rv_fit.csv',31,'velocity_kms','model_kms','residual_kms'),
        ('epoch_astrometry_fit.csv',77,'observed_orbital_al_mas','model_orbital_al_mas','residual_mas')]:
        with (OUT/'analysis'/name).open() as stream:rows=list(csv.DictReader(stream))
        counts[name]=len(rows)
        checks[name+'_rows_and_residuals'] = len(rows)==want and all(abs(
            float(r[observed])-float(r[model])-float(r[residual]))<1e-8 for r in rows)
    preserved = {}
    for path in ['mceg/evidence/20261207/tic382044802/joint_primary_epochs.json',
                 'mceg/evidence/20261208/tic382044802/figure_update.json']:
        record = read(ROOT/path)
        preserved.update(record['products_sha256'])
    checks['original_wd_and_manuscript_figure_products_unchanged'] = all(sha(ROOT/k)==v for k,v in preserved.items())
    validation = dict(target='TIC 382044802 / SLB6',all_passed=all(checks.values()),checks=checks,
                      selected_input_files=len(manifest['files']),unchanged_prior_product_files=len(preserved),
                      figure_table_rows=counts,
                      scope='Saved-product integrity, posterior-summary reproduction and numerical sampling checks. No physical-identity assessment or Bayes factor.')
    write(OUT/'validation.json',validation)
    if not validation['all_passed']:
        raise RuntimeError({k:v for k,v in checks.items() if not v})
    write(OUT/'checkpoint_history.json',checkpoints)
    log_dest=OUT/'sampling.log'
    if args.run_log.resolve()!=log_dest.resolve():shutil.copy2(args.run_log,log_dest)
    shutil.copy2(__file__,OUT/'source_snapshot/finalize_slb6_ns.py')
    products={str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    evidence=dict(target='TIC 382044802 / SLB6',case='NS / dark pointlike compact companion',
        recorded_utc=datetime.now(timezone.utc).isoformat(),status='Completed; scoped sampling diagnostics passed',
        data='Same 40 TESS primary windows / 10877 points, 31 Gaia epoch RVs, 681 AF CCDs / 77 transits as the WD case.',
        model_scope=definition['interpretation'],differences_from_wd=definition['differences_from_wd'],
        diagnostics=run['diagnostics'],chains=4,draws_per_chain=run['retained_per_chain'],runtime=run['runtime'],
        elapsed_seconds=run['elapsed_seconds'],comparison_with_wd=report['comparison_with_wd'],
        source_sha256=run['source_sha256'],analysis_source_sha256=report['analysis_code_sha256'],
        finalization_source_sha256=sha(__file__),products_sha256=products,
        validation=validation,mceg_scope='Separate evidence index only. No formal MCEG assessment, WD-preferred-model replacement or companion-identity promotion.',
        manuscript='This NS case has not been inserted into doc_SLB6.')
    target=ROOT/'mceg/evidence/20261208/tic382044802/ns_joint_primary_epochs.json'
    write(target,evidence)
    print(json.dumps(dict(validation=validation,index=str(target.relative_to(ROOT)),products=len(products)),indent=2))


if __name__=='__main__':main()

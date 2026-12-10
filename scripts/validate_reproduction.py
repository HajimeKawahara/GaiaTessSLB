"""Check adopted inputs, frozen model sources, and regenerated manuscript values."""
import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import tarfile
from pathlib import Path
import numpy as np
from scripts.common.source_layout import verify_sources

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / 'mceg/history/pre_reorganization_20261208'
SLB6 = ROOT / 'results/compact_pilot_20261207/tic382044802'
SLB5 = ROOT / 'results/full_sample/candidate_272090787'
REFERENCE = ROOT / 'data/reference/doc_slb6_20261208'
SECONDARY = ROOT / 'results/runs/slb6_secondary_DA_v4_20261208'
MEDIANS = ROOT / 'results/figure2_pointwise_medians_20261209'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check_hashes(files):
    return verify_sources(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--products', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    products = args.products.resolve()
    checks = {}
    snapshot = read(HISTORY / 'manifest.json')
    assert sha(HISTORY / 'source.tar.gz') == snapshot['archive_sha256']
    with tarfile.open(HISTORY / 'source.tar.gz') as archive:
        for name, digest in snapshot['files'].items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest, name
    checks['snapshot_files_verified'] = len(snapshot['files'])
    models = {name:digest for name,digest in snapshot['files'].items()
              if name.startswith(('joint_slb/', 'slc6/', 'slb5_epochs/')) or name in
              ('slb6_ns.py', 'slc6_parallel_ou.py', 'run_slb6_ns.py', 'extend_slc6.py')}
    checks['recorded_model_sources_verified'] = check_hashes(models)
    mapping = read(HISTORY / 'path_mapping.json')
    for item in mapping:
        assert item['before_sha256'] == snapshot['files'][item['old']]
        assert not (ROOT / item['old']).exists(), item['old']
        assert (ROOT / item['new']).is_file(), item['new']
    checks['relocated_scripts'] = sum('archive_member' not in r for r in mapping)
    checks['archived_utility_scripts'] = sum('archive_member' in r for r in mapping)
    for path in (ROOT / 'scripts').rglob('*.py'):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            modules = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
            for module in modules:
                if module and module.startswith('scripts.'):
                    target = ROOT / module.replace('.', '/')
                    assert target.with_suffix('.py').exists() or (target / '__init__.py').exists(), (path, module)
    checks['script_syntax_and_local_import_paths'] = True
    epoch = read(ROOT / 'mceg/evidence/20261208/tic272090787/epoch_refit.json')
    checks['slb5_frozen_artifacts'] = sum(check_hashes(epoch[k]) for k in
                                         ('inputs', 'products', 'execution_artifacts', 'analysis_sources'))
    for target, path in [('slb6_wd', SLB6 / 'joint_primary_epochs/nuts_gpu_primary_epochs_final_summary.json'),
                         ('slb6_ns', SLB6 / 'joint_primary_epochs_ns/nuts_gpu_ns_summary.json'),
                         ('slb5_wd', SLB5 / 'epoch_refit_20261208/full_DA/nuts_gpu_summary.json')]:
        checks[target + '_sampling_sources'] = check_hashes(read(path)['source_sha256'])
    checks['slb6_secondary_sampling_sources'] = check_hashes(read(SECONDARY / 'nuts_gpu_summary.json')['source_sha256'])
    for task in ('figure1', 'figure2', 'figure3', 'figure4', 'table1', 'pixels-slb5'):
        receipt = read(products / task / 'reproduction.json')
        assert receipt['task'] == task
        for name,digest in receipt['products_sha256'].items():
            assert sha(products / task / name) == digest, (task, name)
    checks['six_product_receipts'] = True
    sky = read(products / 'figure1/sky_context.json')
    original = read(SLB6 / 'prf_centroids_per_event/sky_context.json')
    for key in ('image_paths', 'input_sha256', 'centroid_records_sha256', 'acquisition_date_utc', 'sector_styles'):
        assert sky[key] == original[key], key
    for key in ('brightest_core_pixel_offset_arcsec', 'display_half_width_arcsec', 'tess_pixel_arcsec'):
        np.testing.assert_allclose(sky[key], original[key], atol=1e-10, rtol=0)
    checks['figure1_saved_events_and_sky'] = True
    for task, folder, stem in [
        ('figure2', MEDIANS / 'slb6', 'tic382044802_joint_fit_orbit_inset'),
        ('figure3', MEDIANS / 'slb5', 'tic272090787_joint_fit_pulsedip_epochs')]:
        for suffix in ('_sky.csv', '_sky_constraints.csv'):
            a=np.loadtxt(products / task / (stem+suffix), delimiter=',', skiprows=1)
            b=np.loadtxt(folder / (stem+suffix), delimiter=',', skiprows=1)
            np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
        checks[task + '_sky_orbit_and_constraints'] = True
    actual=read(products / 'table1/joint_system_parameters.json')
    expected=read(REFERENCE / 'tables/joint_system_parameters.json')
    from scripts.figures.table1 import secondary_summary
    secondary=secondary_summary()
    previous_rows=[row for row in actual['rows'] if row['parameter']!='cooling_age_Gyr']
    assert len(actual['rows'])==17 and len(previous_rows)==len(expected['rows'])==16
    for a,b in zip(previous_rows,expected['rows']):
        assert a['parameter']==b['parameter']
        assert all(a[k]==b[k] for k in ['label_tex','slb6_ns','slb6_ns_tex','slb5_wd','slb5_wd_tex'])
        assert a['slb6_wd']==secondary[a['parameter']]
    assert actual['catalogue_rows'] == expected['catalogue_rows']
    cells=list(csv.DictReader((products / 'table1/joint_system_parameters.csv').open()))
    oldcells=list(csv.DictReader((REFERENCE / 'tables/joint_system_parameters.csv').open()))
    assert len(cells)==21 and len(oldcells)==20
    assert cells[:4]==oldcells[:4]
    for cell,row in zip(cells[4:],actual['rows']):
        assert all(value==row[key] for key,value in cell.items())
    checks['table1_secondary_inclusive_wd_other_columns_preserved'] = True
    cooling_path=ROOT / 'results/followup/wd_cooling_age_20261209/cooling_age_summary.json'
    cooling=read(cooling_path)
    assert cooling['validation']['passed']
    assert actual['input_sha256'][str(cooling_path.relative_to(ROOT))]==sha(cooling_path)
    for name,digest in cooling['inputs_sha256'].items():
        assert sha(ROOT/name)==digest, name
    cooling_rows=[row for row in actual['rows'] if row['parameter']=='cooling_age_Gyr']
    assert len(cooling_rows)==1
    row=cooling_rows[0]
    assert row['label_tex']==r'$t_{\rm cool}$ (Gyr)'
    assert row['slb6_ns'] is None and row['slb6_ns_tex']==r'$\ldots$'
    for target,column,posterior in [
        ('SLB6','slb6_wd',SECONDARY/'nuts_gpu_samples.npz'),
        ('SLB5','slb5_wd',SLB5/'epoch_refit_20261208/full_DA/nuts_gpu_samples.npz')]:
        name=str(posterior.relative_to(ROOT))
        assert actual['input_sha256'][name]==cooling['inputs_sha256'][name]==sha(posterior)
        age=cooling['targets'][target]['cooling_age_Gyr']
        value=row[column]
        np.testing.assert_allclose(
            [value['median']-value['minus'],value['median'],value['median']+value['plus']],
            [age['p16'],age['median'],age['p84']],atol=1e-12,rtol=0)
    checks['table1_cooling_ages_and_input_hashes'] = True
    points=list(csv.DictReader((products / 'figure4/plotted_systems.csv').open()))
    baseline=list(csv.DictReader((SLB6 / 'period_mass_comparison/plotted_systems.csv').open()))
    updates=read(ROOT / 'data/reference/figure4_literature_updates_20261208.json')
    corrections={r['name']:r['values'] for r in updates['corrections']}
    assert len(baseline) == 3453 and len(points) == 3456
    assert len({r['name'] for r in points}) == len(points)
    for a,b in zip(points,baseline):
        if b['name'] == 'TIC 382044802':
            for field,key,stat in [('mwd_msun','m2','median'),('mms_msun','m1','median'),
                ('period_days','period','median'),('eccentricity','e','median'),
                ('periastron_equivalent_period_days','periastron_equivalent_period_days','median'),
                ('mwd_error_minus','m2','minus'),('mwd_error_plus','m2','plus'),
                ('period_error_minus','period','minus'),('period_error_plus','period','plus')]:
                assert float(a[field])==secondary[key][stat]
        elif b['name'] == 'TIC 272090787':
            assert float(a['mwd_msun']) == epoch['posterior']['m2']['median']
            assert float(a['period_days']) == epoch['posterior']['period']['median']
        else:
            b={**b, **corrections.get(b['name'], {})}
            for key in a:
                try: np.testing.assert_allclose(float(a[key]),float(b[key]),atol=1e-12,rtol=0)
                except ValueError: assert a[key] == b[key], (a['name'],key)
    for a,b in zip(points[len(baseline):],updates['additions']):
        for key,value in b.items():
            if isinstance(value,(int,float)):
                np.testing.assert_allclose(float(a[key]),value,atol=1e-12,rtol=0)
            else:
                assert a[key] == ('' if value is None else value), (a['name'],key)
    checks['figure4_updated_slb6_slb5_corrected_j1314_three_additions_and_3450_preserved_rows'] = True
    comparison=list(csv.DictReader((products / 'figure4/slb_comparison.csv').open()))
    previous=list(csv.DictReader((REFERENCE / 'figures/period_mass_slb_comparison.csv').open()))
    assert len(comparison)==len(previous)
    assert [p for p in comparison if p['name']!='TIC 382044802'] == [p for p in previous if p['name']!='TIC 382044802']
    checks['figure4_manuscript_highlighted_systems'] = True
    checks['slb5_pixel_field_preserved'] = read(products / 'pixels-slb5/field_stars.json') == read(SLB5 / 'prf_centroids/field_stars.json')
    assert checks['slb5_pixel_field_preserved']
    image_matches = {}
    for task, baseline_path, name in [
        ('figure1', SLB6/'prf_centroids_per_event', 'centroid_offsets_with_field.png'),
        ('figure2', MEDIANS/'slb6', 'tic382044802_joint_fit_orbit_inset.png'),
        ('figure3', MEDIANS/'slb5', 'tic272090787_joint_fit_pulsedip_epochs.png'),
        ('figure4', ROOT/'results/doc_slb6_slb5_20261208/period_mass', 'period_mass_updated.png'),
        ('pixels-slb5', SLB5/'prf_centroids', 'centroid_offsets_zoom.png')]:
        image_matches[task] = sha(products/task/name) == sha(baseline_path/name)
    report=dict(all_passed=True, checks=checks, png_byte_matches=image_matches,
        runtime={n:importlib.metadata.version(n) for n in ['numpy','scipy','matplotlib','astropy','jax','jaxoplanet','TESS_PRF']},
        scope='Saved-product reproduction and source/input integrity. No new HMC or full injection fits. PNG byte comparisons are informational across rendering environments.')
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()

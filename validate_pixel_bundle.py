"""Check the archived pixel bundle in a temporary, image-free checkout.

The optional TESS ZIP is a local transport fixture: it tests missing-image
recovery without claiming a fresh MAST download or rerunning the PRF fits.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT/'mceg/evidence/20261207/tic382044802'
MANIFEST = RECORDS/'pixel_bundle_manifest.json'
BASE = Path('results/compact_pilot_20261207/tic382044802')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-archive', type=Path, help='Original sector-1 TIC 382044802 TESSCut ZIP.')
    parser.add_argument('--output', type=Path, default=RECORDS/'pixel_bundle_validation.json')
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    tracked = set(subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines())
    checks = []
    for record in manifest['tracked_files']:
        assert record['path'] in tracked, record['path']
        assert sha(ROOT/record['path']) == record['sha256'], record['path']
    checks.append(dict(name='tracked_bundle_hashes', passed=True, files=len(manifest['tracked_files'])))
    for name in manifest['python_sources']:
        ast.parse((ROOT/name).read_text(), filename=name)
    checks.append(dict(name='python_sources_parse', passed=True, files=len(manifest['python_sources'])))
    assert not any(r['path'] in tracked for r in manifest['omitted_tess_fits'])
    checks.append(dict(name='large_tess_images_untracked', passed=True, files=len(manifest['omitted_tess_fits'])))
    with tempfile.TemporaryDirectory(prefix='gaiatess-pixels-') as temporary:
        checkout = Path(temporary)
        for record in manifest['tracked_files']:
            target = checkout/record['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/record['path'], target)
        assert not (checkout/'data/raw/tesscut').exists()
        env = {**os.environ, 'MPLCONFIGDIR': str(checkout/'mplconfig'),
               'GAIA_TESS_BATCH': 'compact_pilot_20261207', 'PYTHONPATH': str(checkout)}
        script = """
import archive

def no_network(*args, **kwargs):
    raise AssertionError('Offline plot unexpectedly requested a download')

archive.http = no_network
import plot_382044802_pixel_field
plot_382044802_pixel_field.main()
"""
        run = subprocess.run([sys.executable, '-c', script], cwd=checkout, env=env,
                             text=True, capture_output=True)
        assert run.returncode == 0, run.stdout+run.stderr
        figure = BASE/'prf_centroids_per_event/centroid_offsets_with_field.png'
        context = BASE/'prf_centroids_per_event/sky_context.json'
        assert sha(checkout/figure) == sha(ROOT/figure), 'Regenerated PNG differs from archived Figure 1'
        assert json.loads((checkout/context).read_text()) == json.loads((ROOT/context).read_text())
        checks.append(dict(name='figure1_offline_reproduction', passed=True,
                           png_sha256=sha(checkout/figure), sky_context_equal=True,
                           network=False, raw_tess_images=False))
        if args.image_archive:
            raw = next(r for r in manifest['omitted_tess_fits'] if r['sector'] == 1)
            fixture = args.image_archive.resolve()
            assert fixture.is_file(), fixture
            env['PIXEL_ZIP_FIXTURE'] = str(fixture)
            env['PIXEL_EXPECTED_FITS_SHA256'] = raw['sha256']
            script = """
import csv, hashlib, json, os, shutil
from pathlib import Path
import numpy as np
import pixel_vet

base = Path('results/compact_pilot_20261207/tic382044802')
event = next(r for r in csv.DictReader((base/'all_predicted_pulses.csv').open()) if int(r['sector']) == 1)
key = event['event_id']
cache = pixel_vet.PIX/(key+'.json')
arrays = pixel_vet.PIX/(key+'.npz')
old = json.loads(cache.read_text())
assert old['complete'] and not (pixel_vet.ROOT/old['cutout_path']).exists()
with np.load(arrays) as data:
    expected = {k:data[k].copy() for k in data.files}
calls = []

def local_download(url, output, **kwargs):
    assert url == old['url']
    calls.append(url)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(os.environ['PIXEL_ZIP_FIXTURE'], output)
    return {'http_status':'200', 'curl_exit':0}

pixel_vet.http = local_download
restored = pixel_vet.inspect(event)
assert len(calls) == 1
assert hashlib.sha256((pixel_vet.ROOT/restored['cutout_path']).read_bytes()).hexdigest() == os.environ['PIXEL_EXPECTED_FITS_SHA256']
assert pixel_vet.inspect(event) == restored
arrays.unlink()
assert pixel_vet.inspect(event) == restored
assert arrays.exists() and len(calls) == 1
with np.load(arrays) as data:
    assert set(data.files) == set(expected)
    for key in data.files:
        np.testing.assert_allclose(data[key], expected[key], rtol=1e-12, atol=1e-12, equal_nan=True)
"""
            run = subprocess.run([sys.executable, '-c', script], cwd=checkout, env=env,
                                 text=True, capture_output=True)
            assert run.returncode == 0, run.stdout+run.stderr
            checks.append(dict(name='missing_fits_and_npz_cache_recovery', passed=True,
                               sector=1, fixture_sha256=sha(fixture), fits_sha256=raw['sha256'],
                               arrays_agree_rtol=1e-12, arrays_agree_atol=1e-12,
                               fresh_archive_download=False))
    packages = ['numpy', 'scipy', 'astropy', 'matplotlib', 'TESS_PRF', 'beautifulsoup4', 'requests']
    report = dict(scope='Tracked inputs, offline Figure 1 regeneration, and optional local-fixture cache recovery; not a new PRF refit.',
                  manifest_sha256=sha(MANIFEST), validator_sha256=sha(Path(__file__)),
                  python=sys.version, packages={p:importlib.metadata.version(p) for p in packages},
                  checks=checks, passed=all(c['passed'] for c in checks))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'], checks=len(checks), output=str(args.output))))


if __name__ == '__main__':
    main()

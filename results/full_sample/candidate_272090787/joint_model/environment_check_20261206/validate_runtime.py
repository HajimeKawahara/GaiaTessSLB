"""Run existing validation without overwriting the transferred receipts."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import unittest

root = Path('/home/kawahara/GaiaTessSLB')
sys.path.insert(0, str(root))
out = root / 'results/full_sample/candidate_272090787/joint_model/environment_check_20261206'
out.mkdir(exist_ok=True)
started = time.monotonic()
import jax
from joint_slb import test_jax_model, test_jax_likelihood
from joint_slb.data import load_data

files = [root / p for p in (root / 'nuts_transfer_files.txt').read_text().splitlines() if p.strip()]
baseline = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
report = {
    'scope': 'Current host GPU compatibility and existing numerical tests; not posterior convergence.',
    'python': sys.version,
    'python_executable': sys.executable,
    'platform': platform.platform(),
    'versions': {name: importlib.metadata.version(name) for name in [
        'numpy', 'scipy', 'astropy', 'matplotlib', 'jax', 'jaxlib',
        'jax-cuda12-plugin', 'jax-cuda12-pjrt', 'jaxoplanet', 'numpyro', 'equinox']},
    'environment_strategy': 'Project .venv-nuts inherits existing system packages; only jaxoplanet 0.2.0 installed locally. This differs from requirements.txt.',
    'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.free,driver_version', '--format=csv,noheader'], text=True).strip(),
    'jax_devices': [str(d) for d in jax.devices()],
    'jax_backend': jax.default_backend(),
    'jax_enable_x64': jax.config.jax_enable_x64,
    'available_cpu_threads': len(os.sched_getaffinity(0)),
    'disk_free_bytes': shutil.disk_usage(root).free,
    'transfer_file_count': len(files),
    'transfer_total_bytes': sum(p.stat().st_size for p in files),
    'transfer_sha256_before_validation': baseline,
}
assert jax.default_backend() == 'gpu', report['jax_devices']
print('RUNTIME', json.dumps({k: report[k] for k in ['python_executable', 'versions', 'gpu', 'jax_devices', 'jax_enable_x64']}), flush=True)
loads = []
for other in [False, True]:
    data = load_data(include_other=other, write_manifest=False)
    loads.append({'include_other': other, **{k: data['manifest'][k] for k in ['event_count', 'photometry_points', 'rv_points']}})
report['data_loads'] = loads
print('DATA', json.dumps(loads), flush=True)
suite = unittest.TestSuite([
    unittest.defaultTestLoader.loadTestsFromTestCase(test_jax_model.JaxForwardValidation),
    unittest.defaultTestLoader.loadTestsFromTestCase(test_jax_likelihood.JaxLikelihoodValidation),
])
test_started = time.monotonic()
result = unittest.TextTestRunner(verbosity=2).run(suite)
report.update(
    tests_run=result.testsRun,
    tests_passed=result.wasSuccessful(),
    failures=[{'test': str(t), 'traceback': tb} for t, tb in result.failures],
    errors=[{'test': str(t), 'traceback': tb} for t, tb in result.errors],
    forward_metrics=test_jax_model.METRICS,
    likelihood_metrics=test_jax_likelihood.METRICS,
    validation_elapsed_seconds=time.monotonic() - test_started,
    total_elapsed_seconds=time.monotonic() - started,
    transferred_files_changed=[name for name, digest in baseline.items() if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest],
)
(out / 'runtime_validation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('RESULT', json.dumps({k: report[k] for k in ['tests_run', 'tests_passed', 'validation_elapsed_seconds', 'transferred_files_changed']}), flush=True)
raise SystemExit(0 if result.wasSuccessful() else 1)

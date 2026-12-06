"""Execute the existing NUTS entry point, keeping historical receipts intact."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

root = Path('/home/kawahara/GaiaTessSLB')
sys.path.insert(0, str(root))
out = root / 'results/full_sample/candidate_272090787/joint_model/environment_check_20261206'
out.mkdir(exist_ok=True)
started = time.monotonic()
import numpy as np
import jax
from joint_slb import jax_fit
from joint_slb.fit import KEYS, SPECS

assert jax.default_backend() == 'gpu', jax.devices()
original_loader = jax_fit.load_data
def read_only_loader(**kwargs):
    return original_loader(**kwargs, write_manifest=False)
jax_fit.load_data = read_only_loader
sys.argv = [
    'joint_slb.jax_fit', '--warmup', '20', '--samples', '20', '--chains', '1',
    '--max-tree-depth', '4', '--target-accept', '0.9', '--smoke', '--no-progress',
    '--output', str(out / 'nuts_gpu_smoke'),
]
print('DEVICE', jax.devices(), flush=True)
jax_fit.main()
wall = time.monotonic() - started
summary_path = out / 'nuts_gpu_smoke_summary.json'
sample_path = out / 'nuts_gpu_smoke_samples.npz'
summary = json.loads(summary_path.read_text())
with np.load(sample_path) as draws:
    finite = all(np.isfinite(draws[key]).all() for key in KEYS)
    bounds = all(np.all((draws[key] >= SPECS[key][2]) & (draws[key] <= SPECS[key][3])) for key in KEYS)
    energy_finite = bool(np.isfinite(draws['diagnostic_potential_energy']).all())
    nsteps = draws['diagnostic_num_steps']
    report = {
        'scope': 'Current host GPU real-data NUTS execution only; a short run cannot establish posterior convergence.',
        'jax_devices': [str(d) for d in jax.devices()],
        'jax_enable_x64': jax.config.jax_enable_x64,
        'warmup': summary['warmup'], 'samples_per_chain': summary['samples_per_chain'],
        'chains': summary['chains'], 'parameters': len(KEYS),
        'finite_parameter_draws': bool(finite), 'finite_energies': energy_finite,
        'all_parameter_bounds_satisfied': bool(bounds),
        'divergences': summary['divergences'],
        'tree_depth_limit_hits': summary['tree_depth_limit_hits'],
        'mean_accept_probability': summary['mean_accept_probability'],
        'retained_num_steps_min': int(nsteps.min()), 'retained_num_steps_max': int(nsteps.max()),
        'sampler_elapsed_seconds': summary['elapsed_seconds'],
        'total_wall_seconds_including_import_and_initial_gradient_compilation': wall,
        'posterior_convergence_established': False,
        'versions': {name: importlib.metadata.version(name) for name in ['jax', 'jaxlib', 'jaxoplanet', 'numpyro']},
        'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [summary_path, sample_path]},
    }
baseline = json.loads((out / 'runtime_validation.json').read_text())['transfer_sha256_before_validation']
report['transferred_files_changed'] = [name for name, digest in baseline.items() if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest]
report['passed'] = bool(finite and energy_finite and bounds and not report['transferred_files_changed'])
(out / 'nuts_gpu_smoke_validation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('VALIDATION', json.dumps(report), flush=True)
raise SystemExit(0 if report['passed'] else 1)

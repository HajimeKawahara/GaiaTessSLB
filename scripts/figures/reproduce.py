"""Reproduce the adopted manuscript assets from saved results, without refitting."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ('figure1', 'figure2', 'figure3', 'figure4', 'table1', 'pixels-slb5')


def copy_inputs(source, destination, names):
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(source / name, destination / name)


def reproduce(task, out):
    if task == 'figure1':
        from scripts.figures import plot_382044802_pixel_field as figure
        from scripts.pixels import inspect_382044802_event_centroids as pixels
        source = figure.OUT
        copy_inputs(source, out, [p.name for p in sorted(source.glob('primary_*.json'))])
        figure.OUT = pixels.OUT = out
        figure.main()
    elif task == 'figure2':
        from scripts.figures import plot_slc6_orbit_inset as figure
        source = figure.DEST
        names = ['analysis.json', 'joint_fit_pulsedip.json', 'joint_fit_primary_points.csv',
                 'joint_fit_primary_bins.csv', 'joint_fit_pulsedip_components.csv',
                 'epoch_astrometry_fit.csv', 'epoch_rv_fit.csv', 'joint_fit_model_bands.npz']
        copy_inputs(source, out, names)
        figure.DEST = out
        figure.main()
    elif task == 'figure3':
        from scripts.figures import slb5_orbit_inset as figure
        copy_inputs(figure.OUT, out, [figure.STEM + suffix for suffix in
                    ('.json', '_sky_display.npz', '_sky.csv', '_sky_constraints.csv')])
        figure.OUT = out
        figure.plot()
    elif task == 'figure4':
        from scripts.figures.period_mass import generate
        generate(out)
    elif task == 'table1':
        from scripts.figures.table1 import generate
        generate(out)
    elif task == 'pixels-slb5':
        from scripts.pixels import finish_centroid_checks as pixels
        source = pixels.OUT
        rows = [json.loads(p.read_text()) for p in sorted(source.glob('*_s[0-9][0-9][0-9][0-9].json'))]
        if len(rows) != 17 or sum(len(r['mocks']) for r in rows) != 1139:
            raise ValueError('Unexpected SLB5 pixel sample')
        copy_inputs(source, out, [r['event_id'] + '.npz' for r in rows])
        pixels.OUT = out
        pixels.figures(rows, json.loads((source / 'field_stars.json').read_text()))
    products = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(out.iterdir()) if p.is_file() and p.name != 'reproduction.json'}
    (out / 'reproduction.json').write_text(json.dumps(dict(
        task=task, mode='Saved-result reproduction; no downloads or posterior sampling.',
        products_sha256=products), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('all',) + TASKS, nargs='?', default='all')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'results/reproduced')
    args = parser.parse_args()
    out = args.outdir.resolve()
    if not out.is_relative_to(ROOT / 'results'):
        parser.error('--outdir must be a new directory beneath this repository\'s results/')
    if out.exists():
        parser.error(f'Output already exists: {out}; choose a new --outdir')
    if args.task == 'all':
        out.mkdir(parents=True)
        for task in TASKS:
            subprocess.run([sys.executable, '-m', 'scripts.figures.reproduce', task,
                            '--outdir', str(out / task)], cwd=ROOT, check=True)
    else:
        out.mkdir(parents=True)
        reproduce(args.task, out)
    print(f'Reproduced {args.task}: {out}', flush=True)


if __name__ == '__main__':
    main()

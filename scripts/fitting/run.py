"""Run one of the three adopted fits in a separate results directory."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def configure(case, out):
    """Redirect execution outputs while retaining the frozen model and input paths."""
    if case == 'slb6-wd':
        from slc6 import data, run
        original = data.OUT
        data.OUT = run.OUT = out
        for name in ('parallel_ou_benchmark.json', 'initial_metric.npz', 'initial_metric.json'):
            if not (out / name).exists():
                shutil.copy2(original / name, out / name)
        return run, ['--output', 'nuts', '--samples', '3750', '--parallel-ou',
                     '--fixed-metric', '--target-accept', '0.95',
                     '--initial-metric', str(out / 'initial_metric.npz')]
    if case == 'slb6-ns':
        from slc6 import ns
        from scripts.fitting import run_slb6_ns as run
        ns.OUT = out
        return run, []
    from slb5_epochs import data, run
    # Import the likelihood first: its validated atmosphere grid remains a frozen input.
    data.OUT = run.OUT = out
    return run, ['--case', 'full_DA']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['slb6-wd', 'slb6-ns', 'slb5-wd'])
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args, extra = parser.parse_known_args()
    if any(option.split('=')[0] in ('--case', '--output') for option in extra):
        parser.error('The case and output prefix are selected by this entry point')
    out = args.outdir.resolve()
    if not out.is_relative_to(ROOT / 'results/runs') or out == ROOT / 'results/runs':
        parser.error('--outdir must be a case directory beneath results/runs/')
    if args.resume:
        if args.case == 'slb6-wd':
            parser.error('SLB6 WD continuation uses python -m scripts.fitting.extend_slc6')
        record = json.loads((out / 'run_request.json').read_text())
        if record['case'] != args.case:
            parser.error('Cannot resume a different model case')
    elif out.exists():
        parser.error('Output already exists; choose a new --outdir or use --resume')
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        (out / 'run_request.json').write_text(json.dumps(dict(case=args.case,
            entry_point='scripts.fitting.run', extra_arguments=extra,
            entry_point_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2) + '\n')
    run, defaults = configure(args.case, out)
    if args.resume:
        defaults.append('--resume')
    sys.argv = [run.__file__, *defaults, *extra]
    run.main()


if __name__ == '__main__':
    main()

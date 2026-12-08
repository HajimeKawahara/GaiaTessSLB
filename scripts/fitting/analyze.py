"""Analyze a completed run created by scripts.fitting.run."""
import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    out = args.run_directory.resolve()
    case = json.loads((out / 'run_request.json').read_text())['case']
    if case == 'slb6-wd':
        from scripts.fitting import analyze_slc6 as analysis
        analysis.OUT = out
        sys.argv = [analysis.__file__, '--prefix', 'nuts']
    elif case == 'slb6-ns':
        from slc6 import ns
        from scripts.fitting import analyze_slb6_ns as analysis
        ns.OUT = out
        sys.argv = [analysis.__file__]
    elif case == 'slb5-wd':
        from slb5_epochs import analyze as analysis
        analysis.OUT = out
        sys.argv = [analysis.__file__, '--case', 'full_DA']
    else:
        raise ValueError(f'Unknown fit case: {case}')
    analysis.main()


if __name__ == '__main__':
    main()

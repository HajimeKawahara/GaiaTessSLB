"""Keep the original cadence mask, and report an entirely masked sector.

Some of the wider audit targets have no stable cadences in one sector.
Mark this as an unusable sector before computing the cadence grid.
This calls the frozen survey modules without changing their files.
"""
import argparse
from unittest.mock import patch

from . import prf, clock_test, draw_check

original = prf.measure


def measure(series,*args,**kwargs):
    if len(series.t)==0:
        raise ValueError('No cadences survive the displacement filter')
    return original(series,*args,**kwargs)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('clock','draw'))
    parser.add_argument('keys',nargs='+')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    operation = clock_test.run if args.mode=='clock' else draw_check.check
    with patch.object(prf,'measure',measure):
        for key in args.keys:
            operation(key,'primary',args.smoke)


if __name__ == '__main__':
    run()

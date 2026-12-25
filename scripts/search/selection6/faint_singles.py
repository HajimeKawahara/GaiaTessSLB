"""Faint isolated events with a numerically zero fitted reference.

One S38 scene for TIC 394400967 has a positive NNLS coefficient at the
roundoff level. Scaling the motion terms by its reciprocal destroys the
rank of the extraction design in floating point. Retain the failed
reference and measure the alternative reference fit and apertures.
"""
import argparse
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np


def check_reference(a):
    # Values below the roundoff scale of summing a field cannot normalize it.
    floor = np.finfo(float).eps*np.sum(abs(a.ref))
    if not np.isfinite(a.level) or a.level<=floor:
        raise ValueError('zero reference at field precision')


@contextmanager
def supported():
    from . import crowded, faint_positions, long_stability, prf
    normal = prf.scene
    alternate = crowded.offsets

    def scene(a,rows):
        normal(a,rows)
        check_reference(a)

    def offsets(a,rows,limit):
        alternate(a,rows,limit)
        check_reference(a)

    with patch.object(prf,'scene',scene), patch.object(crowded,'offsets',offsets), \
         patch.object(long_stability,'remote',faint_positions.remote):
        yield


def run(stage,smoke):
    from . import extension_singles as singles
    singles.configure('faint')
    from . import extension_fields as fields
    with supported():
        if stage=='singles':
            with patch.object(singles,'configure'):
                singles.run('faint',False,smoke,False,[])
        else:
            with patch.object(fields,'configure'):
                fields.run('faint',smoke,False)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['singles','fields'])
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

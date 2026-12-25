"""Measure every candidate minor-planet trajectory in an additional sample.

The main sample has separate measurements for center-time coincidences.
Here include all center or window matches. A blank measurement remains a
coverage gap. Consistency of the ephemeris and image times is checked by
the same code as for the main survey.
"""
import argparse
from collections import defaultdict
from unittest.mock import patch

from .extension_singles import configure


def hits(base):
    from .overview import rows
    groups=defaultdict(list)
    for r in rows(base/'moving_objects.csv.gz'):
        if r['window_hit']=='True' or r['center_hit']=='True':
            groups[r['sample_test'],r['event_id'],r['query_sha256']].append(r)
    return groups


def run(sample,smoke,download,approximate,passes):
    configure(sample)
    from . import CAT,swept_tracks
    assert CAT.name==sample
    with patch.object(swept_tracks,'selected',hits):
        swept_tracks.run(smoke,False,approximate,download,passes)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sample',choices=['faint','edge'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--approximate',action='store_true')
    cli.add_argument('--passes',type=int,default=8)
    run(**vars(cli.parse_args()))

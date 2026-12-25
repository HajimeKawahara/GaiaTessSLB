"""Run the same TESS footprint checks for the final 380-source extension.

Include four reference stars solely to validate the focal plane projection.
Use only boundary targets for the gap census and new photometry.
"""
import argparse
import csv
import gzip
from unittest.mock import patch

from . import ROOT,load,sha


def field(stage,workers,smoke):
    from .edge_context import paths
    paths()
    from .edge_audit import activate
    activate()
    from . import OUT,CAT,footprint
    from .roster import records
    original = ROOT/'results/selection6_search_20261223/footprint'
    assert not smoke or stage in ('series','search')
    if stage=='project':
        selected = list(records(CAT/'targets.csv'))
        controls = [r for r in records(CAT.parent/'targets.csv') if r['control_tic']]
        joined = selected+controls
        assert len(controls)==4 and len(joined)==len({r['source_id'] for r in joined})==384
        with patch.object(footprint,'catalog',return_value=joined):
            footprint.project(workers,False)
        wanted = {r['source_id'] for r in controls}
        def positions(base):
            path = base/'projected.csv.gz'
            assert sha(path)==load(base/'projection.json')['sha256']
            with gzip.open(path,'rt') as f:
                return {(r['source_id'],r['sector'],r['camera'],r['ccd'])
                        for r in csv.DictReader(f) if r['source_id'] in wanted}
        expected = positions(original)
        assert positions(OUT/'footprint')==expected and expected
        print('Matching control pointings',len(expected))
    elif stage=='assess':
        footprint.assess('edge',False)
    elif stage=='cubes':
        from . import field_cubes,field_margin
        field_cubes.run('main',workers,5,0)
        field_margin.run('main',workers)
    elif stage=='series':
        from . import field_series
        field_series.run('main',smoke,workers,0)
    elif stage=='search':
        from . import field_search
        field_search.run('main',smoke,workers,0,False)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['project','assess','cubes','series','search'])
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',action='store_true')
    field(**vars(cli.parse_args()))

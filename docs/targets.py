"""Collect only the public inputs for the local pulse atlas."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results'
P = R / 'compact_remaining_20261210'
S = R / 'selection3_search_20261212'
L = R / 'lc_lookalikes_20261212'
CACHE = R / 'pulse_catalog_20261213'
INPUT = ROOT / 'catalogs/lc_lookalikes/false_positives.csv'
SLB = {'272090787': 'SLB5', '382044802': 'SLB6'}
VARIABLE = {'70983169': 'Heartbeat-like', '143150847': 'Heartbeat candidate',
            '20227700': 'Eclipsing binary', '233126177': 'Eclipse candidate'}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def selection12():
    """Use the manuscript search channel, including the faint WD extension."""
    rows = read(P/'prior_assessed_status.csv') + read(P/'targets.csv')
    return {r['source_id']: {'': 1, 'WD': 1, 'NS_BH': 2}[r['mode']] for r in rows}


def stars():
    channels = selection12()
    wanted = set(SLB) | set(VARIABLE) | {r['tic_id'] for r in read(INPUT)}
    result = {}
    for path in (R/'all_assessed_status.csv', P/'tess_matches.csv', S/'tess_matches.csv'):
        for r in read(path):
            tic = r['tic_id']
            if tic in wanted:
                assert tic not in result
                r['selection'] = 3 if path.parent == S else channels[r['source_id']]
                result[tic] = r
    assert set(result) == wanted, wanted-set(result)
    return result

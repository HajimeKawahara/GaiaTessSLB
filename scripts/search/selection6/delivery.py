"""Assemble the catalog and attach the original selection numbers.

Keep the signed, immutable survey inputs and the early WD/NS_BH ranking
codes. Use the search batches for per-selection summaries and labels.
"""
import argparse
from collections import Counter, defaultdict
import csv
from contextlib import contextmanager
import gzip
import io

from . import CAT, OUT, dump, load
from . import catalog
from .roster import records


@contextmanager
def output(path, compressed):
    if compressed:
        with gzip.GzipFile(filename='', fileobj=path, mode='wb', mtime=0) as z, \
             io.TextIOWrapper(z, newline='') as stream:
            yield stream
    else:
        with io.TextIOWrapper(path, newline='') as stream:
            yield stream


def annotate(path, lookup, visit):
    # Rewrite only the newly assembled release. Leave the trial inputs intact.
    compressed = path.suffix == '.gz'
    op = gzip.open if compressed else open
    tmp = path.with_suffix(path.suffix + '.tmp')
    with op(path, 'rt', newline='') as f, tmp.open('wb') as dst, output(dst, compressed) as out:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        fields.insert(fields.index('prior') + 1, 'previous_selection')
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        for row in reader:
            sid = row['source_id']
            code, campaign = lookup.get(sid, ('0','0'))
            assert row['prior'] == code, (sid, row['prior'], code)
            row['previous_selection'] = campaign
            if visit:
                visit(row)
            writer.writerow(row)
    tmp.replace(path)


def counts(row):
    """Restore only booleans and integer fields for catalog.summary."""
    for k, v in row.items():
        if v in ('True', 'False'):
            yield k, v == 'True'
        elif v.isdigit() and not k.endswith(('_id','tic')):
            yield k, int(v)
        else:
            yield k, v


def attach(root, smoke):
    lookup = {r['source_id']:(r['prior'], r['previous_selection']) for r in records(CAT/'history.csv')}
    items = defaultdict(list)
    groups = defaultdict(Counter)

    def event(row):
        # These are the only two event columns consumed by catalog.summary.
        if row['previous_selection'] != '0':
            items[row['source_id']].append(dict(priority=row['priority'], rv_outcome=row['rv_outcome']))

    def star(row):
        sel = row['previous_selection']
        if sel != '0':
            events = items.pop(row['source_id'], [])
            groups['selection_' + sel].update(catalog.summary(dict(counts(row)), events))

    for file in ['events.csv.gz','coverage.csv','review.csv','repeated.csv','controls.csv'] + (
            [] if smoke else ['bh45.csv']):
        visit = {'events.csv.gz':event, 'coverage.csv':star}.get(file)
        annotate(root / file, lookup, visit)
    assert not items
    data = load(root / 'summary.json')
    previous = Counter(data['groups']['previous_list'])
    assert sum(groups.values(), Counter()) == previous
    for n in range(1, 6):
        key = 'selection_' + str(n)
        old = data['groups'].pop(key, {})
        if n >= 3:
            assert Counter(old) == groups[key]
        data['groups'][key] = groups[key]
    data['historical_column'] = 'previous_selection'
    dump(root / 'summary.json', data)
    print('By original campaign', {k:v['targets'] for k,v in groups.items()})


def run(smoke=False):
    catalog.run(smoke)
    attach(OUT/'smoke/catalog' if smoke else catalog.CAT, smoke)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))

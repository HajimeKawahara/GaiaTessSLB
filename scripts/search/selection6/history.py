"""Reconcile the original search batches and construct a previous-trigger index.

The early ranking code on a survey row (prior=1 for WD or 2 for NS_BH)
does not by itself distinguish the two historical campaigns. Preserve it.
Derive the actual selection from the archived batches. No previous decision
enters the Selection 6 search, its cuts, or its reading order.
"""
import argparse
from collections import Counter, defaultdict

from . import CAT, OUT, ROOT, dump
from .catalog import write
from .prior import baseline, LEDGERS
from .roster import index, records

DIRECTORY = OUT / 'history'
# The review tables cover a subset of screen entries in Selections 2–5.
S12, PILOT, P2, D2, S3, P3, R3, T4, RS4, RP4, T5, LATE, RS5, RP5, S2 = [
    ROOT / p for p in (
        'catalogs/selection12_singles/review.csv',
        'results/compact_pilot_20261207/periodic_vetting.csv',
        'results/compact_remaining_20261210/screen007/periodic_metrics.csv',
        'results/compact_remaining_20261210/status007/trigger_disposition.csv',
        'results/selection3_search_20261212/screen/single_metrics.csv',
        'results/selection3_search_20261212/screen/periodic_metrics.csv',
        'catalogs/selection3_singles/review.csv',
        'results/selection4_search_20261213/screen/triggers.csv',
        'catalogs/selection4_review/singles.csv',
        'catalogs/selection4_review/periodic.csv',
        'results/selection5_search_20261219/screen/triggers.csv',
        'results/selection5_search_20261219/late/triggers.csv',
        'catalogs/selection5/singles.csv',
        'catalogs/selection5/periodic_review/all.csv',
        'results/compact_remaining_20261210/screen007/single_metrics.csv',
    )
]


def original():
    # The first ledger includes the 150 pilot targets of Selection 2.
    first = {r['source_id'] for r in records(ROOT / LEDGERS[0])
             if r['batch'] != 'compact_pilot_20261207'}
    history = {}
    for key, record in baseline().items():
        sid = str(key)
        code = record['prior']
        selected = (1 if sid in first else 2) if code in (1, 2) else code
        history[sid] = dict(source_id=sid, previous_selection=selected, **record)
    count = Counter(r['previous_selection'] for r in history.values())
    used = Counter(r['previous_selection'] for r in history.values() if r['prior_searched'])
    assert count == {1:3829, 2:10718, 3:2122, 4:61079, 5:18765}
    assert used == {1:3762, 2:10582, 3:2089, 4:60157, 5:18464}
    for selection, expected in [(1,24090),(2,66258)]:
        assert sum(r['prior_searched'] for r in history.values()
                   if r['previous_selection'] == selection) == expected
    return history


def triggers():
    """Yield search coordinates and the most recent tabulated assessment, if any."""
    # S1 and the S2 pilot have complete single-trigger review tables.
    early = index(S12, 'event_id')
    for key, r in early.items():
        if r['batch'] != 'compact_remaining_20261210':
            yield int(r['selection']), 'single', r, r
    for r in records(PILOT):
        yield 2, 'periodic', r, dict(disposition=r['vetting'], pattern=r['vetting_category'])
    # Completed S2 screen, including the three corrected periodic rows.
    status = index(D2, 'event_id')
    for kind, path in [('single', S2), ('periodic', P2)]:
        for r in records(path):
            k = r['event_id'] if kind == 'single' else r['source_id']
            prior = status.pop(k)
            assert prior['source_id'] == r['source_id'] and prior['kind'] == kind
            label = early.get(k)
            if not label and prior['manual_review'] == 'True':
                label = prior
            yield 2, kind, r, label
    assert not status
    single = index(R3, 'event_id')
    for r in records(S3):
        yield 3, 'single', r, single.pop(r['event_id'], None)
    assert not single
    for r in records(P3):
        yield 3, 'periodic', r, None
    # Use the primary S5 fold review. Alternate fits do not add new triggers.
    for sel, paths, reviews in [(4, (T4,), (RS4, RP4)), (5, (T5,LATE), (RS5, RP5))]:
        annotations = {k:v for p in reviews for k,v in index(p, 'event_id').items()}
        for path in paths:
            for r in records(path):
                yield sel, r['kind'], r, annotations.pop(r['event_id'], None)
        assert not annotations


def tabulate(history, selected):
    seen = set()
    counts = defaultdict(Counter)
    for sel, kind, r, note in triggers():
        sid = r.get('gaia_dr4_source_id') or r['source_id']
        if sid not in selected:
            continue
        tic = r['tic_id']
        star = history[sid]
        assert star['previous_selection'] == sel and star['prior_searched'] > 0, (sid, sel)
        assert star['prior_tic'] == tic, (sid, tic, star['prior_tic'])
        if note:
            if 'tic_id' in note:
                assert note['tic_id'] == tic
            if 'source_id' in note or 'gaia_dr4_source_id' in note:
                assert (note.get('source_id') or note['gaia_dr4_source_id']) == sid
        note = note or {}
        periodic = kind == 'periodic'
        assert periodic or kind == 'single'
        k = r.get('event_id') or sid + '_periodic'
        assert k not in seen, k
        seen.add(k)
        counts[sid][kind] += 1
        if note:
            counts[sid]['tabulated'] += 1
        yield dict(source_id=sid, previous_selection=sel, prior_tic=tic,
                   old_event_id=k, kind=kind, sector='' if periodic else int(r['sector']),
                   old_btjd=float(r['center_btjd']), old_width_days=float(r['duration_days']),
                   old_period_days=float(r['period_days']) if periodic else '',
                   old_review_id=note.get('review_id') or note.get('fold_index', ''),
                   old_disposition=note.get('disposition', ''),
                   old_pattern=note.get('pattern') or note.get('visual') or note.get('screen',''),
                   old_priority=r.get('review_priority',''))
    # The original S4 screen predates the completion of 31 rows. None of
    # these rows is in the selected overlap. Verify the actual per-star totals.
    for p in LEDGERS[4:]:
        for a in records(ROOT / p):
            k = a['source_id']
            if k in selected:
                assert counts[k]['single'] == int(a['singles']), k
                assert counts[k]['periodic'] == int(a['periodic']), k
    for sid in selected & history.keys():
        r = counts[sid]
        history[sid].update(old_singles=r['single'], old_periodic=r['periodic'],
                            with_table_label=r['tabulated'])


def run(smoke=False):
    history = original()
    overlap = index(CAT / 'prior_overlap.csv')
    selected = {r['source_id'] for r in records(CAT / 'targets.csv')}
    assert len(history.keys() & selected) == 28475 and len(overlap) == 40313
    for sid, r in history.items():
        item = overlap.get(sid, {})
        if item:
            assert item['prior'] == str(r['prior'])
            assert item['prior_searched'] == str(r['prior_searched'])
            assert item['prior_tic'] == r['prior_tic']
            assert (item['in_selection6'] == 'True') == (sid in selected)
        else:
            assert sid not in selected
        r.update(in_openorbit=bool(item), in_selection6=sid in selected,
                 period_days=item.get('period_days',''), relative_change=item.get('relative_change',''))
    assert overlap.keys() <= history.keys()
    events = sorted(tabulate(history, selected), key=lambda e:(int(e['source_id']),e['old_event_id']))
    stars = sorted(history.values(), key=lambda r:int(r['source_id']))
    totals = {}
    for group in range(6):
        rows = [r for r in stars if not group or r['previous_selection'] == group]
        subsample = [r for r in rows if r['in_selection6']]
        counts = dict(previous=len(rows), openorbit=sum(r['in_openorbit'] for r in rows),
                      selected=len(subsample), prior_photometry=sum(r['prior_searched'] > 0 for r in subsample),
                      prior_triggers=sum(bool(r['old_singles'] or r['old_periodic']) for r in subsample),
                      prior_singles=sum(r['old_singles'] for r in subsample),
                      prior_periodic=sum(r['old_periodic'] for r in subsample),
                      tabulated=sum(r['with_table_label'] for r in subsample))
        totals[str(group)] = counts
        print(group, counts)
    assert totals['0']['prior_photometry'] == 28030
    assert len(events) == 37335
    assert sum(bool(e['old_disposition']) for e in events) == totals['0']['tabulated']
    root = OUT / 'smoke/history' if smoke else DIRECTORY
    root.mkdir(exist_ok=True, parents=True)
    write((root if smoke else CAT) / 'history.csv', stars)
    write(root / 'triggers.csv.gz', events)
    dump(root / 'summary.json', totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))

"""Match earlier positive triggers to Selection 6 without transferring dispositions.

A single must recur on the same sector. For an earlier periodic trigger the
new reference may be a BLS, stack or window detection. Check the two periods
and the timing residual at both recorded epochs. The comparison is between
triggers, not between physical systems. A missing match is not an exclusion.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import math

from . import CAT, OUT, dump
from .catalog import write
from .roster import index

MAX_PERIOD_CHANGE = 0.01


def read(path):
    with gzip.open(path, 'rt', newline='') as stream:
        yield from csv.DictReader(stream)


def compare(old, new):
    """Return the association, or None for different source/TIC/sector/family."""
    if old['source_id'] != new['source_id'] or old['prior_tic'] != new['tic_id']:
        return None
    single = old['kind'] == 'single'
    if single != (new['kind'] == 'single') or (single and old['sector'] != new['sector']):
        return None
    width = .5 * max(float(old['old_width_days']), float(new['duration_days']))
    dt = float(new['center_btjd']) - float(old['old_btjd'])
    at_old = at_new = dt
    change = None
    if not single:
        p, q = float(old['old_period_days']), float(new['period_days'])
        change = (q - p) / p
        # new minus old, propagated to the old epoch and to the new one.
        at_old = math.remainder(dt, q)
        at_new = math.remainder(dt, p)
    distance = max(abs(at_old), abs(at_new)) / width
    ok = distance <= 1 and (single or abs(change) <= MAX_PERIOD_CHANGE)
    return dict(event_id=new['event_id'], kind6=new['kind'], priority=new['priority'],
                score=new['score'], center_btjd=new['center_btjd'], duration_days=new['duration_days'],
                period_days='' if single else new['period_days'], relative_change=change,
                at_old_days=at_old, at_new_days=at_new, tolerance_days=width,
                distance=distance, match=ok)


def state(old, coverage):
    if not int(coverage['searched']):
        return 'no_coverage'
    if coverage['tic_id'] != old['prior_tic']:
        return 'changed_tic'
    if old['kind'] == 'single':
        if old['sector'] not in coverage['usable_sectors'].split():
            return 'sector_unavailable'
        if coverage['blind_single'] != 'True':
            return 'no_blind_search'
    return ''


def run(smoke=False):
    root = OUT/'smoke/history/catalog' if smoke else CAT
    coverage = index(root / 'coverage.csv')
    old = [r for r in read(OUT/'history/triggers.csv.gz') if r['source_id'] in coverage]
    if not smoke:
        assert len(old) == 37335
    seen = set()
    events = defaultdict(list)
    for e in read(root/'events.csv.gz'):
        k = e['source_id']
        if coverage[k]['previous_selection'] == '0':
            continue
        assert coverage[k]['previous_selection'] == e['previous_selection']
        assert e['event_id'] not in seen
        seen.add(e['event_id'])
        events[k].append({x:e[x] for x in ('source_id','tic_id','sector','event_id','kind',
                         'center_btjd','duration_days','period_days','priority','score')})
    rows, links = [], []
    for r in old:
        sid = r['source_id']
        prior = coverage[sid]
        assert r['previous_selection'] == prior['previous_selection']
        label = state(r, prior)
        near = []
        if not label:
            for a in events[sid]:
                test = compare(r, a)
                if test:
                    near.append(test)
        near.sort(key=lambda v:(not v['match'], v['distance'], -float(v['score']), v['event_id']))
        matched = [v for v in near if v['match']]
        if not label:
            label = 'matched' if matched else 'different' if near else 'no_trigger'
        common = dict(source_id=sid, previous_selection=r['previous_selection'],
                      tic_id=prior['tic_id'], old_event_id=r['old_event_id'],
                      old_disposition=r['old_disposition'], old_pattern=r['old_pattern'])
        links.extend({**common, **item} for item in matched)
        rows.append({**r, 'tic_id':prior['tic_id'], 'state':label, 'matching_n':len(matched),
                     **(near[0] if near else {})})
    # One row per historical trigger. Keep all links separately so two search
    # methods re-identifying one feature cannot count as two old detections.
    matched = [r for r in rows if r['state'] == 'matched']
    info = dict(old=len(rows), old_stars=len({r['source_id'] for r in rows}),
                states=Counter(r['state'] for r in rows), linked_old=len(matched),
                old_kinds=Counter(r['kind'] for r in matched),
                old_labels=Counter(r['old_disposition'] or 'no_label' for r in matched),
                old_campaigns=Counter(r['previous_selection'] for r in matched),
                linked_stars=len({r['source_id'] for r in matched}),
                linked_new=len({r['event_id'] for r in links}), links=len(links),
                s6_previous_events=len(seen), preliminary=smoke)
    assert len({(r['old_event_id'],r['event_id']) for r in links}) == len(links)
    write(root / 'prior_events.csv.gz', rows)
    write(root / 'prior_links.csv.gz', links)
    dump((root if smoke else OUT) / 'prior_matches.json', info)
    print(info)
    for r in rows:
        if r['old_disposition'] in ('SLB_recovery','SLC','retained','Hold') or r['prior_tic'] == '425703690':
            print(r['prior_tic'], r['old_disposition'], r['state'], r.get('event_id'), r.get('score'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))

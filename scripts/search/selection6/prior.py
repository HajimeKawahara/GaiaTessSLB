"""Reconstruct the reconciled Selections 1–5 baseline by exact DR4 source ID."""
from collections import Counter
import csv
from scripts.search.selection3_orbits import TCB_RATE
from . import ROOT, OUT, dump, load, sha

LEDGERS = [
    'results/compact_remaining_20261210/prior_assessed_status.csv',
    'results/compact_remaining_20261210/targets.csv',
    'results/compact_remaining_20261210/status007/target_vetting_status.csv',
    'results/selection3_search_20261212/run_results.json',
    'results/selection4_search_20261213/final_coverage.csv',
    'catalogs/selection5/coverage.csv',
]


def baseline():
    a,b,c,d,e,f = [ROOT / path for path in LEDGERS]
    def read(path):
        with path.open() as stream:
            yield from csv.DictReader(stream)
    history = {}
    def insert(channel,r,period,count):
        k = int(r["source_id"])
        assert k not in history and str(k)==r['source_id']
        history[k] = dict(prior=channel,prior_searched=int(count or 0),
                          prior_tic=r['tic_id'],prior_period_days=float(period))
    status = {r['source_id']:r for r in read(c)}
    for path in [a,b]:
        for t in read(path):
            r = t if path==a else status.pop(t['source_id'])
            # WD and early massive-channel rankings report the TCB catalogue period.
            insert(2 if t['mode']=='NS_BH' else 1,r,float(t['period_days'])*TCB_RATE,r['searched_sectors'])
    assert not status
    for r in load(d):
        assert r['complete']
        insert(3,r['match'],r['match']['period_days'],r['searched_sectors'])
    for channel,path in [(4,e),(5,f)]:
        for r in read(path):
            assert r.get('complete','True')=='True'
            insert(channel,r,r['period_days'],r['searched'])
    assert Counter(x['prior'] for x in history.values())=={1:11017,2:3530,3:2122,4:61079,5:18765}
    assert Counter(x['prior'] for x in history.values() if x['prior_searched'])=={
        1:10853,2:3491,3:2089,4:60157,5:18464}
    return history

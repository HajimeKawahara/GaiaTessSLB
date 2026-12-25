"""Fix a signed inspection sample before using the image and epoch products.

Preserve every reading choice, looser direct geometric matches and the
largest rank-qualified signals even outside the assumed lens models.
Also keep the winning clock of either sign for those stars. The fitted
search height is only a normalization for comparisons between reductions.
"""
import argparse
from collections import Counter,defaultdict

from . import OUT,CAT,dump,sha
from .census import source
from .catalog import write


def labels(r):
    tests=[]
    if r['reference']=='True' and r['winner']=='True':
        tests.append('control')
    if r['strict']=='True':
        tests.append('strict')
    if r['matched']==r['shape']=='True':
        tests.append('draw')
    if r['ranked']=='True' and float(r['tail'])<=.005 and float(r['z'])>=6.:
        tests.append('strong')
    return ' '.join(tests)


def select(pins):
    clocks={}
    wanted=set()
    for q in source(CAT/'pair_tess_review.csv.gz',pins):
        reason=labels(q)
        if reason:
            wanted.add(q['source_id'])
        if reason or q['winner']=='True':
            key=q['test_id']
            assert key not in clocks
            clocks[key]=q,reason
    census={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in wanted}
    assert census.keys()==wanted
    pulse={r['source_id'] for r in source(CAT/'pulse_panel.csv',pins)}
    wd={r['source_id'] for r in source(CAT/'wd_panel.csv.gz',pins) if r['extra']=='True'}
    visits=defaultdict(list)
    for q in source(CAT/'pair_tess_visits.csv.gz',pins):
        if q['test_id'] in clocks and q['source_id'] in wanted:
            visits[q['test_id']].append(q)
    for key,(r,reason) in clocks.items():
        sid=r['source_id']
        if sid not in wanted:
            continue
        star=census[sid]
        route='opportunity' if star['control_tic'] or (
            star['no_nss_solution']=='True' and int(star['window_repeat6_draws'])) else (
                'pulse' if sid in pulse else 'wd' if sid in wd else 'pair')
        assert star['tic_id']==r['tic_id']
        cycles=sorted({int(v['cycle']) for v in visits[key]})
        assert len(cycles)==len(visits[key])==int(r['selected'])>=2
        assert 0 in cycles and int(r['separation']) in cycles
        common={k:r[k] for k in ('tic_id','source_id','test_id','sign','winner','reference','group',
               'flag_bits','new_source','no_nss_solution','center_btjd','period_days','duration_days',
               'separation','measured','positive','z','ppm','error','drop1','away','score','tail',
               'matched','moment','possible','strict','direct','wd_joint','point_joint','d2_0','d2_1')}
        yield dict(common,selection=reason,primary=bool(reason),kind='pair',route=route,
                   g_mag=star['g_mag'],sample=star['sample'],control_tic=star['control_tic'],
                   total_sectors=star['total_sectors'],cycles=' '.join(map(str,cycles)),
                   n_epochs=len(cycles),impact=.5)


def inputs(pins,preview=False):
    root=OUT/'smoke/pair_panel' if preview else CAT
    cases=defaultdict(list)
    for r in source(root/'pair_panel.csv',pins):
        cases[r['source_id']].append(r)
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in cases}
    assert stars.keys()==cases.keys()
    for sid,x in cases.items():
        route,={q['route'] for q in x}
        stars[sid]['route']=route
    return [stars[k] for k in cases],cases


def run(smoke):
    root=(OUT/'smoke' if smoke else OUT)/'pair_panel'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    records=list(select(pins))
    ids={r['source_id']:r for r in records}
    assert len(ids)==73 and len({q['test_id'] for q in records})==len(records)
    file=(root if smoke else CAT)/'pair_panel.csv'
    write(file,records)
    stats=dict(stars=len(ids),clocks=len(records),primary=sum(q['primary'] for q in records),
               sectors=sum(int(r['total_sectors']) for r in ids.values()),
               routes=Counter(q['route'] for q in ids.values()),
               reasons=Counter(k for r in records for k in r['selection'].split()))
    print(stats,flush=True)
    dump(root/'checks.json',dict(summary=stats,files={file.name:sha(file)},inputs=pins))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))

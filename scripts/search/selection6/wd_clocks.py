"""Merge exact signed WD maxima for native photometry and astrometric tests.

A sampled orbit is identified by its adaptive batch and physical draw.
Retain duplicates between the two sign choices as separate signed tests.
Keep the association with the original scoring rule in an explicit table.
Never read the artificial measurements in this selection.
"""
import argparse
from collections import Counter,defaultdict

from . import OUT,CAT,dump,sha,wd_follow,pulse_panel
from .catalog import write
from .census import source


def candidates(pins,preview):
    path=OUT/'smoke/wd_scan' if preview else CAT
    visits=defaultdict(list)
    for q in source(path/'wd_scan_visits.csv.gz',pins):
        visits[q['test_id']].append(int(q['cycle']))
    stars={v['source_id']:v for v in wd_follow.sample(pins)}
    chosen={}
    labels=defaultdict(list)
    for r in source(path/'wd_scan_winners.csv.gz',pins):
        s=r['source_id']
        star=stars[s]
        assert star['tic_id']==r['tic_id'] and r['model']=='wd'
        key='.'.join([s,'adaptive',r['batch'],r['draw'],'rise' if r['sign']=='1' else 'dip'])
        cycles=sorted(visits.pop(r['test_id']))
        assert int(r['selected'])==len(set(cycles))==len(cycles)>=2
        row={k:r[k] for k in ('source_id','tic_id','sample','flag_bits','g_mag','control_tic','no_nss_solution',
             'group','sign','series','batch','draw','branch','model','m2','impact','period_days','center_btjd',
             'duration_days','expected','measured','ppm','error','z','drop1','away','ratio','near_min','far_min')}
        row.update(test_id=key,grid='adaptive',kind='sampled',new_source=star['new_source'],
                   opportunity=star['route']=='opportunity',cycles=' '.join(map(str,cycles)),n_epochs=len(cycles))
        assert chosen.setdefault(key,row)==row
        pair={k:r[k] for k in ('source_id','tic_id','rule','sign','score','ge','trials','tail','family_ge')}
        labels[key].append(dict(pair,test_id=key,original=r['test_id'],reason=pulse_panel.reason(r),grid='adaptive'))
    assert not visits
    for k,r in chosen.items():
        links=labels[k]
        r.update(methods=' '.join(v['rule'] for v in links),selection=' '.join(v['rule'] for v in links if v['reason']),
                 primary=any(bool(v['reason']) for v in links))
        yield r,links


def inputs(pins,preview=False):
    base=OUT/'smoke/wd_clocks' if preview else CAT
    tests=defaultdict(list)
    for q in source(base/'wd_clocks.csv',pins):
        tests[q['source_id']].append(q)
    stars=[s for s in wd_follow.sample(pins) if s['source_id'] in tests]
    assert len(stars)==len(tests) and (preview or len(stars)==282)
    return stars,tests


def run(smoke,preview):
    assert not preview or smoke
    dest=(OUT/'smoke' if smoke else OUT)/'wd_clocks'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    clocks=[]
    links=[]
    for row,pairs in candidates(pins,preview):
        clocks.append(row)
        links+=pairs
    stars={v['source_id'] for v in links}
    assert len(links)==len(stars)*4==len({v['original'] for v in links})
    assert preview or len(stars)==282
    files={}
    for key,data in [('clocks',clocks),('clock_links',links)]:
        path=(dest if smoke else CAT)/('wd_'+key+'.csv')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(stars),links=len(links),clocks=len(clocks),reasons=Counter(q['reason'] for q in links),
               primary=Counter(q['sign'] for q in clocks if q['primary'] and not q['control_tic']))
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

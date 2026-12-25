"""Select the signed clocks for independent image and Gaia timing checks.

Follow all rows passing the empirical reading cuts in either search.
For the free-height score, also inspect unflagged stars with well-defined
shape, signed S/N of at least 4.5 and at most two higher rotations, even
if the amplitude disagrees. At every selected source keep the regular
repeat winner from both searches and the opposite sign of each test.
Merge identical model draws within one seed, retaining the original links.
"""
import argparse
from collections import Counter,defaultdict

from . import OUT,CAT,sha,dump
from .catalog import write
from .census import source


def reason(q):
    if q['control_tic']:
        return 'reference' if q['rule']=='repeat' else ''
    if q['review']=='True':
        return 'review'
    if (q['rule']=='free' and q['shape_review']=='True' and q['flag_bits']=='0'
            and int(q['ge'])<=2 and float(q['z'])>=4.5):
        return 'shape only'
    return ''


def run(smoke,preview):
    assert smoke or not preview
    root=(OUT/'smoke' if smoke else OUT)/'pulse_panel'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    winners={}
    keep=set()
    selected=set()
    clocks={}
    pairs=[]
    visits=defaultdict(list)
    for grid in (('draw',) if preview else ('draw','dense')):
        for r in source(CAT/(grid+'_review.csv.gz'),pins):
            sid=r['source_id']
            key=grid,sid,r['rule']
            sign=r['sign']
            flag=reason(r)
            assert key+(sign,) not in winners
            winners[key+(sign,)]=(r,flag)
            if flag:
                selected.add(sid)
                keep.add(key)
        for r in source(CAT/(grid+'_visits.csv.gz'),pins):
            visits[grid,r['test_id']].append(r)
    catalog={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in selected}
    assert catalog.keys()==selected and sum(bool(q['control_tic']) for q in catalog.values())==4
    for (grid,sid,method,sign),(r,flag) in winners.items():
        if (grid,sid,method) not in keep and not (method=='repeat' and sid in selected):
            continue
        assert (grid,sid,method,str(-int(sign))) in winners
        star=catalog[sid]
        assert star['tic_id']==r['tic_id'] and star['primary_scale']=='FLAME'
        assert star['control_tic'] or star['no_nss_solution']=='True'
        epochs=visits[grid,r['test_id']]
        cycles=sorted({int(v['cycle']) for v in epochs})
        assert len(cycles)==len(epochs)==int(r['selected'])
        name='.'.join((sid,grid,r['model'],r['draw'],'rise' if sign=='1' else 'dip'))
        pairs.append(dict(source_id=sid,tic_id=r['tic_id'],test_id=name,grid=grid,
                     original=r['test_id'],rule=method,sign=sign,reason=flag,score=r['score'],
                     ge=r['ge'],trials=r['trials'],tail=r['tail'],family_ge=r.get('family_ge','')))
        basic={k:r[k] for k in ('source_id','tic_id','sample','flag_bits','g_mag','control_tic',
              'no_nss_solution','group','sign','series','draw','branch','model','m2','impact',
              'period_days','center_btjd','duration_days','expected','measured','ppm','error','z',
              'drop1','away','ratio','near_min','far_min')}
        basic.update(test_id=name,grid=grid,kind='sampled',cycles=' '.join(map(str,cycles)),
                     n_epochs=len(cycles),new_source=star['new_source'],
                     opportunity=bool(star['control_tic'] or int(star['window_repeat6_draws'])))
        assert clocks.setdefault(name,basic)==basic
    for name,r in clocks.items():
        links=[q for q in pairs if q['test_id']==name]
        r.update(methods=' '.join(q['rule'] for q in links),
                 selection=' '.join(q['rule'] for q in links if q['reason']),
                 primary=any(bool(q['reason']) for q in links))
    ordered=sorted(clocks.values(),key=lambda r:(not r['control_tic'],int(r['source_id']),r['test_id']))
    files={}
    for label,table in [('panel',ordered),('links',pairs)]:
        file=(root if smoke else CAT)/('pulse_'+label+'.csv')
        write(file,table)
        files[file.name]=sha(file)
    stats=dict(stars=len(selected),clocks=len(ordered),links=len(pairs),reasons=Counter(p['reason'] for p in pairs),
               reviews=sum(r['primary'] and not r['control_tic'] for r in ordered),
               outside=len({r['source_id'] for r in ordered if not r['opportunity']}))
    dump(root/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


def inputs(pins,preview):
    root=OUT/'smoke/pulse_panel' if preview else CAT
    tests=defaultdict(list)
    for r in source(root/'pulse_panel.csv',pins):
        tests[r['source_id']].append(r)
    sample={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in tests}
    assert sample.keys()==tests.keys()
    return [sample[sid] for sid in tests],tests


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--preview',action='store_true')
    run(**vars(p.parse_args()))

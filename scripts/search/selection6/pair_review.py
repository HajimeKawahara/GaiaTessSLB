"""Compare earlier and TESS peaks with the measured Gaia timing distribution.

The two programs use separate photometry. Preserve negative, failed,
poorly sampled and missing cases. Reading flags distinguish signal
repetition, local contrast, period/phase support, scales and rotations.
Do not promote a result to a physical identification here.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean

from . import OUT,CAT,dump,sha
from . import pair_match as pm,kepler_light as kl
from .census import source
from .catalog import write


CRITERIA=('recurrent','flanks','shape','ranked','possible','strict','direct','elsewhere')
SINGLES=('support','aligned','scaled','possible','direct')


def read_sign(q,model):
    sign=int(q['sign'])
    read=lambda k:float(q[k]) if q.get(k) else -np.inf
    signed=lambda k:float(q[k])*sign if q.get(k) else -np.inf
    row={k:q[k] for k in ('source_id','tic_id','reference','mission','number','test_id','sign','new_source',
                           'no_nss_solution','group','flag_bits','winner','score','tail','period_days',
                           'center_btjd','duration_days','separation','measured','selected','positive',
                           'ppm','error','z','drop1','away','chi2','sectors','local_snr','local_remote_snr')}
    n=int(q['measured'])
    row['full']=n==int(q['selected'])
    row['recurrent']=bool(row['full'] and read('z')>=4. and read('drop1')>=2.5 and
                          read('positive')>=max(2.,.6*n))
    row['flanks']=bool(min(signed('local_snr'),signed('local_remote_snr'))>=2. and min(
                     signed('local_'+k) for k in ('left','right','far_left','far_right'))>=1.)
    row['shape']=row['recurrent'] and row['flanks'] and read('chi2')<=5.*(n-1)
    row['ranked']=row['shape'] and read('tail')<=.05 and read('score')>0.
    if n:
        extra=pm.compare(model,read('period_days'),read('center_btjd'),read('duration_days'),
                         signed('ppm'),int(q['separation']))
        row.update(extra)
    compatible=row.get('matched',False) or row.get('moment',False)
    row['possible']=bool(row['shape'] and compatible)
    row['strict']=bool(row['ranked'] and compatible)
    row['direct']=bool(row['ranked'] and row.get('matched',False))
    row['elsewhere']=row['strict'] and read('away')>=2.
    return row


def read_single(q,model,period):
    fields=('source_id','tic_id','reference','mission','number','event','sign','new_source',
            'no_nss_solution','flag_bits','section','center_btjd','duration_days','amplitude_ppm',
            'error_ppm','z','sap_z')
    row={k:q[k] for k in fields}
    row.update(pm.compare(model,period,float(q['center_btjd']),float(q['duration_days']),
                          abs(float(q['amplitude_ppm'])),0))
    row['support']=q['supported']=='True'
    row['aligned']=bool(row['wd_timing'] or row['point_timing'])
    row['scaled']=bool(row['wd_scale'] or row['point_scale'])
    row['possible']=row['support'] and (row['matched'] or row['moment'])
    row['direct']=row['support'] and row['matched']
    return row


def tasks(pins,program,preview):
    stage='pair_'+program
    data=kl.table(stage,preview)
    stars={r['source_id']:r for r in source(data/(stage+'_stars.csv.gz'),pins)}
    ids=set(stars)
    pairs=defaultdict(list)
    for r in source(data/(stage+'_tests.csv.gz'),pins):
        pairs[r['source_id']].append(r)
    events=defaultdict(list)
    if program=='kepler':
        for r in source(kl.table('kepler_events',preview)/'kepler_events.csv.gz',pins):
            if r['source_id'] in ids:
                events[r['source_id']].append(r)
            else:
                assert preview
    assert pairs.keys()<=ids and events.keys()<=ids
    roster={q['source_id']:q for q in source(CAT/'census.csv.gz',pins) if q['source_id'] in ids}
    assert roster.keys()==ids
    for s,r in stars.items():
        if not (pairs[s] or events[s]):
            continue
        c=roster[s]
        assert c['tic_id']==r['tic_id'] and len(pairs[s])==int(r['tests'])
        yield c,pm.sample_file(c,pins),pairs[s],events[s]


def assess(task):
    star,path,pairs,events=task
    model=pm.prepare(path)
    data=[read_sign(q,model) for q in pairs]
    blind=[read_single(q,model,float(star['period_days'])) for q in events]
    return clean((data,blind))


def groups(data,single):
    totals=[]
    for g in ('reference','all','new_source','no_nss_solution'):
        def keep(r):
            if r['reference']=='True':
                return g=='reference'
            return g=='all' or (g!='reference' and r[g]=='True')
        sub=[r for r in data if keep(r)]
        for sign in ('1','-1'):
            subset=[r for r in sub if r['sign']==sign]
            result=dict(group=g,sign=sign,tests=len(subset),stars=len({q['source_id'] for q in subset}))
            for label in (SINGLES if single else CRITERIA):
                passed=[q for q in subset if q[label]]
                result[label]=len(passed)
                result[label+'_stars']=len({q['source_id'] for q in passed})
            totals.append(result)
    return totals


def run(program,smoke,preview,workers):
    assert smoke or not preview
    stage='pair_'+program+'_review'
    root=kl.archive(stage,smoke)
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    queue=list(tasks(pins,program,preview))
    print('Inputs',len(pins),'stars',len(queue),flush=True)
    rows=[]
    events=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(read,blind) in enumerate(pool.map(assess,queue,chunksize=4),1):
            rows+=read
            events+=blind
            if i%500==0:
                print(i,len(rows),len(events),flush=True)
    counts=groups(rows,False)
    items=[(stage,rows),('pair_'+program+'_counts',counts)]
    if program=='kepler':
        items.extend([('kepler_single_review',events),('kepler_single_counts',groups(events,True))])
    files={}
    for name,group in items:
        suffix='.csv' if name.endswith('_counts') else '.csv.gz'
        path=(root if smoke else CAT)/(name+suffix)
        write(path,group)
        files[path.name]=sha(path)
    summary=dict(stars=len(queue),tests=len(rows),events=len(events),counts=counts)
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=summary))
    for g in counts:
        print(g['group'],g['sign'],g['stars'],*(g[k+'_stars'] for k in CRITERIA),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('program',choices=['kepler','tess'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=5)
    run(**vars(cli.parse_args()))

"""Inspect side intervals and negative coincidences on physical pulse clocks.

Reuse the exact checks of the original signed image trials. The held
predictions use their actual training-only timing and duration.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import CAT,OUT,dump,sha,arc_shapes,arc_pairs
from .catalog import write
from .census import source
from .epoch_checks import pin


def jobs(preview,pins):
    base=OUT/'smoke' if preview else OUT
    def read(stage,f):
        return source((base/stage if preview else CAT)/f,pins)
    tests=defaultdict(dict)
    for row in read('lens_search','lens_fits.csv.gz'):
        if row['rule']=='repeat':
            tests[row['source_id']][int(row['sign'])]=row
    cad=defaultdict(dict)
    for r in read('arc_rates','arc_rates.csv.gz'):
        if r['status']=='measured':
            cad[r['source_id']][int(r['sector'])]=float(r['cadence_days'])
    visits=defaultdict(list)
    splits=defaultdict(dict)
    for q in read('lens_forecast','lens_splits.csv.gz'):
        splits[q['source_id']][q['split']]=q
    for q in read('lens_search','lens_visits.csv.gz'):
        if q['test_id'].endswith('.repeat'):
            visits[q['test_id'],'full'].append(dict(q,sample='full'))
    for q in read('lens_forecast','lens_predictions.csv.gz'):
        name=q['test_id'].rsplit('.',1)[0]
        visits[name,'held'].append(dict(q,sample='held'))
    for sid,clocks in tests.items():
        assert len(clocks)==2 and set(clocks)=={-1,1}
        path=base/'arc_rates/series'/(sid+'.npz')
        pin(pins,path)
        group={}
        for r in clocks.values():
            key=r['test_id']
            for sample in ['full','held']:
                group[key,sample]=visits[key,sample]
            assert int(r['visits'])==len(group[key,'full'])
            for v in group[key,'held']:
                q=splits[sid][v['test_id']]
                assert q['test_id']==key and v['sector'] in q['held'].split()
        yield path,clocks,cad[sid],group,splits[sid]


def test(job):
    path,clocks,cad,entries,_=job
    full={k:rows for (k,sample),rows in entries.items() if sample=='full'}
    results=arc_shapes.measure(job)
    return (*results,*arc_pairs.measure((path,clocks,cad,full)))


def run(preview,smoke,workers,limit):
    assert smoke or not (preview or limit)
    pins={}
    cases=list(jobs(preview,pins))[:limit]
    out=(OUT/'smoke' if smoke else OUT)/'lens_shapes'
    out.mkdir(exist_ok=True,parents=True)
    files={}
    outputs={key:[] for key in ['shapes','shape_visits','sides','pairs','pair_visits']}
    print('Tasks',len(cases),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for i,items in enumerate(pool.map(test,cases),1):
            for target,rows in zip(outputs.values(),items,strict=True):
                target.extend(rows)
            print(i,items[0][0]['tic_id'],len(outputs['shape_visits']),flush=True)
    assert len(outputs['shapes'])==8*len(cases)
    assert len(outputs['shape_visits'])==sum(r['attempts'] for r in outputs['shapes'])
    assert len(outputs['sides'])==2*len(outputs['shape_visits'])
    assert len(outputs['pairs'])==2*len(cases)
    assert len(outputs['pair_visits'])==sum(r['visits'] for r in outputs['pairs'])
    for key,items in outputs.items():
        path=(out if smoke else CAT)/('lens_'+key+'.csv.gz')
        write(path,items)
        files[path.name]=sha(path)
    summary=dict(stars=len(cases),**{k:len(v) for k,v in outputs.items()},
                 status=Counter(v['status'] for v in outputs['shape_visits']),
                 paired=Counter(v['status'] for v in outputs['pair_visits']))
    print(summary,flush=True)
    dump(out/'checks.json',dict(summary=summary,inputs=pins,files=files))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--workers',type=int,default=4)
    run(**vars(parser.parse_args()))

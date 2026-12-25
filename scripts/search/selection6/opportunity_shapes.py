"""Check the shape, neighboring dips and both sides of every image clock.

Use the saved fit and season-omitted predictions of the coverage sample.
Measure both the rates projected on the Gaia position and the simultaneous
separation of the nearby stars.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import CAT,OUT,dump,sha,lens_shapes
from .catalog import write
from .census import source
from .epoch_checks import pin


def jobs(preview,pins,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    base=OUT/'smoke' if preview else OUT
    def read(stage,f):
        root=base/(prefix+stage) if preview else CAT
        return source(root/(prefix+f),pins)
    tests=defaultdict(dict)
    for row in read('native','native_fits.csv.gz'):
        if row['rule']=='repeat':
            tests[row['source_id']][int(row['sign'])]=row
    cad=defaultdict(dict)
    if wd:
        from . import wd_follow
        _,stamps,paths=wd_follow.rates(preview,pins)
        rates=(q for group in stamps.values() for q in group.values())
    else:
        rates=read('rates','rates.csv.gz')
    for r in rates:
        if r['status']=='measured':
            cad[r['source_id']][int(r['sector'])]=float(r['cadence_days'])
    visits=defaultdict(list)
    splits=defaultdict(dict)
    for q in read('forecast','splits.csv.gz'):
        splits[q['source_id']][q['split']]=q
    for q in read('native','native_visits.csv.gz'):
        if q['test_id'].endswith('.repeat'):
            visits[q['test_id'],'full'].append(dict(q,sample='full'))
    for q in read('forecast','held.csv.gz'):
        name=q['test_id'].rsplit('.',1)[0]
        visits[name,'held'].append(dict(q,sample='held'))
    for sid,clocks in tests.items():
        assert len(clocks)==2 and set(clocks)=={-1,1}
        path=paths[sid] if wd else base/'opportunity_rates/series'/(sid+'.npz')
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


def run(preview,smoke,workers,limit,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    assert smoke or not (preview or limit)
    pins={}
    cases=list(jobs(preview,pins,wd))[:limit]
    out=(OUT/'smoke' if smoke else OUT)/(prefix+'shapes')
    out.mkdir(exist_ok=True,parents=True)
    files={}
    outputs={key:[] for key in ['shapes','shape_visits','sides','pairs','pair_visits']}
    print('Tasks',len(cases),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for i,items in enumerate(pool.map(lens_shapes.test,cases),1):
            for target,rows in zip(outputs.values(),items,strict=True):
                target.extend(rows)
            print(i,items[0][0]['tic_id'],len(outputs['shape_visits']),flush=True)
    assert len(outputs['shapes'])==8*len(cases)
    assert len(outputs['shape_visits'])==sum(r['attempts'] for r in outputs['shapes'])
    assert len(outputs['sides'])==2*len(outputs['shape_visits'])
    assert len(outputs['pairs'])==2*len(cases)
    assert len(outputs['pair_visits'])==sum(r['visits'] for r in outputs['pairs'])
    for key,items in outputs.items():
        path=(out if smoke else CAT)/(prefix+key+'.csv.gz')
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
    parser.add_argument('--wd',action='store_true')
    run(**vars(parser.parse_args()))

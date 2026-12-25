"""Check the effect of opposite-sign features on the detector pulse search."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump,arc_leakage as method
from .catalog import write
from .census import source
from .epoch_checks import pin


def jobs(preview,pins,tic):
    head=OUT/'smoke' if preview else OUT
    def table(step,file):
        return source((head/step if preview else CAT)/file,pins)
    clocks=defaultdict(dict)
    for r in table('arc_scan','arc_clocks.csv'):
        if not tic or r['tic_id'] in tic:
            clocks[r['source_id']][int(r['sign'])]=r
    visits=defaultdict(list)
    for v in table('arc_scan','arc_visits.csv.gz'):
        if v['sample']=='full':
            visits[v['test_id']].append(v)
    cadence=defaultdict(dict)
    for q in table('arc_rates','arc_rates.csv.gz'):
        sid=q['source_id']
        if sid in clocks and q['status']=='measured':
            cadence[sid][int(q['sector'])]=float(q['cadence_days'])
    for sid,tests in clocks.items():
        path=head/'arc_rates/series'/(sid+'.npz')
        pin(pins,path)
        assert set(tests)=={1,-1}
        yield path,tests,cadence[sid],{r['test_id']:visits[r['test_id']] for r in tests.values()}


def params(r):
    return tuple(float(r[k]) for k in ('center_btjd','period_days','duration_days'))


def measure(job):
    path,tests,cad,groups=job
    epochs=[]
    results=[]
    with np.load(path) as archive:
        cache={s:archive[str(s)] for s in cad}
    for sign,r in tests.items():
        other=tests[-sign]
        c,p,w=params(r)
        k=r['test_id']
        row={i:r[i] for i in ('source_id','tic_id','test_id','no_nss_solution','control_tic','sign')}
        data=[]
        for v in groups[k]:
            s,n=int(v['sector']),int(v['cycle'])
            assert abs(c+p*n-float(v['center_btjd']))<1.e-7
            q=method.one(cache[s],cad[s],c,p,w,n,*params(other))
            data.append(dict(row,sector=s,**q))
        epochs+=data
        result=method.summarize(data,sign)
        results.append(dict(row,reverse=other['test_id'],visits=len(data),**result))
    return clean((results,epochs))


def run(smoke,preview,workers,tic,limit):
    assert smoke or not (preview or tic or limit)
    root=(OUT/'smoke' if smoke else OUT)/'arc_pairs'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(jobs(preview,pins,tic))
    print('Tasks',len(tasks),flush=True)
    rows=[]
    visits=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(out,data) in enumerate(pool.map(measure,tasks[:limit]),1):
            rows+=out
            visits+=data
            if i<=3 or i%10==0:
                print('Completed',i,len(visits),flush=True)
    assert len(rows)==len(tasks[:limit])*2
    assert len(visits)==sum(v['visits'] for v in rows)
    files={}
    for tag,values in [('pairs.csv',rows),('pair_visits.csv.gz',visits)]:
        path=(root if smoke else CAT)/('arc_'+tag)
        write(path,values)
        files[path.name]=sha(path)
    counts=dict(stars=len(rows)//2,tests=len(rows),visits=len(visits),
                status=Counter(v['status'] for v in visits),
                coupled=sum(r['coupled'] for r in rows))
    dump(root/'checks.json',dict(inputs=pins,summary=counts,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))

"""Test the sensitivity-selected sample on the Gaia ephemerides.

The predicted_flux reader supplies the same polarity corrections,
sector masks, series replacements and asteroid exclusion as the original
epoch test. Change only the prediction catalog. Never mix in a time
selected by the earlier search.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import CAT,OUT,sha,dump,predicted_flux as pf
from .catalog import write
from .census import source
from .opportunity_input import N


def inputs(pins,preview):
    base=OUT/'smoke/opportunity_epochs' if preview else CAT
    predictions=base/'opportunity_predictions.csv.gz'
    requested=OUT/'smoke/predict_epochs/gaia_predictions.csv.gz'
    routed=[]
    def tables(file,refs):
        if file==requested:
            routed.append(predictions)
            file=predictions
        return source(file,refs)
    with patch.object(pf,'source',tables):
        jobs=list(pf.inputs(pins,True,None))
    assert routed==[predictions] and (preview or len(jobs)==N+4)
    assert len(set(j[0]['source_id'] for j in jobs))==len(jobs)
    return jobs


def run(smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    folder=(OUT/'smoke' if smoke else OUT)/'opportunity_flux'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=inputs(pins,preview)[:limit]
    print('Stars',len(tasks),'inputs',len(pins),flush=True)
    tests=[]
    visits=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(r,e) in enumerate(pool.map(pf.measure,tasks),1):
            tests.extend(r)
            visits.extend(e)
            if i%25==0:
                print('Measured',i,len(tests),len(visits),flush=True)
    assert len(tests)==len({r['test_id'] for r in tests})
    assert len(visits)==sum(r['attempted'] for r in tests)
    assert sum(v['used'] for v in visits)==sum(r['tested'] for r in tests)
    files={}
    for label,data in [('fixed',tests),('visits',visits)]:
        path=(folder if smoke else CAT)/('opportunity_'+label+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(tasks),tests=len(tests),visits=len(visits),measured=sum(v['used'] for v in visits),
               status=Counter(v['status'] for v in visits),hybrid=sum(1 for t in tasks if t[4]),
               sectors=sum(len(t[2]) for t in tasks),repeats=sum(v['tested']>=2 for v in tests))
    dump(folder/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

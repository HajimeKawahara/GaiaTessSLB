"""Test TESS light curves at Gaia-only conjunction times.

Reconstruct the supplied-sector series with the archived polarity and
sector recovery checks. In a second run replace covered sectors with
direct, pointing-corrected PRF photometry when available. Use the same
time and width in both. Neither measurement updates the Gaia clock.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.common.pulse_search import bin_series,BIN
from scripts.search.selection3_review import clean
from . import ROOT,CAT,OUT,dump,load,sha
from . import epoch_contrast as ec
from .census import BATCH,source
from .catalog import write
from .coherent import ASTEROID
from .epoch_checks import pin
from .roster import BATCHES


def inputs(pins,preview,tic):
    tab=OUT/'smoke/predict_epochs' if preview else CAT
    probes=defaultdict(list)
    for q in source(tab/'gaia_predictions.csv.gz',pins):
        if not tic or q['tic_id'] in tic:
            probes[q['source_id']].append(q)
    stars={q['source_id']:q for q in source(CAT/'census.csv.gz',pins) if q['source_id'] in probes}
    assert probes.keys()==stars.keys()
    if not (preview or tic):
        assert len(stars)==1080
    detector={q['source_id']:q for q in source(CAT/'detector_series.csv.gz',pins)
              if q['source_id'] in stars}
    alternate={q['source_id']:q for q in source(CAT/'detector_search.csv.gz',pins)
               if q['source_id'] in stars}
    reverse=defaultdict(set)
    for path in [CAT/'aperture_levels.csv.gz',CAT/'field_levels.csv']:
        for r in source(path,pins):
            if r['source_id'] in stars and r['negative']=='True':
                reverse[r['source_id']].add(int(r['sector']))
    pin(pins,ASTEROID)
    asteroid=float(load(ASTEROID)['center_btjd'])
    supply=defaultdict(dict)
    for cat,base,_ in BATCH.values():
        for extra,file in [(False,base/'ledger/sectors.csv.gz'),(True,cat/'field_recovery.csv')]:
            for h in source(file,pins):
                sid=h['source_id']
                if sid not in stars or (h['status']!='measured' if extra else h['usable']!='True'):
                    continue
                s=int(h['sector'])
                folder=base/'field_search' if extra else BATCHES.get(stars[sid]['sample'],base)
                path=folder/'processed'/(h['series']+'.npz')
                pin(pins,path,h['series_sha256'])
                dt=float(h['cadence'] if extra else h['search_bin_days'])
                assert s not in supply[sid]
                supply[sid][s]=path,dt,s in reverse[sid],extra
    for sid,group in probes.items():
        series=supply[sid]
        star=stars[sid]
        assert len(series)==int(star['total_sectors']) and series
        assert all(h['tic_id']==star['tic_id'] for h in group)
        chosen=set()
        extra=None
        if sid in alternate:
            d=alternate[sid]
            chosen=set(map(int,d['tested'].split()))
            assert len(chosen)==int(d['direct']) and chosen<=series.keys()
            if chosen:
                extra=detector[sid]
                pin(pins,ROOT/extra['file'],extra['sha256'])
        yield star,group,series,chosen,extra,asteroid


def instruments(star,series,chosen,extra,asteroid):
    def add(t,y,s,dt,name):
        assert len(t)==len(y)
        if star['tic_id']=='63082902' and s==46:
            keep=abs(t-asteroid)>.35
            t,y=t[keep],y[keep]
        if len(t)>19:
            return s,name,ec.series(t,y,dt)
        return None
    products={}
    for s,(path,dt,flip,added) in sorted(series.items()):
        with np.load(path,allow_pickle=False) as data:
            t,y=data['time'],data['flux']
        products[s]=add(t,-y if flip else y,s,dt,'added' if added else 'supplied')
    yield 'supplied',[d for d in products.values() if d is not None]
    if not extra:
        return
    p,w=float(star['period_days']),float(star['duration_days'])
    cad=max(1./720.,min(BIN,w/6.)) if p<50. else (1./144. if w<.12 else BIN)
    with np.load(ROOT/extra['file'],allow_pickle=False) as data:
        for s in sorted(chosen):
            a=data['s'+str(s)]
            t,b=bin_series(a[0],dict(y=a[1]/float(extra['nominal_eps'])),cad)
            dt=max(cad,round(float(np.median(np.diff(t)))*86400)/86400)
            products[s]=add(t,b['y'],s,dt,'direct')
    yield 'hybrid',[d for d in products.values() if d is not None]


def measure(task):
    star,group,series,chosen,extra,asteroid=task
    visits=[]
    tests=[]
    for label,curves in instruments(star,series,chosen,extra,asteroid):
        for q in group:
            sets=defaultdict(list)
            if q['eligible']=='True':
                for r in ec.visits(q,curves):
                    sets[r['mode']].append(r)
            for mode in ec.METHODS:
                case=q['prediction']+'.'+label+'.'+mode
                info={k:q[k] for k in ('source_id','tic_id','no_nss_solution','new_source','control_tic',
                        'prediction','velocity_mask','node','geometry','eligible','period_days','center_btjd',
                        'central_width_days','duration_days','delta','chi2dof','b','expected_k','valid_rv')}
                info.update(test_id=case,series=label,mode=mode,observations=len(curves))
                lines=sets[mode]
                summary=ec.summarize(lines)
                visits.extend(dict(r,test_id=case) for r in lines)
                tests.append(dict(info,**summary))
    return clean((tests,visits))


def run(smoke,preview,tic,workers,limit):
    assert smoke or not (preview or tic or limit)
    dest=(OUT/'smoke' if smoke else OUT)/'predicted_flux'
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    tasks=list(inputs(pins,preview,tic))
    print('Inputs',len(pins),'stars',len(tasks),flush=True)
    if limit:
        tasks=tasks[:limit]
    assert tasks
    tests=[]
    visits=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(results,epochs) in enumerate(pool.map(measure,tasks),1):
            tests+=results
            visits+=epochs
            if i<=4 or i%100==0:
                print('Measured',i,len(tests),len(visits),flush=True)
    assert len(tests)==len({q['test_id'] for q in tests})
    assert len(visits)==sum(q['attempted'] for q in tests)
    assert sum(v['used'] for v in visits)==sum(q['tested'] for q in tests)
    files={}
    for name,table in [('summary',tests),('visits',visits)]:
        path=(dest if smoke else CAT)/('predicted_'+name+'.csv.gz')
        write(path,table)
        files[path.name]=sha(path)
    stats=dict(stars=len(tasks),tests=len(tests),visits=len(visits),events=sum(v['used'] for v in visits),
               status=Counter(v['status'] for v in visits),hybrid=sum(1 for t in tasks if t[4]),
               repeats=sum(v['tested']>=2 for v in tests))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))

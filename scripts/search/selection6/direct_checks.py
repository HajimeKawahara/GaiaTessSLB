"""Test the direct PRF clocks at unbinned cadence against separate shoulders.

This check only uses the direct image series. A repeat fitted in the
union with supplied sectors can have zero direct visits. A control can
provide other clocks as well as its recovered pulse.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT, OUT, ROOT, dump, sha
from . import local_contrasts as lc
from .catalog import write
from .census import source


def signals(folder,pins):
    unique=set()
    def build(q,kind,p,c,w,sector=None,priority=None):
        sid=q['source_id']
        key=q['event_id'] if kind!='coherent' else sid+'_coherent'
        assert key not in unique
        unique.add(key)
        return dict(event_id=key,source_id=sid,tic_id=q['tic_id'],sample=q['sample'],
                    kind=kind,priority=priority,single_sector=int(sector) if sector else None,
                    duration_days=float(w),center_btjd=float(c),period_days=float(p),
                    no_nss_solution=q['no_nss_solution'],warnings=q.get('warnings'),
                    scale=q.get('same_draw_scale',q.get('within_scale')),
                    predicted=q.get('expected_ppm',q.get('up_predicted_ppm')),
                    point_q995_ppm=q.get('point_q995_ppm'),
                    score=q.get('score',q.get('up_score')),survey_snr=q.get('fit_snr') or q.get('raw_snr'),
                    survey_other=q.get('fit_other_snr') or q.get('raw_other_snr'))
    for r in source(folder/'detector_events.csv.gz',pins):
        yield build(r,r['kind'],r['period_days'],r['center_btjd'],r['fit_duration_days'],
                    r['sector'] if r['kind']=='single' else None,r['priority'])
    for r in source(folder/'detector_weak.csv.gz',pins):
        if r['direction']=='up':
            yield build(r,'weak',r['period_days'],r['center_btjd'],r['duration_days'],r['sector'],'weak')
    for r in source(folder/'detector_coherent.csv.gz',pins):
        yield build(r,'coherent',r['up_period'],r['up_center'],r['up_width'],
                    priority='inspect' if r['inspect']=='True' else 'comparison')


def tasks(pins,preview):
    test=OUT/'smoke'
    folder=test/'detector_search' if preview else CAT
    native=test/preview if preview else CAT
    if preview and (test/'detector_search/checks.json').is_file():
        from . import load
        inputs=load(test/'detector_search/checks.json')['inputs']
        assert str((native/'detector_series.csv.gz').relative_to(ROOT)) in inputs
    by_sid=defaultdict(list)
    for signal in signals(folder,pins):
        by_sid[signal['source_id']].append(signal)
    clocks={v['source_id']:v for v in source(folder/'detector_search.csv.gz',pins)}
    series={v['source_id']:v for v in source(native/'detector_series.csv.gz',pins)}
    assert clocks.keys()<=series.keys() and by_sid.keys()<=clocks.keys()
    for sid,entries in by_sid.items():
        search=clocks[sid]
        ref=series[sid]
        assert search['tic_id']==ref['tic_id'] and search['nominal_eps']==ref['nominal_eps']
        sectors=[int(k) for k in search['tested'].split()]
        assert len(sectors)==int(search['direct']) and sectors
        for q in entries:
            assert q['tic_id']==ref['tic_id']
            q.update(new_source=ref['new_source'],control_tic=ref['control_tic'],
                     direct=search['direct'],all_sectors=search['all_sectors'],
                     scale_band=ref['photometric_scale'])
        yield ref,sectors,entries


def centers(signal,s,curve):
    p,c=signal['period_days'],signal['center_btjd']
    if signal['single_sector']:
        if s==signal['single_sector']:
            yield 0,c
        return
    first,last=curve[0,[0,-1]]
    for n in range(int(np.ceil((first-c)/p)),int(np.floor((last-c)/p))+1):
        yield n,c+n*p


def measure(task):
    ref,sectors,events=task
    path=ROOT/ref['file']
    assert sha(path)==ref['sha256']
    with np.load(path) as data:
        curves={s:data['s'+str(s)] for s in sectors}
    summary=[]
    all_visits=[]
    for q in events:
        for mode,side in [('near',lc.NEAR),('far',lc.FAR)]:
            records=[]
            for s,x in curves.items():
                for n,epoch in centers(q,s,x):
                    obs=lc.scan(x,float(ref['nominal_eps']),epoch,q['period_days'],
                                q['duration_days'],q['center_btjd'],side)
                    entry={k:q[k] for k in ('tic_id','event_id','source_id','kind','duration_days')}
                    records.append(dict(entry,mode=mode,sector=s,cycle=n,**obs))
            if q['single_sector']:
                assert len(records)==1
            summary.append(dict(q,mode=mode,**lc.combine(records)))
            all_visits+=records
    return clean((summary,all_visits))


def run(smoke,workers,preview):
    assert smoke or not preview
    dest=OUT/('smoke/direct_checks' if smoke else 'direct_checks')
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    jobs=list(tasks(pins,preview))
    n=sum(len(q) for a,b,q in jobs)
    print('Selected',len(jobs),n,flush=True)
    summary,visits=[],[]
    with ProcessPoolExecutor(workers) as pool:
        for j,(results,v) in enumerate(pool.map(measure,jobs,chunksize=2),1):
            summary+=results
            visits+=v
            if j%500==0:
                print('Checked',j,len(results),len(summary),len(visits),flush=True)
    assert len(summary)==2*n==len({(q['event_id'],q['mode']) for q in summary})
    assert len(visits)==sum(r['visits'] for r in summary)
    files={}
    for name,items in [('direct_checks.csv.gz',summary),('direct_epochs.csv.gz',visits)]:
        path=(dest if smoke else CAT)/name
        write(path,items)
        files[name]=sha(path)
    stats=dict(stars=len(jobs),signals=n,visits=len(visits)//2,
               status=Counter(r['status'] for r in visits),
               measured=Counter(r['mode'] for r in summary if r['measured']),
               no_nss=sum(q['no_nss_solution']=='True' and q['mode']=='near' for q in summary))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',choices=['detector_series','stress_direct'])
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

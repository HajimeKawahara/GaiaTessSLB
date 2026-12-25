"""Complete the TESS image coverage at the selected combined clocks.

Keep each initial direct-sector measurement tied to the same file. Use
the other measurement programs' verified cutouts first, without changing
them. Reserve simultaneous RVS downloads for the RVS acquisition.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import time
from unittest.mock import patch

from . import ROOT,CAT,OUT,load,dump,sha
from . import detector_inputs, direct_images, imaging, lia_images
from .catalog import write
from .census import source
from .epoch_checks import pin

PLACE=OUT/'direct_more/imaging'


def locate(star,s):
    p=lia_images.locate(star,s)
    if p is not None:
        return p
    own=PLACE/star['source_id']/f's{s:04d}.json'
    return own if own.is_file() else None


def groups(pins):
    tests={a['test_id']:a for a in source(CAT/'direct_clocks.csv',pins)}
    data=defaultdict(list)
    for key,q in tests.items():
        a={k:q[k] for k in ('source_id','tic_id','sample','control_tic','new_source','no_nss_solution',
                               'kind','priority','test_id','branch','selection')}
        for k in ('period_days','center_btjd','duration_days'):
            a[k]=float(q[k])
        a['event_id']=key
        data[q['source_id']].append(a)
    events={q['test_id']:q for rows in data.values() for q in rows}
    stamps=defaultdict(dict)
    used=defaultdict(lambda:defaultdict(list))
    models={q['source_id']:q for q in source(CAT/'detector_series.csv.gz',pins)}
    stars={q['source_id']:q for q in source(CAT/'census.csv.gz',pins) if q['source_id'] in data}
    sizes=Counter()
    for v in source(CAT/'direct_opportunities.csv.gz',pins):
        sid,s=v['source_id'],int(v['sector'])
        k=v['test_id']
        q=events[k]
        assert q['source_id']==sid and stars[sid]['tic_id']==v['tic_id']
        n,t=int(v['cycle']),float(v['center_btjd'])
        assert abs(t-q['center_btjd']-n*q['period_days'])<1.e-7
        sizes[k]+=1
        used[sid][s].append((q,n,t))
    assert sizes==Counter({k:int(v['visits']) for k,v in tests.items()})
    for r in source(CAT/'detector_sectors.csv.gz',pins):
        sid,s=r['source_id'],int(r['sector'])
        if sid in used and s in used[sid]:
            assert r['status']=='measured' and s not in stamps[sid]
            stamps[sid][s]=r
    assert data.keys()==used.keys()==stars.keys()
    for sid,items in data.items():
        yield stars[sid],models[sid],items,dict(used[sid]),stamps[sid]


def assigned():
    wanted={q['test_id'] for q in source(CAT/'lia_follow.csv',{})}
    return {(q['source_id'],int(q['sector'])) for q in source(CAT/'lia_epochs.csv.gz',{})
            if q['test_id'] in wanted}


def acquire(check,passes,all_sectors):
    reserved=set() if all_sectors else assigned()
    requests=[]
    shares=[]
    counts=Counter()
    for star,_,events,visits,stamps in groups({}):
        sid=star['source_id']
        for sector,epochs in visits.items():
            if sector in stamps:
                counts['stamp']+=1
            elif locate(star,sector):
                counts['reused']+=1
            elif (sid,sector) in reserved:
                shares.append((sid,sector))
            else:
                priority=min(int(e['priority'] not in ('review','caution','inspect','reference')) for e,n,t in epochs)
                requests.append(((priority,star['no_nss_solution']!='True',int(sid),sector),star,sector))
    requests.sort(key=lambda r:r[0])
    print('Sector images',counts,'RVS pending',len(shares),'needed',len(requests),flush=True)
    print('Request histogram',Counter(s for _,_,s in requests),flush=True)
    if check:
        return
    pins={}
    with patch.object(imaging,'FIELDS',PLACE):
        for j in range(passes):
            failed=[]
            for i,(_,star,s) in enumerate(requests,1):
                sid=star['source_id']
                (PLACE/sid).mkdir(exist_ok=True,parents=True)
                if locate(star,s):
                    continue
                try:
                    imaging.cube(lia_images.match(star,pins),s)
                    assert locate(star,s)
                except Exception as exc:
                    failed.append((_,star,s))
                    print('Retry',j,i,sid,s,str(exc)[:140],flush=True)
                else:
                    print('Retrieved',j,i,sid,s,flush=True)
                time.sleep(2.)
            requests=failed
            if not requests:
                return
            time.sleep(45.)
    raise RuntimeError([(q['source_id'],s) for key,q,s in requests])


def jobs(pins,available=False):
    for star,ref,events,visits,raw in groups(pins):
        sid=star['source_id']
        for s in visits:
            if s in raw:
                continue
            path=locate(star,s)
            if path is None and available:
                continue
            assert path is not None,(sid,s)
            pin(pins,path)
            reply=load(path)
            assert int(reply['sector'])==s and str(reply['source_id'])==sid
            pin(pins,ROOT/reply['path'],reply['sha256'])
            raw[s]=dict(sector=s,file=reply['path'],raw_sha256=reply['sha256'])
        if raw.keys()!=visits.keys():
            assert available
            continue
        yield star,ref,events,visits,raw


def run(fetch,check,smoke,limit,workers,passes,remaining,available):
    if check or fetch:
        return acquire(check,passes,remaining)
    assert smoke or not (limit or available)
    assert not remaining
    dest=OUT/('smoke/direct_more' if smoke else 'direct_more')
    dest.mkdir(exist_ok=True,parents=True)
    out=dest if smoke else CAT
    pins={}
    tasks=list(jobs(pins,available))
    detector_inputs.grid(pins)
    print('Targets',len(tasks),sum(len(q[3]) for q in tasks),flush=True)
    if limit:
        tasks=tasks[:limit]
    rows,visits=[],[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(data,detail,refs) in enumerate(pool.map(direct_images.measure,tasks),1):
            for path,h in refs.items():
                assert pins[path]==h
            rows+=data
            visits+=detail
            if i%25==0:
                print('Checked',i,len(rows),len(visits),flush=True)
    assert len(rows)==len({r['event_id'] for r in rows})
    assert sum(r['visits'] for r in rows)==len(visits)==len({(q['event_id'],q['cycle'],q['sector']) for q in visits})
    files={}
    for name,items in [('direct_all_images.csv',rows),('direct_all_epochs.csv.gz',visits)]:
        path=out/name
        write(path,items)
        files[name]=sha(path)
    stats=dict(stars=len(tasks),tests=len(rows),visits=len(visits),status=Counter(r['status'] for r in visits),
               measured=sum(r['measured']>0 for r in rows),multiple=sum(r['measured']>=2 for r in rows),
               selected=sum(v['selected'] for v in visits))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for opt in ('check','fetch','smoke','remaining','available'):
        cli.add_argument('--'+opt,action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--passes',type=int,default=3)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))

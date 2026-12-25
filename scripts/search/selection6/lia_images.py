"""Locate and remeasure TESS images at the preselected LIA clocks.

The timestamps come from the binned light curves. Each clock has its
own tested exposures, one visit per cycle. Use all standard detector
images where available, then existing field cutouts and new 9 x 9
cutouts for the otherwise missing sectors. The two photometric tests
use the same TESS exposures.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import time
from unittest.mock import patch

from . import ROOT,CAT,OUT,dump,sha,load
from . import detector_inputs, direct_images, imaging
from .catalog import write
from .census import BATCH,source
from .roster import BATCHES
from .epoch_checks import pin

AREA=OUT/'lia_images/imaging'


def locate(star,s):
    sid=star['source_id']
    _,base,_=BATCH.get(star['sample'],BATCH['main'])
    other=BATCHES.get(star['sample'],base)
    scopes=[base/'imaging',other/'imaging',base/'repeat_images/imaging',base/'crossings/imaging',
            base/'conditional/imaging',base/'alternative/imaging',base/'single_images/imaging',
            detector_inputs.FIELDS,AREA]
    name=f's{s:04d}.json'
    return next((scope/sid/name for scope in scopes if (scope/sid/name).is_file()),None)


def visits(preview,pins):
    decision=OUT/'smoke/lia_sides' if preview else CAT
    base=OUT/'smoke/lia_search' if preview else CAT
    chosen={q['test_id']:q for q in source(decision/'lia_follow.csv',pins)}
    stars={v['source_id'] for v in chosen.values()}
    times=defaultdict(lambda:defaultdict(list))
    local=defaultdict(dict)
    counts=Counter()
    for r in source(CAT/'detector_sectors.csv.gz',pins):
        if r['source_id'] in stars and r['status']=='measured':
            local[r['source_id']][int(r['sector'])]=r
    events=defaultdict(list)
    data={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in stars}
    for k,r in chosen.items():
        sid=r['source_id']
        a={j:r[j] for j in ('source_id','tic_id','sample','control_tic','new_source','no_nss_solution',
                             'branch','clock','selection','shoulders','scale_match','impact','point_ppm','score')}
        for j in ('period_days','center_btjd','duration_days'):
            a[j]=float(r[j])
        a.update(event_id=k,test_id=k,kind='lia')
        events[sid].append(a)
    lookup={q['test_id']:q for group in events.values() for q in group}
    for r in source(base/'lia_epochs.csv.gz',pins):
        k=r['test_id']
        if k in chosen:
            sid=r['source_id']
            n=int(r['cycle'])
            t=float(r['center_btjd'])
            e=lookup[k]
            assert r['tic_id']==data[sid]['tic_id']==e['tic_id']
            assert abs(e['center_btjd']+n*e['period_days']-t)<1.e-7
            counts[k]+=1
            times[sid][int(r['sector'])].append((e,n,t))
    assert counts==Counter({k:int(q['number']) for k,q in chosen.items()})
    for sid,tests in events.items():
        yield data[sid],tests,dict(times[sid]),local[sid]


def match(star,pins):
    _,base,_=BATCH.get(star['sample'],BATCH['main'])
    file=BATCHES.get(star['sample'],base)/'targets'/(star['source_id']+'.json')
    pin(pins,file)
    result=load(file)['match']
    assert result['source_id']==star['source_id'] and result['tic_id']==star['tic_id']
    return result


def acquire(check,preview,passes):
    pins={}
    missing=[]
    tasks=list(visits(preview,pins))
    active=0
    for star,tests,times,local in tasks:
        for s in times:
            active+=1
            if s not in local and not locate(star,s):
                missing.append((star,s))
    print('Coverage',len(tasks),active,'missing',len(missing),flush=True)
    if check:
        return
    with patch.object(imaging,'FIELDS',AREA):
        for trial in range(passes):
            failed=[]
            for i,(star,s) in enumerate(missing,1):
                sid=star['source_id']
                (AREA/sid).mkdir(exist_ok=True,parents=True)
                try:
                    imaging.cube(match(star,pins),s)
                    assert locate(star,s)
                except Exception as exc:
                    print('Retry',trial,i,star['tic_id'],s,str(exc)[:120],flush=True)
                    failed.append((star,s))
                else:
                    print('Frame',i,star['tic_id'],s,flush=True)
                time.sleep(2.)
            missing=failed
            if not missing:
                return
            time.sleep(30.)
    raise RuntimeError([(star['source_id'],s) for star,s in missing])


def jobs(preview,pins):
    for star,tests,times,local in visits(preview,pins):
        sid=star['source_id']
        target=match(star,pins)
        level='T' if target.get('tmag') not in (None,'') else 'G'
        mag=float(target['tmag'] if level=='T' else star['g_mag'])
        reference=dict(photometric_scale=level,magnitude=mag,nominal_eps=10.**(.4*(20.44-mag)))
        raw={}
        for s in times:
            if s in local:
                raw[s]=local[s]
                continue
            path=locate(star,s)
            assert path is not None,(sid,s)
            pin(pins,path)
            cube=load(path)
            assert int(cube['sector'])==s and str(cube['source_id'])==sid
            pin(pins,ROOT/cube['path'],cube['sha256'])
            raw[s]=dict(sector=s,file=cube['path'],raw_sha256=cube['sha256'])
        yield star,reference,tests,times,raw


def run(fetch,check,smoke,preview,workers,passes):
    if check or fetch:
        return acquire(check,preview,passes)
    assert smoke or not preview
    dest=OUT/('smoke/lia_images' if smoke else 'lia_images')
    dest.mkdir(exist_ok=True,parents=True)
    out=dest if smoke else CAT
    pins={}
    tasks=list(jobs(preview,pins))
    detector_inputs.grid(pins)
    images,epochs=[],[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(data,detail,refs) in enumerate(pool.map(direct_images.measure,tasks),1):
            for path,h in refs.items():
                assert pins[path]==h
            images+=data
            epochs+=detail
            if i%10==0:
                print('Checked',i,len(images),len(epochs),flush=True)
    assert len(images)==len({q['test_id'] for q in images})
    assert sum(q['visits'] for q in images)==len(epochs)==len({(q['event_id'],q['cycle']) for q in epochs})
    files={}
    for name,items in [('lia_images.csv',images),('lia_image_epochs.csv.gz',epochs)]:
        path=out/name
        write(path,items)
        files[name]=sha(path)
    stats=dict(stars=len(tasks),tests=len(images),epochs=len(epochs),status=Counter(r['status'] for r in epochs),
               measured=sum(r['measured']>0 for r in images),absent=sum(r['no_nss_solution']=='True' for r in images))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('check','fetch','smoke','preview'):
        cli.add_argument('--'+arg,action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--passes',type=int,default=4)
    run(**vars(cli.parse_args()))

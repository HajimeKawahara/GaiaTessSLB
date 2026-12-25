"""Inventory TESS images for a repeat test conditioned on single pulse times.

Use every usable TESS sector on each star with an additional single
or weak detection selected for Gaia epoch checks. Include four controls.
Check the original detector files first, then the image archives of
the direct, preliminary-RVS and long-period searches. Reserve shared downloads for the other image surveys.
"""
import argparse
from collections import defaultdict,Counter
import time
from unittest.mock import patch

from . import CAT,OUT,ROOT,load,sha,dump
from . import direct_coverage as coverage,stack_frames,imaging,lia_images
from .census import source
from .catalog import write
from .epoch_checks import pin

PLACE=OUT/'anchor_frames/imaging'


def interests(pins):
    rows=defaultdict(list)
    for q in source(CAT/'direct_clocks.csv',pins):
        if (q['kind'] in ('single','weak') or (q['control_tic'] and q['kind']=='coherent')):
            rows[q['source_id']].append(q)
    assert sum(1 for g in rows.values() for q in g if q['control_tic'])==4
    return rows


def inventory(pins):
    ids=set(interests(pins))
    sectors=coverage.sectors(ids,pins)
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in ids}
    images={(r['source_id'],int(r['sector'])):r for r in source(CAT/'detector_sectors.csv.gz',pins)
            if r['source_id'] in ids and r['status']=='measured'}
    for sid in sorted(ids,key=int):
        star=stars[sid]
        for n,meta in sorted(sectors[sid].items()):
            info=dict(source_id=sid,sector=n,tic_id=star['tic_id'],sample=star['sample'],
                     first_btjd=meta['first_btjd'],last_btjd=meta['last_btjd'],control_tic=star['control_tic'])
            if meta.get('direct'):
                stamp=images[sid,n]
                assert stamp['origin']==meta['direct']
                path=stamp['file']
                digest=stamp['raw_sha256']
                ref='detector'
            else:
                q=stack_frames.locate(star,n)
                ref='field'
                if q is None:
                    q=PLACE/sid/f's{n:04d}.json'
                    ref='additional'
                if not q.exists():
                    yield star,n,None
                    continue
                pin(pins,q)
                m=load(q)
                assert m['source_id']==sid and int(m['sector'])==n
                path,digest=m['path'],m['sha256']
                info['metadata']=str(q.relative_to(ROOT))
            pin(pins,ROOT/path,digest)
            yield star,n,dict(info,origin=ref,file=path,raw_sha256=digest)


def fetch(requests,passes):
    pins={}
    with patch.object(imaging,'FIELDS',PLACE):
        for j in range(passes):
            todo=[]
            for i,(r,s) in enumerate(requests,1):
                sid=r['source_id']
                (PLACE/sid).mkdir(exist_ok=True,parents=True)
                if stack_frames.locate(r,s) is not None:
                    continue
                try:
                    data=imaging.cube(lia_images.match(r,pins),s)
                    assert data['source_id']==sid and data['sector']==s
                except Exception as exc:
                    todo.append((r,s))
                    print('Retry',j,i,sid,s,str(exc)[:140],flush=True)
                else:
                    print('Retrieved',j,i,sid,s,flush=True)
                time.sleep(4.)
            if not todo:
                return
            requests=todo
            time.sleep(45.)
    raise RuntimeError([(r['source_id'],s) for r,s in requests])


def run(check,download,smoke,passes):
    pins={}
    records=[]
    missing=[]
    for star,s,stamp in inventory(pins):
        if stamp:
            records.append(stamp)
        else:
            missing.append((star,s))
    ids={r['source_id'] for r in records}
    print('Available',len(records),len(ids),'missing',len(missing),flush=True)
    if check:
        return
    if download:
        return fetch(missing,passes)
    assert not missing
    assert len(records)==len({(r['source_id'],r['sector']) for r in records})
    assert ids==set(interests(pins))
    dest=(OUT/'smoke' if smoke else OUT)/'anchor_frames'
    dest.mkdir(exist_ok=True,parents=True)
    file=(dest if smoke else CAT)/'anchor_assets.csv.gz'
    write(file,records)
    counts=dict(stars=len(ids),sectors=len(records),origin=Counter(q['origin'] for q in records))
    dump(dest/'checks.json',dict(summary=counts,inputs=pins,files={file.name:sha(file)}))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--passes',type=int,default=4)
    run(**vars(cli.parse_args()))

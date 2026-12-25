"""Use all available TESS sectors for the additional sampled-clock checks.

Reuse positions, stamps and photometric operators of the other searches.
Fetch any missing material for the additional targets independently of
which of the two polarities triggered the inspection.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import OUT,CAT,ROOT,sha,load,dump
from . import pulse_panel,pulse_input,opportunity_images as images,arc_rates,detector_inputs
from .catalog import write
from .epoch_checks import pin,ASTEROID

STORE=pulse_input.DATA/'imaging'


def field(star,pins,store=STORE):
    if pulse_input.part(star):
        return images.neighbors(star,pins)
    with patch.object(images,'STORE',store):
        return images.neighbors(star,pins)


def inventory(stars,pins,store=STORE):
    for inside in (True,False):
        group=[r for r in stars if pulse_input.part(r)==inside]
        if group:
            with patch.object(images,'STORE',images.STORE if inside else store):
                yield from images.inventory(group,pins)


def run(smoke,preview,fetch,fields,check,workers,passes,wd_extra=False):
    assert smoke or not preview
    pins={}
    stars,_=pulse_input.sample(pins,preview,wd_extra)
    store=pulse_input.WD/'imaging' if wd_extra else STORE
    prefix='wd_' if wd_extra else 'pulse_'
    outside=[r for r in stars if not pulse_input.part(r)]
    if fields:
        assert not smoke
        with patch.object(images,'STORE',store):
            return images.region(outside,passes)
    missing=[]
    covered=defaultdict(list)
    for star,q in inventory(stars,pins,store):
        if q.get('file'):
            covered[q['source_id']].append(q)
        elif not pulse_input.part(star):
            missing.append((star,q['sector']))
    print('Stars',len(stars),'outside',len(outside),'added stamps needed',len(missing),flush=True)
    if fetch:
        assert not smoke
        with patch.object(images.af,'PLACE',store):
            return images.af.fetch(missing,passes)
    root=(OUT/'smoke' if smoke else OUT)/(prefix+'images')
    folder=root/'series'
    tasks=[]
    index=[]
    pin(pins,ASTEROID)
    asteroid=float(load(ASTEROID)['center_btjd'])
    detector_inputs.grid(pins)
    for star in stars:
        sid=star['source_id']
        try:
            neighbors=field(star,pins,store)
        except FileNotFoundError:
            print('Needs field',star['tic_id'],flush=True)
            continue
        records=covered[sid]
        if len(records)!=int(star['total_sectors']):
            print('Needs images',star['tic_id'],len(records),star['total_sectors'],flush=True)
            continue
        assert len({r['sector'] for r in records})==len(records)
        level,={float(q['nominal_eps']) for q in records}
        for q in records:
            pin(pins,ROOT/q['file'],q['raw_sha256'])
            index.append(dict(q,field=len(neighbors)))
        tasks.append((star,level,records,neighbors,asteroid,folder/(sid+'.npz')))
    print('Ready',len(tasks),'sectors',len(index),flush=True)
    if check:
        return
    assert preview or len(tasks)==len(stars)
    folder.mkdir(exist_ok=True,parents=True)
    rates=[]
    files={}
    with ProcessPoolExecutor(workers) as pool:
        for i,(data,refs,digest) in enumerate(pool.map(arc_rates.process,tasks),1):
            for k,h in refs.items():
                assert pins[k]==h
            sid=data[0]['source_id']
            files['series/'+sid+'.npz']=digest
            rates.extend(data)
            print(i,data[0]['tic_id'],len(data),flush=True)
    assert len(rates)==len(index)
    for name,table in [('images',index),('rates',rates)]:
        path=(root if smoke else CAT)/(prefix+name+'.csv.gz')
        write(path,table)
        files[path.name]=sha(path)
    stats=dict(stars=len(tasks),sectors=len(index),status=Counter(v['status'] for v in rates),
               samples=sum(q.get('n',0) for q in rates),masked=sum(q.get('masked',0) for q in rates))
    dump(root/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--wd-extra',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    mode=cli.add_mutually_exclusive_group()
    for k in ('fetch','fields','check'):
        mode.add_argument('--'+k,action='store_true')
    cli.add_argument('--passes',type=int,default=5)
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))

"""Extract native rates on all opportunity sectors from the recorded images.

Retain the same target, neighboring sources, field components and asteroid
mask as the other native search. Include both the projected rates and the
simultaneous estimates so the two are comparable on matched detections.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import CAT,OUT,ROOT,sha,load,dump
from . import arc_rates as rates,opportunity_images as images,detector_inputs
from .catalog import write
from .census import source
from .epoch_checks import pin,ASTEROID


def jobs(preview,pins,path):
    detector_inputs.grid(pins)
    pin(pins,ASTEROID)
    asteroid=float(load(ASTEROID)['center_btjd'])
    base=OUT/'smoke/opportunity_images' if preview else CAT
    sectors=defaultdict(list)
    for q in source(base/'opportunity_images.csv.gz',pins):
        pin(pins,ROOT/q['file'],q['raw_sha256'])
        sectors[q['source_id']].append(q)
    stars=images.oi.subset(pins)
    assert preview or len(sectors)==len(stars)
    for r in stars:
        sid=r['source_id']
        if sid not in sectors:
            continue
        field=images.neighbors(r,pins)
        info=sectors[sid]
        assert len(info)==int(r['total_sectors'])
        assert all(int(q['field'])==len(field) for q in info)
        level,={float(q['nominal_eps']) for q in info}
        yield r,level,info,field,asteroid,path/(sid+'.npz')


def run(smoke,preview,workers,limit):
    assert smoke or not (preview or limit)
    root=(OUT/'smoke' if smoke else OUT)/'opportunity_rates'
    series=root/'series'
    series.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(jobs(preview,pins,series))[:limit]
    print('Stars',len(tasks),flush=True)
    rows=[]
    files={}
    with ProcessPoolExecutor(workers) as pool:
        for i,(data,refs,digest) in enumerate(pool.map(rates.process,tasks),1):
            for p,h in refs.items():
                assert pins[p]==h
            sid=data[0]['source_id']
            files['series/'+sid+'.npz']=digest
            rows.extend(data)
            if i<=4 or i%20==0:
                print('Measured',i,len(rows),flush=True)
    assert len(tasks)==len(files) and len(rows)==sum(len(q[2]) for q in tasks)
    path=(root if smoke else CAT)/'opportunity_rates.csv.gz'
    write(path,rows)
    files[path.name]=sha(path)
    stats=dict(stars=len(tasks),sectors=len(rows),status=Counter(r['status'] for r in rows),
               cropped=sum(bool(r.get('cropped')) for r in rows),
               exposures=sum(r.get('n',0) for r in rows),masked=sum(r.get('masked',0) for r in rows))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))

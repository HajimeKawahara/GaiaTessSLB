"""Apply the TESS-spacecraft JPL checks to the extension visits.

Check the singles selected for image follow-up, every faint repeat, and
boundary repeat visits that meet the same per-visit conditions as the main
survey. Keep the original center test and the linear sweep distinct.
"""
import argparse
import csv
import gzip
import time
from unittest.mock import patch

import requests

from . import ROOT,dump,sha
from .extension_singles import configure


def paths(r):
    from . import OUT,CAT
    from .image_visits import find
    s = int(r['sector'])
    sid = r['source_id']
    assert r['sample']==CAT.name
    cube = find(sid,f's{s:04d}.json')
    assert cube.is_file()
    label = f"{r['tic_id']}_s{s:04d}_{float(r['center_btjd']):.6f}"
    dest = OUT/'extension_objects/queries'/label
    old = OUT/'repeat_objects/queries'/label
    return OUT/'targets'/(sid+'.json'),cube,dest,old


def visits(preview,pins):
    from . import OUT,CAT,crossings,repeat_objects
    from .epoch_checks import pin
    from .roster import records,index
    single = (OUT/'smoke/extension_singles' if preview else CAT)/'single_images.csv'
    pin(pins,single)
    for r in records(single):
        name = 'low' if r['group']=='weak' else 'main'
        yield name,'',{k:r[k] for k in crossings.COLUMNS}
    base = OUT/'smoke/catalog' if preview else CAT
    file = base/'repeated.csv'
    pin(pins,file)
    events = index(file,'event_id')
    if not events:
        return
    path = base/'image_visits.csv.gz'
    pin(pins,path)
    with gzip.open(path,'rt',newline='') as f:
        for r in csv.DictReader(f):
            q = events[r['event_id']]
            assert all(q[k]==r[k] for k in ('tic_id','source_id'))
            if repeat_objects.include(r,q):
                yield 'repeat',int(r['cycle']),{k:r.get(k) or q[k] for k in crossings.COLUMNS}


def run(sample,smoke,preview,fetch,passes):
    assert not preview or smoke
    configure(sample)
    from . import OUT,CAT,crossings,swept
    from .catalog import write
    dest = OUT/('smoke/extension_objects' if smoke else 'extension_objects')
    dest.mkdir(parents=True,exist_ok=True)
    table = dest if smoke else CAT
    pins,results,bodies = {},[],[]
    requested = list(visits(preview,pins))
    remaining = list(requested)
    assert len(requested)==len({(q['event_id'],cycle) for _,cycle,q in requested})
    print('Visits',len(requested),flush=True)
    with patch.object(crossings,'paths',paths):
        for turn in range(passes if fetch else 1):
            failed = []
            for name,cycle,r in remaining:
                try:
                    q,_,items = crossings.inspect(r,fetch)
                except (requests.RequestException,ValueError) as exc:
                    if not fetch or turn+1>=passes:
                        raise
                    print(r['tic_id'],'retry',str(exc)[:100],flush=True)
                    failed.append((name,cycle,r))
                    continue
                for k,h in items.items():
                    assert pins.setdefault(k,h)==h
                _,_,loc,old = paths(r)
                f = (old if (old/'jpl_id.json').is_file() else loc)/'jpl_id.json'
                q.update(cycle=cycle,sample_test=name)
                status,m = swept.inspect(name,q,f,pins)
                q.update(window_hits=status['window_hits'],additional_hits=status['additional_hits'])
                results.append(q)
                bodies.extend(m)
                print(len(results),name,r['tic_id'],r['sector'],q['within_radius'],q['window_hits'],flush=True)
            if not failed:
                break
            remaining = failed
            time.sleep(18)
    assert len(results)==len(requested)
    if fetch:
        return
    files = {}
    for name,entries in [('moving_windows.csv',results),('moving_objects.csv.gz',bodies)]:
        write(table/name,entries)
        files[name] = sha(table/name)
    stats = dict(visits=len(results),events=len({q['event_id'] for q in results}),
                 stars=len({q['source_id'] for q in results}),objects=len(bodies),
                 center=sum(q['within_radius'] for q in results),
                 additional=sum(q['additional_hits'] for q in results),
                 windows=sum(q['window_hits']>0 for q in results))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sample',choices=['faint','edge'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--passes',type=int,default=6)
    run(**vars(cli.parse_args()))

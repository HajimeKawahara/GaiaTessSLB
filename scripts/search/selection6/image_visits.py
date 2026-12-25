"""Prepare the chosen visits for a uniform image comparison of repeated events.

Reuse existing 9 by 9 cutouts and field lists without changing any earlier
inputs. A new directory holds missing products and the temporal tests.
"""
import argparse
import csv
import gzip
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import time

from . import CAT, OUT, ROOT, sha, load, dump, imaging
from .roster import records

AREA = OUT/'repeat_images'
NEW = AREA/'imaging'
SOURCES = (OUT/'imaging',OUT/'crossings/imaging',NEW)


def visits():
    items = {e['event_id']:e for e in records(CAT/'repeated.csv')}
    assert all(e['sample']=='primary' for e in items.values())
    selected = defaultdict(list)
    with gzip.open(CAT/'visits.csv.gz','rt') as f:
        for v in csv.DictReader(f):
            k = v['event_id']
            e = items[k]
            if v['width']!=e['preferred_width'] or v['omitted_asteroid']=='True':
                continue
            assert v['omitted_asteroid']=='False' and v['series']=='raw'
            assert e['source_id']==v['source_id'] and e['tic_id']==v['tic_id']
            selected[k].append(v)
    assert selected.keys()==items.keys()
    for k,entries in selected.items():
        assert len({v['cycle'] for v in entries})==len(entries)
    return items,selected


def rank(r):
    return (r['priority']!='reference',r['priority']!='review',r['no_astro_two_body']!='True',
            float(r['period_days'])<100,r['priority']=='screen',r['event_id'])


def find(sid, name):
    for place in SOURCES:
        path = place/sid/name
        if path.exists():
            return path
    return NEW/sid/name


def pairs():
    events,selected = visits()
    task = {}
    for event in sorted(events.values(),key=rank):
        for v in selected[event['event_id']]:
            task.setdefault((v['source_id'],int(v['sector'])),v['tic_id'])
    return task


def fetch(mode,workers,check=False):
    task = pairs()
    if mode=='fields':
        task = {(s,None):v for (s,_),v in task.items()}
    imaging.FIELDS = NEW
    def get(pair):
        sid, s = pair
        name = 'field.json' if s is None else f's{s:04d}.json'
        path = find(sid,name)
        if not path.exists():
            if check:
                return 'missing'
            t = load(OUT/'targets'/(sid+'.json'))['match']
            assert t['source_id']==sid and t['tic_id']==task[pair]
            path.parent.mkdir(exist_ok=True,parents=True)
            for i in range(3):
                try:
                    if s is None:
                        imaging.field(t)
                    else:
                        imaging.cube(t,s)
                    break
                except Exception as exc:
                    if i==2:
                        return str(exc)[:220]
                    time.sleep(9+7*i)
        r = load(path)
        if s is None:
            p = path.with_suffix('.csv')
        else:
            assert r['sector']==s and r['source_id']==sid
            p = ROOT/r['path']
        assert p.is_file() and sha(p)==r['sha256']
        return ''
    errors = {}
    print(mode,len(task),'fields or pairs, verifying existing products first')
    with ThreadPoolExecutor(workers) as pool:
        for i,(pair,issue) in enumerate(zip(task,pool.map(get,task)),1):
            if issue:
                errors[str(pair)] = issue
                if not check:
                    print('Retry needed',pair,issue,flush=True)
            if i%100==0 or i==len(task):
                print(mode,i,len(task),'missing',len(errors),flush=True)
    if not check:
        dump(AREA/(mode+'_problems.json'),errors)
        if errors:
            raise RuntimeError('Retry unresolved products')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['fields','images'])
    cli.add_argument('--workers',type=int,choices=[1,2,3,4],default=1)
    cli.add_argument('--check',action='store_true')
    opt = cli.parse_args()
    fetch(**vars(opt))

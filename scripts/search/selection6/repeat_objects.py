"""Check selected repeat visits against JPL from the location of TESS.

Use the original center of each visit, including negative ones for the
longer-period cases absent from NSS. Reuse identical requests. This tests
only the known objects near the observed sightline at the center time.
"""
import argparse
import csv
import gzip
import time
from unittest.mock import patch

import requests
from . import CAT, OUT, ROOT, load, dump, sha
from . import crossings
from .catalog import write
from .epoch_checks import pin
from .image_visits import find
from .roster import index


def include(v,r):
    if r['sample']=='faint':
        return True
    p = float(r['period_days'])
    b = float(v['pc4_snr'] or -99)
    z = float(v['local_snr'] or -99)
    if r['no_nss_solution']=='True':
        return p>=10. or b>=2.5 or z>=4.5
    if r['new_source']=='True' and p>=10. and 'dip' not in r['warnings']:
        return b>=3. or z>=4.5
    return r['tic_id']=='92442500' and max(z,b)>=3.


def cases(root,pins):
    for name in ('image_visits.csv.gz','repeated.csv'):
        pin(pins,root/name)
    events = index(root/'repeated.csv','event_id')
    with gzip.open(root/'image_visits.csv.gz','rt',newline='') as f:
        for v in csv.DictReader(f):
            r = events[v['event_id']]
            assert v['source_id']==r['source_id'] and v['tic_id']==r['tic_id']
            if include(v,r):
                yield {k:v.get(k) or r[k] for k in crossings.COLUMNS},int(v['cycle'])


def paths(event):
    folder = OUT/'repeat_objects'
    sid = event['source_id']
    s = int(event['sector'])
    assert event['sample'] in ('primary','faint')
    cube = find(sid,f's{s:04d}.json')
    assert cube.exists()
    label = f"{event['tic_id']}_s{s:04d}_{float(event['center_btjd']):.6f}"
    dest = folder/'queries'/label
    legacy = OUT/'skybot'/label
    for loc in [OUT/'long_profiles/queries',OUT/'crossings/queries',OUT/'single_images/queries',
                OUT/'single_pair/queries',OUT/'skybot']:
        if (loc/label/'jpl_id.json').is_file():
            legacy = loc/label
            break
    return OUT/'targets'/(sid+'.json'),cube,dest,legacy


def execute(fetch,smoke,preview,passes):
    assert smoke or not preview
    source = OUT/'smoke/catalog' if preview else CAT
    dest = OUT/('smoke/repeat_objects' if smoke else 'repeat_objects')
    dest.mkdir(exist_ok=True,parents=True)
    table = dest if smoke else CAT
    inputs = {}
    checks,near = [],[]
    ordered = list(cases(source,inputs))
    assert ordered and len({(r['event_id'],cycle) for r,cycle in ordered})==len(ordered)
    ordered.sort(key=lambda v:(v[0]['tic_id'] not in ('8919204','157250996','402040700'),v[0]['tic_id'],v[1]))
    print('Visits',len(ordered),'stars',len(set(v['source_id'] for v,_ in ordered)),flush=True)
    for attempt in range(passes if fetch else 1):
        retry = []
        for r,cycle in ordered:
            try:
                q,matches,files = crossings.inspect(r,fetch)
            except (requests.exceptions.RequestException,ValueError) as exc:
                if not fetch:
                    raise
                print('Retry',r['event_id'],cycle,str(exc)[:150],flush=True)
                retry.append((r,cycle))
                continue
            for name,h in files.items():
                assert inputs.setdefault(name,h)==h
            checks.append(dict(q,cycle=cycle))
            near.extend(dict(m,cycle=cycle) for m in matches)
            if matches or len(checks)%10==0:
                print(len(checks),r['tic_id'],r['sector'],cycle,q['within_radius'],q['nearest'],q['nearest_arcsec'],flush=True)
        if not retry:
            break
        ordered = retry
        print('Incomplete',len(retry),flush=True)
        time.sleep(15)
    assert not retry
    if fetch:
        return
    assert len(checks)==len(ordered)
    files = {}
    for fn,data in [('repeat_objects.csv',checks),('repeat_matches.csv',near)]:
        write(table/fn,data)
        files[fn] = sha(table/fn)
    stats = dict(visits=len(checks),epochs=len({r['query_sha256'] for r in checks}),
                 events=len({r['event_id'] for r in checks}),stars=len({r['source_id'] for r in checks}),
                 matches=len(near),objects=len({q['object'] for q in near}))
    dump(dest/'checks.json',dict(inputs=inputs,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--passes',type=int,default=4)
    with patch.object(crossings,'paths',paths):
        execute(**vars(cli.parse_args()))

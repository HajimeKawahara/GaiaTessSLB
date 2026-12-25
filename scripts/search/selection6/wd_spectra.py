"""Assess the target and antipodal velocity hypotheses for the WD follow-up.

Use the same 22 stars as in the image-location and ground checks. Keep
the orbit-sample clocks and independent Gaia-centered timing fits separate.
The RVS data may contribute to the Gaia solution and offer supporting
information for stars without individual epoch velocities.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import time
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from scripts.search.selection3_review import clean
from . import CAT,OUT,FITS,sha,dump,load
from . import gaia_rvs as sp,ca_panel as cp,ca_spectra as ca
from .roster import BATCHES
from .census import BATCH,source
from .epoch_checks import pin
from .catalog import write

from . import arc_spectra

CACHE=OUT/'wd_rvs/bundles'


def candidates(preview,pins):
    flags={}
    for folder in ('gaia_light','extra_light'):
        for q in source(OUT/folder/'flags.csv',pins):
            assert q['source_id'] not in flags
            flags[q['source_id']]=int(q['has_epoch_rvs'])
        pin(pins,OUT/folder/'flags.json')
    rows=list(source(CAT/'wd_clocks.csv',pins))
    keep={r['source_id'] for r in rows if r['primary']=='True'}
    desired={}
    for q in rows:
        s=q['source_id']
        if s not in keep:
            continue
        row={k:q[k] for k in ('source_id','tic_id','no_nss_solution','new_source','control_tic')}
        item=desired.setdefault(s,dict(row,clocks=0,has_epoch_rvs=flags[s]))
        item['clocks']+=1
    assert len(keep)==22 and sum(r['clocks'] for r in desired.values())==67
    return desired


def inputs(preview,pins):
    desired=candidates(preview,pins)
    found={}
    for folder in (sp.DEST,arc_spectra.CACHE,arc_spectra.PULSE,CACHE):
        with patch.object(sp,'DEST',folder):
            for sid,t in sp.bundles(pins):
                if sid not in desired:
                    continue
                if sid in found:
                    assert set(t['transit_id'])==set(found[sid]['transit_id'])
                    continue
                found[sid]=t
    assert all(desired[s]['has_epoch_rvs']>0 for s in found)
    pending=[s for s,v in desired.items() if v['has_epoch_rvs'] and s not in found]
    print('Panel',len(desired),'available',len(found),'missing',len(pending),
          [desired[s]['tic_id'] for s in pending],flush=True)
    return desired,found,pending


def acquire(preview,download):
    folder=CACHE
    _,_,pending=inputs(preview,{})
    if not download:
        return
    folder.mkdir(exist_ok=True,parents=True)
    with patch.object(sp,'DEST',folder):
        for i in range(0,len(pending),5):
            if i:
                time.sleep(20.)
            sp.fetch(pending[i:i+5])


def tasks(preview,pins,stars,archive,trials):
    catalog={r['source_id']:dict(r,has_epoch_rvs=stars[r['source_id']]['has_epoch_rvs'])
             for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in archive}
    models=defaultdict(list)
    for step in ('wd_clock_orbits','wd_orbits'):
        folder=OUT/('smoke/'+step if preview else step)
        for r in source((folder if preview else CAT)/(step+'.csv'),pins):
            sid=r['source_id']
            if sid not in archive or r['status']!='measured':
                continue
            key=r['test_id']
            path=folder/'fits'/(key+'.json.gz')
            pin(pins,path)
            with gzip.open(path) as f:
                trial=json.load(f)
            assert sid==trial['source_id'] and key==trial['test_id']
            models[sid].append((key,trial))
    if not preview:
        for sid in archive:
            assert sum('.adaptive.' in k for k,_ in models[sid])==stars[sid]['clocks']
    pin(pins,FITS)
    with fits.open(FITS) as hd:
        table=hd[1].data.view(np.recarray)
        for sid in stars:
            if sid not in archive:
                continue
            q=catalog[sid]
            base=BATCHES.get(q['sample']) or BATCH[q['sample']][1]
            path=base/'targets'/(sid+'.json')
            pin(pins,path)
            record=load(path)['match']
            assert sid==record['source_id']
            x=table[int(record['row_index'])]
            selected=[]
            for a in cp.selected(q,x,models[sid]):
                selected.append(a)
                if a['mode']=='central' and (not a['expected_k'] or a['expected_k']>360.):
                    b=dict(a,mode='probe100',model=a['origin']+'.probe100',expected_k=100.,
                           trial_k=a['expected_k'])
                    selected.append(b)
            assert len(selected)==len({v['model'] for v in selected})
            yield q,selected,archive[sid],trials


def run(smoke,preview,trials,workers):
    prefix='wd_'
    assert smoke or (not preview and trials==ca.TRIALS)
    dest=(OUT/'smoke' if smoke else OUT)/(prefix+'spectra')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    stars,archive,pending=inputs(preview,pins)
    assert not pending or preview
    jobs=list(tasks(preview,pins,stars,archive,trials))
    assert len(jobs)==len(archive)
    all_data=defaultdict(list)
    all_data['panel']=[dict(q,downloaded=s in archive) for s,q in stars.items()]
    with ProcessPoolExecutor(workers) as pool:
        for data in pool.map(ca.analyze,jobs):
            for k,v in data.items():
                all_data[k]+=v
            print(data['orbits'][0]['tic_id'],len(data['orbits']),len(data['bootstrap']),flush=True)
    files={}
    for name,values in all_data.items():
        path=(dest if smoke else CAT)/(prefix+'ca_'+name+'.csv.gz')
        write(path,clean(values))
        files[path.name]=sha(path)
    stats={k:len(v) for k,v in all_data.items()}
    stats.update(stars=len(jobs),status=Counter(q['status'] for q in all_data['orbits']),
                 selected=sum(bool(q['usable']) for q in all_data['epochs']))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats,trials=trials,seed=ca.SEED))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--trials',type=int,default=ca.TRIALS)
    args=cli.parse_args()
    if args.check or args.download:
        acquire(args.preview,args.download)
    else:
        run(args.smoke,args.preview,args.trials,args.workers)

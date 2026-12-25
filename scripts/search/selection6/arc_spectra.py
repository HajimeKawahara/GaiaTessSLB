"""Test the signed TESS maxima against the observed Gaia Ca II triplet.

The same measurements can also enter the Gaia epoch velocities. Include
the unconditioned OpenOrbit clock and a low-velocity probe at the exact
phase when a large photocentre speed could exceed the triplet grid.
Probe amplitudes are arbitrary diagnostic references, not predictions.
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

CACHE=OUT/'arc_rvs/bundles'
PULSE=OUT/'pulse_rvs/bundles'
PANEL=('233168175','112585955','154370509','172927062','274625582','232617745','382302753',
       '141096229','408388950','193869596','440909981','7415956','332914134')


def candidates(preview,pins):
    flags={q['source_id']:int(q['has_epoch_rvs']) for q in source(OUT/'gaia_light/flags.csv',pins)}
    pin(pins,OUT/'gaia_light/flags.json')
    tab=OUT/'smoke/arc_review' if preview else CAT
    wanted={}
    for q in source(tab/'arc_review.csv',pins):
        if q['sign']!='1' or q['available']!='True':
            continue
        tags=[]
        if q['tic_id'] in PANEL:
            tags.append('named')
        if q['control_tic']:
            tags.append('reference')
        if q['no_nss_solution']=='True' and q['tail05']=='True':
            tags.append('no NSS')
        if q['consistent']=='True' and q['sides1']=='True':
            tags.append('flanks')
        if not tags:
            continue
        sid=q['source_id']
        row={k:q[k] for k in ('source_id','tic_id','test_id','no_nss_solution','new_source','control_tic')}
        wanted[sid]=dict(row,reason='|'.join(tags),has_epoch_rvs=flags[sid])
    lm=OUT/'smoke/lens_review' if preview else CAT
    for q in source(lm/'lens_review.csv.gz',pins):
        if q['sign']!='1' or q['available']!='True':
            continue
        if not (q['baseline']=='True' or q['control_tic'] or q['tic_id'] in PANEL
                or (q['no_nss_solution']=='True' and q['tail05']=='True')):
            continue
        sid=q['source_id']
        row={k:q[k] for k in ('source_id','tic_id','test_id','no_nss_solution','new_source','control_tic')}
        if sid not in wanted:
            wanted[sid]=dict(row,reason='physical selection',has_epoch_rvs=flags[sid])
        else:
            wanted[sid]['reason']+='|physical selection'
        wanted[sid]['lens_test_id']=q['test_id']
    order=sorted(wanted,key=lambda s:(PANEL.index(wanted[s]['tic_id']) if wanted[s]['tic_id'] in PANEL
                                          else len(PANEL),int(s)))
    return {s:wanted[s] for s in order}


def sampled(pins):
    flags={}
    for folder in ('gaia_light','extra_light'):
        for q in source(OUT/folder/'flags.csv',pins):
            assert q['source_id'] not in flags
            flags[q['source_id']]=int(q['has_epoch_rvs'])
        pin(pins,OUT/folder/'flags.json')
    wanted={}
    for q in source(CAT/'pulse_panel.csv',pins):
        sid=q['source_id']
        row={k:q[k] for k in ('source_id','tic_id','no_nss_solution','new_source','control_tic')}
        entry=wanted.setdefault(sid,dict(row,reason='sampled',clocks=0,has_epoch_rvs=flags[sid]))
        entry['clocks']+=1
    assert len(wanted)==43 and sum(v['clocks'] for v in wanted.values())==197
    return wanted


def inputs(preview,pins,pulse=False):
    desired=sampled(pins) if pulse else candidates(preview,pins)
    found={}
    for folder in ((sp.DEST,CACHE,PULSE) if pulse else (sp.DEST,CACHE)):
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


def acquire(preview,download,pulse=False):
    folder=PULSE if pulse else CACHE
    _,_,pending=inputs(preview,{},pulse)
    if not download:
        return
    folder.mkdir(exist_ok=True,parents=True)
    with patch.object(sp,'DEST',folder):
        for i in range(0,len(pending),5):
            if i:
                time.sleep(20.)
            sp.fetch(pending[i:i+5])


def tasks(preview,pins,stars,archive,trials,pulse=False):
    catalog={r['source_id']:dict(r,has_epoch_rvs=stars[r['source_id']]['has_epoch_rvs'])
             for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in archive}
    models=defaultdict(list)
    for step in (('pulse_orbits',) if pulse else ('arc_orbits','rank_orbits','lens_orbits')):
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
    if pulse and not preview:
        assert all(len(models[sid])==stars[sid]['clocks'] for sid in archive)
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


def run(smoke,preview,trials,workers,pulse=False):
    prefix='pulse_' if pulse else 'arc_'
    assert smoke or (not preview and trials==ca.TRIALS)
    dest=(OUT/'smoke' if smoke else OUT)/(prefix+'spectra')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    stars,archive,pending=inputs(preview,pins,pulse)
    assert not pending or preview
    jobs=list(tasks(preview,pins,stars,archive,trials,pulse))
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
    cli.add_argument('--pulse',action='store_true')
    args=cli.parse_args()
    if args.check or args.download:
        acquire(args.preview,args.download,args.pulse)
    else:
        run(args.smoke,args.preview,args.trials,args.workers,args.pulse)

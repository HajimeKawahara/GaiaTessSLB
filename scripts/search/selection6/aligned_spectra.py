"""Recheck Ca-triplet signatures with pulses at the recorded TESS cycles.

The velocity templates depend on the time of conjunction. The original
catalog fits and all exposures are shared with the earlier comparison.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import numpy as np
from astropy.io import fits
from scripts.search.selection3_review import clean
from . import CAT,OUT,FITS,sha,dump,load
from . import ca_panel as cp,ca_spectra as ca
from .roster import BATCHES
from .census import BATCH,source
from .epoch_checks import pin
from .catalog import write

from .arc_spectra import inputs


def tasks(pins,stars,archive,trials):
    catalog={r['source_id']:dict(r,has_epoch_rvs=stars[r['source_id']]['has_epoch_rvs'])
             for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in archive}
    models=defaultdict(list)
    folder=OUT/'aligned_orbits'
    for r in source(CAT/'aligned_orbits.csv',pins):
        sid=r['source_id']
        if sid not in archive or r['status']!='measured':
            continue
        key=r['test_id']
        path=folder/'fits'/(key+'.json.gz')
        pin(pins,path)
        with gzip.open(path) as f:
            trial=json.load(f)
        assert sid==trial['source_id'] and key==trial['test_id']
        centers=trial['record']['centers']
        assert len(centers)==int(r['n_epochs'])
        assert abs(centers[0]-float(r['first_btjd']))<1.e-8
        assert abs(centers[-1]-float(r['last_btjd']))<1.e-8
        models[sid].append((key,trial))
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


def run(smoke,trials,workers):
    prefix='aligned_'
    assert smoke or trials==ca.TRIALS
    dest=(OUT/'smoke' if smoke else OUT)/(prefix+'spectra')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    stars,archive,pending=inputs(False,pins,True)
    assert not pending
    jobs=list(tasks(pins,stars,archive,trials))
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
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--trials',type=int,default=ca.TRIALS)
    run(**vars(cli.parse_args()))

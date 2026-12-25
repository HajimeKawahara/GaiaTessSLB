"""Repeat the detector check using the native correlated-noise search filter.

The calibrated aperture comparison uses local quadratic fits. Here retain
the original sector noise model, stellar variability, shape, period,
impact and amplitude normalization of each measured clock. Apply the same
three-MAD rule used independently for the earlier TIC 274625582 check.
Always preserve the unfiltered summary. The two diagnostics use the same
images, and their agreement is descriptive.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump,held_ensemble as he,lead_detector as ld,lens_curve as lc,wd_follow
from .catalog import write
from .census import source
from .epoch_checks import pin


def jobs(pins,tic=None):
    batches=list(he.jobs(pins,tic))
    sids={r['source_id'] for r,*_ in batches}
    paths={}
    cadence={}
    for _,stage,stem in wd_follow.PARTS.values():
        for r in source(CAT/(stem+'.csv.gz'),pins):
            sid=r['source_id']
            if sid not in sids:
                continue
            f=OUT/stage/'series'/(sid+'.npz')
            if paths.setdefault(sid,f)!=f or r['status']!='measured':
                continue
            cadence[sid,r['sector']]=float(r['cadence_days'])
    assert paths.keys()==sids
    for path in paths.values():
        pin(pins,path)
    clocks={q['test_id']:q for q in source(CAT/'held_location_clocks.csv.gz',pins)}
    epochs={(v['test_id'],v['cycle']):v for v in source(CAT/'held_location_epochs.csv.gz',pins)
            if v['mode']=='original' and v['sign']=='1' and v['source_id'] in sids}
    for star,refs,test,visits,asteroid in batches:
        sid=star['source_id']
        group=star['group']
        key=test['test_id']
        q=clocks[key]
        checks=[]
        for w in visits:
            v=epochs.pop((key,w['cycle']))
            assert w['sector']==v['sector'] and w['center_btjd']==v['center_btjd']
            checks.append(dict(test_id=key+'.'+w['cycle'],clock=key,sign=1,cycle=w['cycle'],
                period=float(q['period_days']),center=float(v['center_btjd']),width=float(q['duration_days']),
                mu=np.sqrt(1.-float(q['impact'])**2),ppm=float(v['ppm']),error=float(v['error'])))
        neighbors=[(r,d) for r,d in refs if d>=300.]
        yield sid,star['tic_id'],paths[sid],cadence[sid,str(group[0])],group,checks,neighbors,asteroid
    assert not epochs


def work(task):
    sid,tic,path,cad,group,checks,refs,asteroid=task
    with np.load(path) as data:
        series=data[str(group[0])]
    target,_=lc.make(series,cad)
    original=ld.ens.image
    def aligned(star,pins):
        a=original(star,pins)
        if tic=='63082902' and group[0]==46:
            keep=abs(a.times-asteroid)>.35
            a.times=a.times[keep]
            a.flux=a.flux[keep]
            a.components=a.components[keep]
        return a
    with patch.multiple(ld,TIC=tic,SID=sid),patch.object(ld.ens,'image',aligned):
        data=ld.one((group,target,checks,refs))
    return data


def combined(data):
    groups=defaultdict(list)
    for r in data:
        groups[r['source_id'],r['tic_id']].append(r)
    for (sid,tic),entries in groups.items():
        with patch.multiple(ld,TIC=tic,SID=sid):
            for quiet in (False,True):
                for result in ld.combine(entries,quiet):
                    yield clean(result)


def run(smoke,tic,workers):
    assert smoke or not tic
    root=(OUT/'smoke' if smoke else OUT)/'held_detector'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(jobs(pins,tic))
    print('Fields',len(tasks),'stars',len({x[0] for x in tasks}),flush=True)
    tables=defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for n,(visits,offsets,stars,checks,used) in enumerate(pool.map(work,tasks),1):
            assert all(pins[k]==v for k,v in used.items())
            tables['visits']+=visits
            tables['times']+=offsets
            tables['stars']+=stars
            tables['fits']+=checks
            if n%5==0:
                print(n,len(tables['visits']),len(tables['fits']),flush=True)
    tables['summary']=list(combined(tables['visits']))
    files={}
    for k,records in tables.items():
        path=(root if smoke else CAT)/('held_detector_'+k+'.csv.gz')
        write(path,records)
        files[path.name]=sha(path)
    info=dict(fields=len(tasks),targets=len({t[0] for t in tasks}),**{k:len(t) for k,t in tables.items()},
              status=Counter(v['status'] for v in tables['visits']),
              quiet=sum(v['status']=='measured' and abs(v['common'])<3.*v['common_sigma'] for v in tables['visits']))
    dump(root/'checks.json',dict(summary=info,files=files,inputs=pins))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

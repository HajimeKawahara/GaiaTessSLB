"""Separate the sign-corrected BLS maximum from an off-target eclipse.

Keep the sign-corrected survey period, epoch and width fixed. Compare
three image models and five exclusion radii with unmasked controls.
The secondary test uses one half-cycle for the catalog circular EB.
"""
import argparse
from collections import defaultdict
from copy import copy

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT, OUT, ROOT, dump, load, sha
from . import differential
from .catalog import write
from .census import source
from .epoch_checks import pin
from .inverted import OUT as FAINT, SID
from .polarity_images import expected, summarize
from .prf import offset

RANGE=(0.,.10,.16,.22,.27,.32)


def mask(a, ephemeris, radius, secondary, model):
    t0,p=ephemeris['center_btjd'],ephemeris['period_days']
    keep=np.ones(len(a.times),bool)
    if radius:
        keep=abs(offset(a.times,t0,p/(2 if secondary else 1)))>radius
    b=copy(a)
    b.times,b.pixels=b.times[keep],b.pixels[keep]
    if model!='single':
        m=ephemeris['nearest'] if model=='catalog' else ephemeris
        delta=np.array([m['east'],m['north']])
        profile=b.profile(b.center+np.linalg.solve(b.sky,delta))
        z=b.proj@profile
        b.proj=b.proj-np.outer(z,z@b.proj)/(z@z)
        assert np.linalg.norm(b.proj@profile)<1.e-8
    return differential.fit_target(b)


def run(smoke,preview):
    assert not preview or smoke
    dest=OUT/('smoke/inverted_masks' if smoke else 'inverted_masks')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    def read(path):
        pin(pins,path)
        return load(path)
    ephemeris=read(FAINT/'inverted/checks.json')['summary']
    prior=read(FAINT/'ledger/targets'/(SID+'.json'))
    star=read(FAINT/'targets'/(SID+'.json'))['match']
    base=OUT/'smoke/polarity_images' if preview else CAT
    orig,=[r for r in source(base/'polarity_images.csv',pins)
           if r['source_id']==SID and r['kind']=='periodic']
    e=dict(orig,center_btjd=float(orig['center_btjd']),period_days=float(orig['period_days']),
           duration_days=float(orig['duration_days']),single_sector=None)
    c,p,w=e['center_btjd'],e['period_days'],e['duration_days']
    half=min(.39*p,max(.75,2.5*w))
    grouped=defaultdict(list)
    for r in prior['sectors']:
        if not r['usable']:
            continue
        a=differential.detector(star,r,pins)
        for radius in RANGE:
            for both in ([False,True] if radius else [False]):
                for model in ['single','catalog','peak']:
                    b=mask(a,ephemeris,radius,both,model)
                    ctrl=differential.stats(b,c,p,w,half)
                    for n,t in expected(e,r):
                        result=differential.photo(b,t,w,half,ctrl)
                        distance=offset(t,ephemeris['center_btjd'],ephemeris['period_days'])
                        grouped[radius,both,model].append(dict(event_id=e['event_id'],source_id=SID,
                            tic_id=e['tic_id'],sector=a.sector,cycle=n,center_btjd=t,days_to_primary=distance,
                            exclusion=radius,both=both,model=model,**result))
    summaries=[]
    visits=[]
    for (radius,both,model),data in grouped.items():
        event={k:e[k] for k in ('tic_id','event_id','source_id','center_btjd','period_days','duration_days')}
        event.update(exclusion=radius,both=both,model=model)
        row=summarize(event,data,float(orig['tmag']) if orig['tmag'] else None)
        if not radius and model=='single':
            for k in ['measured','native_snr','pc4_snr','pc4_other','pc8_snr']:
                assert np.isclose(row[k],float(orig[k])),k
        summaries.append(row)
        visits.extend(data)
        if not both and radius in (0.,.22,.27):
            print(radius,model,row['measured'],round(row['pc4_snr'],2),round(row['pc4_other'],2))
    files={}
    for name,rows in [('inverted_masks.csv',summaries),('inverted_mask_visits.csv.gz',visits)]:
        file=(dest if smoke else CAT)/name
        write(file,clean(rows))
        files[name]=sha(file)
    summary=dict(models=len(summaries),visits=len(visits),period=p,center=c,width=w)
    dump(dest/'checks.json',dict(summary=summary,inputs=pins,files=files))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

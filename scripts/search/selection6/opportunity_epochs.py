"""Refit Gaia-only central and unrestricted geometries for the opportunity sample."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits

from . import ROOT,CAT,OUT,FITS,load,sha,dump
from . import opportunity_input as oi,predict_epochs as pe,rv
from .census import source,BATCH
from .epoch_checks import pin
from .orbits import TCB_RATE
from .catalog import write


def lookup(star,kind,folder,pins):
    expected=star[oi.ei.PRODUCTS[kind][-1]]=='true'
    found=oi.locate(star,kind,folder)
    if not found:
        assert not expected
        return None
    parent,req,path=found
    assert expected
    job=load(req)
    assert job['source_id']==star['source_id'] and job['complete'] and job['rows']
    pin(pins,req)
    pin(pins,path,job['sha256'])
    for key,tag in [('original_request','original_request_sha256'),('derived_from','source_sha256')]:
        if key in job:
            pin(pins,ROOT/job[key],job[tag])
    return parent


def inputs(preview,pins,wd=False):
    if wd:
        from . import wd_follow
        selected=wd_follow.ready(preview,pins)
    else:
        folder=(OUT/'smoke' if preview else OUT)/'opportunity_input'
        order={v['source_id']:v for v in source((folder if preview else CAT)/'opportunity_input.csv',pins)}
        stars=oi.subset(pins)
        assert list(order)==[q['source_id'] for q in stars]
        selected={q['source_id']:q for q in stars if order[q['source_id']]['ready']=='True'}
        assert preview or len(selected)==len(stars)
    index={}
    for directory,_,_ in BATCH.values():
        for r in source(directory/'targets.csv',pins):
            sid=r['source_id']
            if sid in selected:
                assert sid not in index and selected[sid]['period_days']==r['period_days']
                index[sid]=int(r['row_index'])
    assert index.keys()==selected.keys()
    pin(pins,FITS)
    with fits.open(FITS) as hd:
        data=hd[1].data.view(np.recarray)
        for sid,s in selected.items():
            r=data[index[sid]]
            assert str(r['source_id'])==sid
            p=float(s['period_days'])
            assert abs(float(r['period_days'])*TCB_RATE-p)<1.e-7
            anchor=dict(p=p,dp=float(s['period_error_days']),e=float(r['eccentricity']),
                        omega=np.radians(float(r['arg_periastron_deg'])),
                        tp=rv.BT+float(r['t_periastron_days'])*TCB_RATE)
            star=dict(s,groups='wd' if wd else 'opportunity')
            if wd:
                ast=wd_follow.product(star,'epoch_astrometry',preview,pins)
                velo=wd_follow.product(star,'epoch_rv',preview,pins)
            else:
                ast=lookup(star,'epoch_astrometry',folder,pins)
                velo=lookup(star,'epoch_rv',folder,pins)
            yield star,anchor,float(r['parallax_bias_mas']),ast,velo


def run(smoke,preview,workers,limit,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    assert smoke or not (preview or limit)
    folder=(OUT/'smoke' if smoke else OUT)/(prefix+'epochs')
    folder.mkdir(parents=True,exist_ok=True)
    pins={}
    jobs=list(inputs(preview,pins,wd))
    print('Ready',len(jobs),flush=True)
    jobs=jobs[:limit]
    all_rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,data in enumerate(pool.map(pe.analyze,jobs),1):
            all_rows.extend(data)
            if i<=4 or i%20==0:
                print('Measured',i,len(all_rows),flush=True)
    assert len(all_rows)==len({q['prediction'] for q in all_rows})
    out=(folder if smoke else CAT)/(prefix+'predictions.csv.gz')
    write(out,all_rows)
    first=[r for r in all_rows if r['velocity_mask']=='valid' and r['node'] in ('node0','foreground')
           and r['geometry']=='central']
    assert len(first)==len(jobs)
    stats=dict(stars=len(jobs),predictions=len(all_rows),joint=sum(r['velocity_fit'] for r in first),
               strict=len(all_rows)//4-len(jobs),usable=sum(r['eligible'] for r in first),
               near=sum(r['eligible'] and r['delta']<=9. for r in first),
               samples=Counter(r['sample'] for r in first))
    dump(folder/'checks.json',dict(inputs=pins,summary=stats,files={out.name:sha(out)}))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--wd',action='store_true')
    run(**vars(cli.parse_args()))

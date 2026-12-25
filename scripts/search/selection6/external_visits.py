"""Obtain and check independent ground-based radial velocity records.

Only public sky coordinates are sent, one cone at a time. Preserve every
row, including neighboring stars and visits without useful velocities.
This step specifies the input sample and inventories the responses.
"""
import argparse
from collections import Counter
from time import sleep

import requests

from . import CAT,OUT,load,dump,sha
from .catalog import write
from .census import source
from .epoch_checks import pin


DATA=OUT/'field_spectra'
URL='https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'
TABLES=('V/162/dr11sl','V/162/dr11l','V/162/dr11m','III/286/allvis','III/283/ravedr6')
COLUMNS=('ObsID MObsID Visit APOGEE RAJ2000 DEJ2000 RAdeg DEdeg GaiaDR3 PlanID Obs.Date '
         'LMJD MJD LMJM JD Date Class subClass z e_z Gmag Teff e_Teff logg e_logg [Fe/H] e_[Fe/H] '
         'RV e_RV snrg snrr SNR Band coadd RVb1 e_RVb1 RVr1 e_RVr1 RVbr1 e_RVbr1 fRVbr '
         'FiberMask badB badR VHelio BC SFlag FlRV Ncomp HRV e_HRV R cHRV S/N').split()
REFERENCE=('274625582','382302753','232617745','425703690','193869596','233168175','408388950')
RADIUS=8.
LIMIT=2000


def inputs(pins):
    selection={}
    for name in ('pulse_panel','wd_clocks'):
        for q in source(CAT/(name+'.csv'),pins):
            if q['primary']=='True':
                selection.setdefault(q['source_id'],set()).add(name)
    assert len(selection)==54
    out=[]
    for q in source(CAT/'census.csv.gz',pins):
        if q['tic_id'] in REFERENCE:
            selection.setdefault(q['source_id'],set()).add('individually reviewed')
        if q['source_id'] in selection:
            r={k:q[k] for k in ('source_id','tic_id','sample','control_tic','no_nss_solution','g_mag','ra','dec')}
            r['reason']='|'.join(sorted(selection[q['source_id']]))
            out.append(r)
    assert len(out)==len(selection)==61
    order={tic:i for i,tic in enumerate(REFERENCE)}
    return sorted(out,key=lambda x:(order.get(x['tic_id'],len(order)),float(x['g_mag']),x['source_id']))


def request(r):
    pos=f"{float(r['ra']):.10f} {float(r['dec']):+.10f}"
    return {'-c':pos,'-c.rs':str(RADIUS),'-out.max':str(LIMIT),'-out.add':'_r,_RAJ2000,_DEJ2000',
            '-sort':'_r','-oc.form':'dec','-source':','.join(TABLES),'-out':','.join(COLUMNS)}


def parse(content):
    text=content.decode('utf-8-sig')
    assert '#INFO\tservice_protocol=ASU' in text
    assert not any(w in text.lower() for w in ('#error','#warning','truncat','overflow'))
    table=None
    groups={}
    labels=None
    for line in text.splitlines():
        if line.startswith('#Name:'):
            table=line.partition(':')[2].strip()
            labels=None
            if table in TABLES:
                assert table not in groups
                groups[table]=[]
        if line.startswith('#') or not line.strip():
            continue
        assert table in groups,(table,line[:100])
        cols=[v.strip() for v in line.split('\t')]
        if labels is None:
            assert cols[0]=='_r' and len(cols)==len(set(cols)),cols
            labels=cols
        elif cols[0]=='arcsec' or cols[0].startswith('---'):
            continue
        else:
            assert 0.<=float(cols[0])<=RADIUS+.01
            groups[table].append(dict(zip(labels,cols,strict=True)))
    assert set(groups)==set(TABLES),groups.keys()
    assert all(len(v)<LIMIT for v in groups.values())
    return groups


def retrieve(stars,stop):
    DATA.mkdir(exist_ok=True,parents=True)
    for i,star in enumerate(stars,1):
        path=DATA/(star['source_id']+'.tsv')
        meta=path.with_suffix('.json')
        args=request(star)
        if meta.is_file():
            assert load(meta)['query']==args and sha(path)==load(meta)['digest']
        else:
            response=requests.get(URL,params=args,timeout=(20,150))
            response.raise_for_status()
            groups=parse(response.content)
            assert not path.exists()
            with path.open('xb') as out:
                out.write(response.content)
            dump(meta,dict(query=args,digest=sha(path),url=response.url))
            print('Spectra',i,star['tic_id'],*[len(groups[k]) for k in TABLES],flush=True)
            if stop and i>=stop:
                break
            sleep(13.)


def run(fetch,stop,smoke):
    pins={}
    stars=inputs(pins)
    if fetch:
        return retrieve(stars,stop)
    assert not stop
    root=(OUT/'smoke' if smoke else OUT)/'external_visits'
    root.mkdir(exist_ok=True,parents=True)
    data=[]
    stats=Counter()
    for star in stars:
        path=DATA/(star['source_id']+'.tsv')
        meta=path.with_suffix('.json')
        pin(pins,meta)
        header=load(meta)
        assert header['query']==request(star)
        pin(pins,path,header['digest'])
        groups=parse(path.read_bytes())
        for label,rows in groups.items():
            key=label.split('/')[-1]
            star[key]=len(rows)
            stats[key]+=len(rows)
            for j,row in enumerate(rows,1):
                data.append(dict(source_id=star['source_id'],tic_id=star['tic_id'],catalog=label,row=j,**row))
        star['total']=sum(map(len,groups.values()))
    assert data
    summary=dict(stars=len(stars),cone_hits=sum(q['total']>0 for q in stars),rows=len(data),**stats)
    files={}
    for name,records in [('external_sources.csv',stars),('external_visits.csv.gz',data)]:
        p=(root if smoke else CAT)/name
        write(p,records)
        files[name]=sha(p)
    dump(root/'checks.json',dict(inputs=pins,summary=summary,files=files,service=URL))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--stop',type=int)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

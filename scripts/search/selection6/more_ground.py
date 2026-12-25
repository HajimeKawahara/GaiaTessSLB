"""Independent ZTF data at the newly selected TESS epochs.

Use the public DR24 light curves on six no-NSS diagnostics and the
northern reference TIC 63082902. Apply exactly the same ZTF comparison
criteria as for the first ground checks. Include both the earlier trial
and the signed image trial when they gave different epochs.
"""
import argparse
from collections import Counter
from unittest.mock import patch

from astropy.coordinates import SkyCoord
import numpy as np
import requests

from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,sha,dump
from . import ground_parquet as z,ground_check as g,prf
from .catalog import write
from .epoch_checks import pin
from .census import source

TICS=('193869596','408388950','332914134','353782850','337181672','7415956','63082902')
PLACE=OUT/'more_ground'
RANGES=PLACE/'DR24'
NOTES=OUT/'ground/ztf_notes_dr24.pdf'


def catalog(pins):
    targets={v['tic_id']:v for v in source(CAT/'census.csv.gz',pins) if v['tic_id'] in TICS}
    assert targets.keys()==set(TICS)
    trials={k:[] for k in targets}
    for name in ['direct_clocks','dispositions','faint/dispositions']:
        for r in source(CAT/(name+'.csv'),pins):
            tic=r['tic_id']
            if tic not in targets:
                continue
            if tic=='63082902' and (name!='direct_clocks' or r['kind']!='coherent'):
                continue
            if name!='direct_clocks' and r['kind']!='periodic' and tic!='353782850':
                continue
            assert targets[tic]['source_id']==r['source_id']
            c,p,w=map(float,(r['center_btjd'],r['period_days'],r.get('duration_days') or r['fit_duration_days']))
            key=r['test_id'] if name=='direct_clocks' else 'first_'+r['event_id']
            trials[tic].append((key,c,p,w))
    for tic in TICS:
        star=targets[tic]
        assert star['no_nss_solution']=='True' or star['control_tic']==tic
        assert trials[tic] and len({k for k,*_ in trials[tic]})==len(trials[tic])
        yield star,trials[tic]


def matching_field(sid,where,clocks,objects):
    """Do not treat non-detections of a neighbor as an upper limit."""
    hits=[]
    for obj in objects:
        if obj['sep_arcsec']<g.MATCH:
            continue
        pts=g.unpack(obj)
        if not pts.shape[1]:
            continue
        time=g.btjd(pts[0],where)
        off=np.ones(len(time),bool)
        for _,c,p,w in clocks:
            off&=abs(prf.offset(time,c,p))>w/2+.002
        size,base=g.local(time,pts[1],off)
        for key,c,p,w in clocks:
            dt=prf.offset(time,c,p)
            for i in np.flatnonzero(abs(dt)<w/2+.002):
                hits.append(dict(source_id=sid,clock=key,filterid=obj['filterid'],objectid=obj['objectid'],
                            sep_arcsec=obj['sep_arcsec'],ra=obj['objra'],dec=obj['objdec'],hmjd=pts[0,i],
                            approx_btjd=time[i],mag=pts[1,i],error_mag=pts[2,i],baseline_n=size[i],baseline=base[i],
                            bright_mmag=(base[i]-pts[1,i])*1000.,offset_days=dt[i],inside=abs(dt[i])<w/2))
    return hits


def run(fetch,smoke):
    assert not (fetch and smoke)
    root=(OUT/'smoke' if smoke else OUT)/'more_ground'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    choices=list(catalog(pins))
    partition=z.DEST/'partition_info.csv'
    pin(pins,partition)
    pin(pins,NOTES)
    files={}
    summaries=[]
    exposures=[]
    near=[]
    stars=[]
    members=[]
    with patch.object(z,'DEST',RANGES),requests.Session() as session:
        for q,trials in choices:
            tic,sid=q['tic_id'],q['source_id']
            where=SkyCoord(float(q['ra']),float(q['dec']),unit='deg')
            parts=z.partitions(partition,where)
            print('TIC',tic,'partitions',len(parts),'tests',len(trials),flush=True)
            objects=[]
            for part in parts:
                objects+=z.inspect(session,part,where,pins,fetch)
            assert len(objects)==len({x['objectid'] for x in objects})
            picked=[r for r in objects if r['sep_arcsec']<g.MATCH]
            print('Target',tic,len(picked),sum(obj['nepochs'] for obj in picked),flush=True)
            if fetch:
                continue
            def clocks(target_id):
                assert target_id==sid
                return trials
            with patch.object(g,'clocks',clocks):
                s,e,d,peers=g.process(sid,where,parts,objects,pins)
            for entries,dest in [(s,summaries),(e,exposures),(d,stars),(matching_field(sid,where,trials,objects),near)]:
                for v in entries:
                    dest.append(dict(v,tic_id=tic))
            for group,ids in peers.items():
                for i,k in enumerate(ids):
                    members.append(dict(source_id=sid,tic_id=tic,channel=group,order=i,objectid=k))
    if fetch:
        return
    for name,values in [('tests',summaries),('epochs',exposures),('curves',stars),('neighbors',near),('peers',members)]:
        path=(root if smoke else CAT)/('ztf_more_'+name+'.csv.gz')
        write(path,clean(values))
        files[path.name]=sha(path)
    count=dict(targets=len(choices),tests=len(summaries),usable=len(stars),entered=len(exposures),
               measured=sum(q['peers_n']>0 for q in summaries),neighbors=len(near),
               channels=Counter(q['filterid'] for q in stars),members=len(members))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=count,matcher=g.MATCH,
              ztf=z.CATALOG,reader=z.pyarrow.__version__,healpix=z.astropy_healpix.__version__))
    print(count,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

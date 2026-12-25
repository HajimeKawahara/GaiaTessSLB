"""Inspect the 137-star localization panel in the independent ZTF archive.

Evaluate both signs at the very same TESS clocks, including all
uncovered and unmatched cases. Keep neighboring objects out of the
target statistic. Use a common out-of-event mask for both clocks.
"""
import argparse
from collections import defaultdict
from unittest.mock import patch

from astropy.coordinates import SkyCoord
import requests

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import wd_ground,ground_parquet as z,ground_check as g,more_ground as prior
from .catalog import write
from .epoch_checks import pin
from .census import source

STORE=OUT/'held_ground/DR24'
ORIGINAL=z.block
CACHES=(*wd_ground.CACHES,wd_ground.STORE)


def obtain(session,url,dest,request,etag=None,fetch=False):
    label=dest.relative_to(STORE)
    for folder in CACHES:
        cached=folder/label
        if (cached/('range'+request+'.json')).is_file():
            return ORIGINAL(session,url,cached,request,etag,False)
    return ORIGINAL(session,url,dest,request,etag,fetch)


def targets(pins):
    choices=defaultdict(list)
    for r in source(CAT/'held_location_clocks.csv.gz',pins):
        choices[r['source_id']].append(r)
    sample=[q for q in source(CAT/'census.csv.gz',pins) if q['source_id'] in choices]
    assert len(sample)==len(choices)==137
    for star in sorted(sample,key=lambda q:(q['tic_id']!='441804342',int(q['source_id']))):
        sid=star['source_id']
        trials={}
        links=[]
        assert {r['sign'] for r in choices[sid]}=={'1','-1'}
        for q in choices[sid]:
            assert q['tic_id']==star['tic_id']
            ident=tuple(float(q[k]) for k in ('center_btjd','period_days','duration_days'))
            clock=trials.setdefault(ident,sid+'.held.'+str(len(trials)))
            links.append(dict(source_id=sid,tic_id=star['tic_id'],origin=q['layer'],key=q['test_id'],
                         sign=q['sign'],clock=clock,center_btjd=ident[0],period_days=ident[1],width_days=ident[2]))
        yield star,[(k,*vals) for vals,k in trials.items()],links


def run(smoke,check,fetch):
    assert sum([smoke,check,fetch])<=1
    pins={}
    meta=z.DEST/'partition_info.csv'
    pin(pins,meta)
    pin(pins,prior.NOTES)
    out=defaultdict(list)
    data=list(targets(pins))
    assert len(data)==137 and sum(len(v) for _,_,v in data)==274
    if check:
        counts=[]
        previous=[]
        for q,_,_ in data:
            star=SkyCoord(float(q['ra']),float(q['dec']),unit='deg')
            parts=z.partitions(meta,star)
            counts.append(len(parts))
            for part in parts:
                name='Norder={Norder}/Dir={Dir}/Npix={Npix}/part0.snappy.parquet'.format(**part)
                previous.append(any((d/name/'range-65536.json').is_file() for d in (STORE,*CACHES)))
        print('Possible coverage',sum(n>0 for n in counts),'pieces',sum(counts),'known headers',sum(previous))
        return
    with requests.Session() as session:
        for q,tests,links in data:
            tic,sid=q['tic_id'],q['source_id']
            star=SkyCoord(float(q['ra']),float(q['dec']),unit='deg')
            parts=z.partitions(meta,star)
            cache=STORE
            print('TIC',tic,'partitions',len(parts),'tests',len(tests),cache,flush=True)
            objects=[]
            with patch.object(z,'DEST',cache),patch.object(z,'block',obtain):
                for part in parts:
                    objects+=z.inspect(session,part,star,pins,fetch)
                assert len(objects)==len({x['objectid'] for x in objects})
                use=[o for o in objects if o['sep_arcsec']<g.MATCH]
                print('Target',tic,len(use),sum(obj['nepochs'] for obj in use),flush=True)
                if fetch:
                    continue
                def clocks(key):
                    assert key==sid
                    return tests
                with patch.object(g,'clocks',clocks):
                    sums,entries,values,peers=g.process(sid,star,parts,objects,pins)
            out['links']+=links
            for key,items in [('tests',sums),('epochs',entries),('curves',values),
                              ('neighbors',prior.matching_field(sid,star,tests,objects))]:
                out[key].extend(dict(x,tic_id=tic,partitions=len(parts)) for x in items)
            for key,ids in peers.items():
                for j,k in enumerate(ids):
                    out['peers'].append(dict(source_id=sid,tic_id=tic,channel=key,order=j,objectid=k))
    if fetch:
        return
    dest=(OUT/'smoke' if smoke else OUT)/'held_ground'
    dest.mkdir(exist_ok=True,parents=True)
    files={}
    stats={k:len(a) for k,a in out.items()}
    for tag,records in out.items():
        path=(dest if smoke else CAT)/('ztf_held_'+tag+'.csv.gz')
        write(path,clean(records))
        files[path.name]=sha(path)
    stats.update(stars=len(data),matched=len({v['source_id'] for v in out['curves']}),
                 measured=sum(q['peers_n']>0 for q in out['tests']),
                 covered=len({q['source_id'] for q in out['tests'] if q['peers_n']>0}))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats,release=z.CATALOG,
              reader=z.pyarrow.__version__,healpix=z.astropy_healpix.__version__))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--check',action='store_true')
    run(**vars(cli.parse_args()))

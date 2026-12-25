"""Check the paired image clocks against public ZTF DR24 measurements.

Retain empty sky partitions, resolved neighbors and multiple links to an
identical clock. Reuse earlier immutable ranges and comparison procedures.
The two TESS solutions can extrapolate to quite different times at ZTF.
"""
import argparse
from collections import Counter,defaultdict
from unittest.mock import patch

from astropy.coordinates import SkyCoord
import requests

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import ground_parquet as z,ground_check as g,more_ground as prior
from .catalog import write
from .epoch_checks import pin
from .census import source

PANEL=('233168175','154370509','172927062','112585955','274625582','232617745','63082902',
       '382302753','193869596','408388950','332914134','7415956')
STORE=OUT/'arc_ground/DR24'


def targets(preview,pins):
    where=OUT/'smoke/arc_review' if preview else CAT
    tests=list(source(where/'arc_review.csv',pins))
    wanted={v['source_id'] for v in tests if v['sign']=='1' and (v['tic_id'] in PANEL or
            (v['consistent']=='True' and v['sides1']=='True' and v['tail05']=='True'))}
    where=OUT/'smoke/lens_review' if preview else CAT
    physical=defaultdict(list)
    for q in source(where/'lens_review.csv.gz',pins):
        if q['available']=='True':
            physical[q['source_id']].append(q)
            if q['sign']=='1' and (q['baseline']=='True' or q['tic_id'] in PANEL):
                wanted.add(q['source_id'])
    positions={q['source_id']:q for q in source(CAT/'census.csv.gz',pins) if q['source_id'] in wanted}
    assert positions.keys()==wanted
    nodes=defaultdict(dict)
    for q in source((OUT/'smoke/predict_epochs' if preview else CAT)/'gaia_predictions.csv.gz',pins):
        if (q['source_id'] in wanted and q['velocity_mask']=='valid' and q['geometry']=='central'
                and q['eligible']=='True'):
            nodes[q['source_id']][q['prediction']]=q
    selected=defaultdict(list)
    for v in tests:
        if v['source_id'] in wanted:
            selected[v['source_id']].append(v)
    def order(sid):
        tic=positions[sid]['tic_id']
        return PANEL.index(tic) if tic in PANEL else len(PANEL)
    for sid in sorted(positions,key=order):
        star=positions[sid]
        links=[]
        trials={}
        def add(kind,key,sign,c,p,w):
            ident=tuple(map(float,(c,p,w)))
            if ident not in trials:
                trials[ident]=sid+'.ztf.'+str(len(trials))
            links.append(dict(source_id=sid,tic_id=star['tic_id'],origin=kind,key=key,sign=sign,
                              clock=trials[ident],center_btjd=ident[0],period_days=ident[1],width_days=ident[2]))
        for r in selected[sid]:
            for origin,prefix in [('arc',''),('rank','rank_')]:
                if r[prefix+'test_id']:
                    add(origin,r[prefix+'test_id'],r['sign'],*[r[prefix+n] for n in
                        ('center_btjd','period_days','duration_days')])
        for q in physical[sid]:
            add('lens',q['test_id'],q['sign'],q['center_btjd'],q['period_days'],q['duration_days'])
        for key,row in nodes[sid].items():
            add('gaia',key,'',row['center_btjd'],row['period_days'],row['central_width_days'])
        yield star,[(k,*vals) for vals,k in trials.items()],links


def run(smoke,preview,fetch):
    assert not preview or smoke or fetch
    assert not (smoke and fetch)
    pins={}
    meta=z.DEST/'partition_info.csv'
    pin(pins,meta)
    pin(pins,prior.NOTES)
    bases=(z.DEST,prior.RANGES,STORE)
    out=defaultdict(list)
    data=list(targets(preview,pins))
    with requests.Session() as session:
        for q,tests,links in data:
            tic,sid=q['tic_id'],q['source_id']
            star=SkyCoord(float(q['ra']),float(q['dec']),unit='deg')
            parts=z.partitions(meta,star)
            cache=next((base for base in bases if parts and all(
                (base/'Norder={Norder}/Dir={Dir}/Npix={Npix}/part0.snappy.parquet'.format(**p)).exists()
                for p in parts)),STORE)
            print('TIC',tic,'partitions',len(parts),'tests',len(tests),cache,flush=True)
            objects=[]
            with patch.object(z,'DEST',cache):
                for part in parts:
                    objects+=z.inspect(session,part,star,pins,fetch and cache==STORE)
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
    dest=(OUT/'smoke' if smoke else OUT)/'arc_ground'
    dest.mkdir(exist_ok=True,parents=True)
    files={}
    stats={k:len(a) for k,a in out.items()}
    for tag,records in out.items():
        path=(dest if smoke else CAT)/('ztf_arc_'+tag+'.csv.gz')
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
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

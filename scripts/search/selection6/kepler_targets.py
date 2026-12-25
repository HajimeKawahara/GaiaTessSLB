"""Find earlier, space-based observations for the exact OpenOrbit roster.

Use the Kepler DR25 stellar roster and the Exoplanet Archive K2 long
cadence target list for scientific campaigns 0 to 18. Propagate Gaia
positions from J2017.5 to J2000. Retain all neighbors to 12 arcseconds.
Flag, but do not interpret, ambiguous catalog identifications. Keep
multiple campaigns of the same source separate.
"""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import io

from astropy.io import fits
import numpy as np
import requests
from scipy.spatial import cKDTree

from . import CAT,OUT,FITS,dump,load,sha
from .catalog import write
from .census import source
from .epoch_checks import pin


TAP='https://exoplanetarchive.ipac.caltech.edu/TAP/sync'
PARENT=OUT/'kepler_targets'
QUERIES={
    'Kepler':("select kepid,ra,dec,kepmag,st_delivname from keplerstellar "
              "where st_delivname='q1_q17_dr25_stellar'",200038),
    'K2':("select epic_number,ra,dec,k2_kepmag,k2_campaign_str,k2_type from k2targets "
          "where k2_lcflag=1 and k2_campaign_str<>'E'",390205)}
RADIUS=12.
LIMIT=2.
FINE=1.
MAG=2.


def acquire():
    PARENT.mkdir(parents=True,exist_ok=True)
    for name,(query,size) in QUERIES.items():
        f=PARENT/(name+'.csv')
        meta=f.with_suffix('.json')
        if f.is_file() and meta.is_file():
            assert load(meta)['query']==query and sha(f)==load(meta)['sha256']
            continue
        args=dict(query=query,format='csv')
        r=requests.get(TAP,params=args,timeout=(30.,300.))
        r.raise_for_status()
        n=sum(1 for _ in csv.DictReader(io.StringIO(r.content.decode())))
        print(name,n,len(r.content),flush=True)
        assert n==size and (not f.exists() or f.read_bytes()==r.content)
        f.write_bytes(r.content)
        dump(meta,dict(query=query,url=r.url,utc=datetime.now(timezone.utc).isoformat(),
                       rows=n,bytes=len(r.content),sha256=sha(f)))


def unit(ra,dec):
    a,b=np.deg2rad(ra),np.deg2rad(dec)
    return np.stack((np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)),axis=-1)


def direction(ra,dec,px,py):
    x=unit(ra,dec)
    east=unit(np.asarray(ra)+90.,np.zeros_like(dec))
    north=np.cross(x,east)
    shift=np.deg2rad(-17.5/3600000.)
    v=x+shift*(np.asarray(px)[...,None]*east+np.asarray(py)[...,None]*north)
    return v/np.linalg.norm(v,axis=-1,keepdims=True)


def roster(pins):
    stars=list(source(CAT/'census.csv.gz',pins))
    ids=[q['source_id'] for q in stars]
    assert len(stars)==len(set(ids))==74620
    pin(pins,FITS)
    with fits.open(FITS,memmap=True) as hdus:
        tab=hdus[1].data.view(np.recarray)
        sid=tab['source_id'].astype('i8')
        j=sid.argsort()
        tgt=np.array(ids,dtype='i8')
        k=j[np.searchsorted(sid[j],tgt)]
        assert np.array_equal(sid[k],tgt)
        ra,dec,px,py=[tab[n][k].astype('f8') for n in ('ra','dec','gaia_pmra','gaia_pmdec')]
        missing=~np.isfinite(px+py)
        for r,col in [(px,'theta_pmra_masyr'),(py,'theta_pmdec_masyr')]:
            r[missing]=tab[col][k[missing]]
    assert np.isfinite(px+py).all()
    xy=direction(ra,dec,px,py)
    for q,x,a,b,u,v,m in zip(stars,xy,ra,dec,px,py,missing,strict=True):
        assert abs(float(q['ra'])-a)<1.e-8 and abs(float(q['dec'])-b)<1.e-8
        q.update(ra_2000=np.rad2deg(np.arctan2(x[1],x[0]))%360,
                 dec_2000=np.rad2deg(np.arcsin(x[2])),pmra=u,pmdec=v,pm_fallback=bool(m))
    return stars,xy


def nearby(pins,name,stars,vectors):
    path=PARENT/(name+'.csv')
    meta=path.with_suffix('.json')
    pin(pins,meta)
    query,size=QUERIES[name]
    info=load(meta)
    assert info['query']==query and info['rows']==size
    data=[]
    n=0
    for r in source(path,pins):
        n+=1
        if r['ra'] and r['dec']:
            cat,mag,campaign=(r['kepid'],r['kepmag'],'all') if name=='Kepler' else (
                r['epic_number'],r['k2_kepmag'],r['k2_campaign_str'])
            if name=='K2':
                assert 0<=int(campaign)<=18
            data.append((cat,float(r['ra']),float(r['dec']),mag,campaign))
    assert n==size and sha(path)==info['sha256']
    y=unit([q[1] for q in data],[q[2] for q in data])
    assert np.isfinite(y).all()
    query=cKDTree(y)
    radius=2*np.sin(np.deg2rad(RADIUS/3600.)/2)
    cone=query.query_ball_point(vectors,radius,return_sorted=True)
    candidates=[]
    keys=set()
    for i,group in enumerate(cone):
        q=stars[i]
        for j in group:
            ident,ra,dec,mag,campaign=data[j]
            d=np.linalg.norm(y[j]-vectors[i])
            offset=np.rad2deg(2*np.arcsin(.5*d))*3600.
            assert offset<=RADIUS+1.e-8
            original=np.linalg.norm(y[j]-unit(float(q['ra']),float(q['dec'])))
            dg=float(mag)-float(q['g_mag']) if mag else None
            row={k:q[k] for k in ('source_id','tic_id','new_source','no_nss_solution','total_sectors',
                                  'ra','dec','pmra','pmdec','pm_fallback','ra_2000','dec_2000','g_mag',
                                  'period_days','duration_days','flag_bits','control_tic')}
            row.update(mission=name,number=ident,campaign=campaign,catalog_ra=ra,catalog_dec=dec,
                       kepmag=mag,offset=offset,original=np.rad2deg(2*np.arcsin(.5*original))*3600.,
                       dm=dg,close=bool(offset<=LIMIT),magnitude_ok=dg is not None and abs(dg)<=MAG)
            key=q['source_id'],ident,campaign
            assert key not in keys
            keys.add(key)
            candidates.append(row)
    return candidates,dict(rows=n,positions=len(data))


def classify(candidates):
    target=defaultdict(set)
    counterpart=defaultdict(set)
    for q in candidates:
        if q['close']:
            target[q['mission'],q['source_id']].add(q['number'])
            counterpart[q['mission'],q['number']].add(q['source_id'])
    for q in candidates:
        m,s,k=map(q.get,('mission','source_id','number'))
        nt=len(target[m,s])
        ns=len(counterpart[m,k])
        accepted=bool(q['close'] and nt==ns==1 and q['magnitude_ok'])
        q.update(matches=nt,stars=ns,matched=accepted,
                 precise=bool(accepted and q['offset']<=FINE and abs(q['dm'])<=1.))


def run(smoke):
    pins={}
    stars,vectors=roster(pins)
    entries=[]
    stats={}
    for name in QUERIES:
        raw,info=nearby(pins,name,stars,vectors)
        entries.extend(raw)
        stats[name]=info
    classify(entries)
    selected=[r for r in entries if r['matched']]
    keep={r['source_id']:r for r in selected}
    counts=[]
    for group in ('all','new_source','no_nss_solution','no_tess','previous'):
        for name in ('all',*QUERIES):
            def use(q):
                if name!='all' and name!=q['mission']:
                    return False
                if group=='no_tess':
                    return not int(q['total_sectors'])
                if group=='previous':
                    return q['new_source']=='False'
                return group=='all' or q[group]=='True'
            sub=[q for q in entries if use(q)]
            pairs=[q for q in sub if q['matched']]
            count=lambda rows:len({r['source_id'] for r in rows})
            counts.append(dict(group=group,mission=name,positions=count(sub),within=count(
                r for r in sub if r['close']),matched=count(pairs),campaigns=len(pairs),
                precise=count(r for r in pairs if r['precise'])))
    folder=(OUT/'smoke' if smoke else OUT)/'kepler_targets'
    folder.mkdir(parents=True,exist_ok=True)
    files={}
    for stem,rows in [('targets',entries),('counts',counts)]:
        dest=(folder if smoke else CAT)/('kepler_'+stem+'.csv')
        write(dest,rows)
        files[dest.name]=sha(dest)
    summary=dict(catalogs=stats,stars=len(stars),neighbors=len(entries),matched=len(keep),
                 campaigns=len(selected),counts=counts)
    dump(folder/'checks.json',dict(inputs=pins,files=files,summary=summary))
    print(stats,len(entries))
    for r in counts:
        print(*r.values(),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    action=cli.add_mutually_exclusive_group()
    action.add_argument('--smoke',action='store_true')
    action.add_argument('--fetch',action='store_true')
    args=cli.parse_args()
    if args.fetch:
        acquire()
    else:
        run(args.smoke)

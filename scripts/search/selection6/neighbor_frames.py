"""Acquire ZTF single-exposure cutouts around the TIC 274625582 field.

Use IRSA science metadata for this fixed position, including exposures
with no catalog measurement of the northern neighbor. Store exact queries,
unmodified FITS, SHA256 and the selection with each observation. No
re-centering on measured brightening or PSF goodness of fit.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
from io import BytesIO
import time

from astropy import units as u
from astropy.io import ascii,fits
from astropy.wcs import WCS
from astropy.coordinates import EarthLocation,SkyCoord
from astropy.time import Time
from astropy.utils import iers
import numpy as np
import requests

from . import ROOT,OUT,CAT,sha,dump,load
from .census import source
from .epoch_checks import pin

SID='1419782601691058304'
NORTH='1419782597394903552'
TIC='274625582'
POS='255.57879821,53.17010409'
SITE=EarthLocation.from_geodetic(-116.86,33.36,1710.)
SCIENCE='https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci'
BASE='https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci'
AREA=OUT/'lead_neighbor'
SIZE=320
PARAM=dict(POS=POS,WHERE='obsjd<2461400 AND infobits<33554432')


def files(pins,fetch=False):
    dest=AREA/'science.tbl'
    meta=AREA/'science.json'
    if fetch and not meta.is_file():
        AREA.mkdir(exist_ok=True,parents=True)
        rep=requests.get(SCIENCE,params=PARAM,timeout=(15,150))
        rep.raise_for_status()
        t=ascii.read(rep.content.decode('utf-8'),format='ipac')
        assert len(t)>10 and 'filefracday' in t.colnames
        dest.write_bytes(rep.content)
        dump(meta,dict(request=rep.url,parameters=PARAM,sha256=sha(dest),rows=len(t),
                       utc=datetime.now(timezone.utc).isoformat()))
    pin(pins,meta)
    rec=load(meta)
    pin(pins,dest,rec['sha256'])
    assert rec['parameters']==PARAM and rec['request'].startswith(SCIENCE+'?')
    t=ascii.read(dest,format='ipac')
    assert len(t)==rec['rows']==len(set(t['pid']))
    return t


def sky():
    return SkyCoord(*map(float,POS.split(',')),unit='deg')


def midpoints(t):
    with iers.conf.set_temp('auto_download',False):
        start=Time(np.array(t['obsjd'],float),format='jd',scale='utc',location=SITE)
        mid=start+np.array(t['exptime'])*.5*u.s
        btjd=mid.tdb.jd-2457000.+mid.light_travel_time(sky()).to_value(u.day)
        hmjd=mid.utc.mjd+mid.light_travel_time(sky(),'heliocentric').to_value(u.day)
    return btjd,hmjd


def url(r):
    date=str(r['filefracday'])
    assert len(date)==14
    return (BASE+f"/{date[:4]}/{date[4:8]}/{date[8:]}/ztf_{date}_{int(r['field']):06d}_"
            f"{r['filtercode']}_c{int(r['ccdid']):02d}_{r['imgtypecode']}_q{r['qid']}_sciimg.fits")


def cutout(r,pins,session=None):
    pid=int(r['pid'])
    dest=AREA/'images'/f'{pid}.fits'
    meta=dest.with_suffix('.json')
    params=dict(center=POS,size=f'{SIZE}arcsec',gzip='false')
    if session is not None and not meta.is_file():
        dest.parent.mkdir(exist_ok=True,parents=True)
        reply=session.get(url(r),params=params,timeout=(20,180))
        reply.raise_for_status()
        if reply.content[:6]!=b'SIMPLE':
            raise ValueError((reply.status_code,reply.content[:120]))
        with fits.open(BytesIO(reply.content)) as h:
            h.verify('exception')
            x,y=WCS(h[0].header).world_to_pixel(sky())
            a=h[0].data
            # The archive trims a cutout that touches a quadrant boundary.
            assert int(h[0].header['DBPID'])==pid
            assert -.5<x<a.shape[1]-.5 and -.5<y<a.shape[0]-.5
            assert min(a.shape)>=148 and max(a.shape)<350
        dest.write_bytes(reply.content)
        dump(meta,dict(pid=pid,query=params,url=url(r),request=reply.url,
                  utc=datetime.now(timezone.utc).isoformat(),sha256=sha(dest)))
    pin(pins,meta)
    m=load(meta)
    assert m['pid']==pid and m['url']==url(r) and m['query']==params
    pin(pins,dest,m['sha256'])
    return dest


def clocks(preview,pins):
    table=OUT/'smoke/lead_grid' if preview else CAT
    rows=list(source(table/'lead_grid_choices.csv.gz',pins))
    for name,method in [('dense','union'),('search','search grid')]:
        q,=[r for r in rows if r['held']=='all' and r['method']==method and r['sign']=='1']
        yield name,{k:float(q[k]) for k in ('center_btjd','period_days','duration_days','impact')}


def select(table,choices):
    """Take all science frames within either time window and 8 nearby nights per exposure.

    Controls share field, filter, quadrant and exposure duration. Match
    by seeing, depth, airmass and date without reading the pixels.
    """
    btjd,hmjd=midpoints(table)
    data=[]
    for i,q in enumerate(table):
        r=dict(pid=int(q['pid']),btjd=btjd[i],hmjd=hmjd[i],field=int(q['field']),channel=int(q['rcid']),
               filter=str(q['filtercode']),exptime=float(q['exptime']),seeing=float(q['seeing']),
               airmass=float(q['airmass']),maglimit=float(q['maglimit']),night=int(q['nid']))
        assert np.isfinite([r[k] for k in ('seeing','maglimit','airmass')]).all()
        r['selected']=False
        r['off']=True
        for name,clock in choices.items():
            c,p,w=[clock[k] for k in ('center_btjd','period_days','duration_days')]
            period=round((btjd[i]-c)/p)
            x=btjd[i]-c-period*p
            r[name+'_cycle']=period
            r[name+'_hours']=24.*x
            r[name+'_inside']=bool(abs(x)<=w*.5)
            r['selected']|=r[name+'_inside']
            r['off']&=bool(abs(x)>.8)
        data.append(r)
    keys='field channel filter exptime'.split()
    desired=[i for i,v in enumerate(data) if v['selected']]
    orders=[]
    for i in desired:
        q=data[i]
        def quality(t):
            r=data[t]
            days=btjd[t]-btjd[i]
            return ((np.log(r['seeing']/q['seeing'])/.10)**2+((r['maglimit']-q['maglimit'])/.5)**2+
                    ((r['airmass']-q['airmass'])/.20)**2+(days/80.)**2)
        possible=[j for j,r in enumerate(data) if r['off'] and 1.<abs(btjd[j]-btjd[i])<200.
                   and all(r[k]==q[k] for k in keys)]
        seen=set()
        keep=[]
        for j in sorted(possible,key=lambda j:(quality(j),data[j]['pid'])):
            night=data[j]['night']
            if night not in seen:
                seen.add(night)
                keep.append(j)
            if len(keep)==8:
                break
        for rank,j in enumerate(keep,1):
            orders.append(dict(pid=q['pid'],reference=data[j]['pid'],rank=rank,distance2=quality(j)))
        q['matched']=len(keep)
    use={r['reference'] for r in orders}
    ids=desired+[j for j,r in enumerate(data) if r['pid'] in use]
    assert len(ids)==len(desired)+len(use)
    return data,orders,ids


def acquire(preview,check,passes):
    pins={}
    t=files(pins,True)
    choices=dict(clocks(preview,pins))
    data,orders,ids=select(t,choices)
    print('Plan',len(ids),'science and reference exposures',Counter(
          (v['filter'],v.get('matched')) for v in data if v['selected']),len(orders),flush=True)
    if check:
        return
    with requests.Session() as session:
        for n in range(passes):
            todo=[]
            for i,j in enumerate(ids,1):
                p=AREA/'images'/(str(t['pid'][j])+'.json')
                old=p.exists()
                try:
                    cutout(t[j],pins,session)
                    print('Verified',n,i,len(ids),int(t['pid'][j]),flush=True)
                except (ValueError,requests.RequestException,OSError) as exc:
                    print('Retry',n,i,str(exc)[:136],flush=True)
                    todo.append(j)
                if not old:
                    time.sleep(3.)
            if not todo:
                return
            ids=todo
            time.sleep(45.)
    raise RuntimeError(ids)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--passes',type=int,default=4)
    acquire(**vars(cli.parse_args()))

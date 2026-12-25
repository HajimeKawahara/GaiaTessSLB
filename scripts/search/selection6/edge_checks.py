"""Partial apertures at the lower row boundary of four TESS detectors.

The four centered TESScut requests return an empty sector list. Move the
*cutout center* towards increasing detector rows using a nearby WCS on
the same CCD. Keep the target sky coordinates and event window unchanged.
Measure only real finite pixels, without reflecting across the detector edge.
"""
import argparse
from io import BytesIO
from urllib.parse import urlencode
from zipfile import ZipFile, is_zipfile

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord

from scripts.common.archive import http
from scripts.common.pulse_search import template
from scripts.search.selection3_review import clean
from . import OUT, CAT, ROOT, dump, load, sha
from .catalog import write
from .roster import BATCHES, records

D = OUT/'image_retry'
IMAGES = OUT/'image_checks'


def aperture(pixels,t,xy,c,w):
    dx,dy = xy
    iy,ix = np.indices(pixels.shape[1:])
    rho = np.hypot(ix-dx,iy-dy)
    ok = np.isfinite(pixels).all(axis=0)
    full = rho<1.6
    keep = full & ok
    outer = (rho>3.) & ok
    assert keep.sum()>=3 and outer.sum()>=6
    sky = np.median(pixels[:,outer],axis=1)
    dt = t-c
    side = np.abs(dt)>.7*w
    assert side.sum()>=10
    reference = np.median(pixels[:,outer][side],axis=0)
    quiet = reference<=np.percentile(reference,40.)
    other = pixels[:,outer][:,quiet].mean(axis=1)
    h = template(t,c,w)
    assert (h>0).sum()>=2 and np.all(np.diff(t)>0)
    x = dt/max(1.5,2.5*w)
    base = np.column_stack([np.ones(len(x)),x,x*x])
    flux = pixels[:,keep].sum(axis=1)
    obs = flux-keep.sum()*sky
    constant = np.median(base@np.linalg.lstsq(base[side],obs[side],rcond=None)[0])
    weights = np.linalg.pinv(np.column_stack([base,h]))[-1]
    assert np.isclose(weights@h,1.)
    delta = weights@(pixels[:,ok]-sky[:,None])
    brightest = np.argmax(delta)
    return dict(native=len(t),in_pulse=int(sum(h>0)),inside=int(keep.sum()),
                clipped=int(full.sum()-keep.sum()),outer=int(outer.sum()),
                target_flux_eps=constant,sky_eps=weights@sky,net_eps=weights@obs,
                aperture_ppm=weights@obs*1e6/constant if constant>0 else None,
                fixed_sky_ppm=weights@(flux-keep.sum()*other)*1e6/constant if constant>0 else None,
                max_delta_eps=delta[brightest],peak_pixels=rho[ok][brightest])


def query(path,url,params,fetch):
    memo=path.with_suffix('.json')
    if fetch and not memo.exists():
        response=http(url,path,max_time=300)
        assert response['http_status']=='200' and not response['curl_exit']
        dump(memo,dict(url=url,sha256=sha(path),response=response,**params))
    record=load(memo)
    assert record['url']==url and record['sha256']==sha(path)
    return memo


def measure(name,group,candidates,fetch):
    ref=group[0]
    sid,sector=ref['source_id'],int(ref['sector'])
    base=BATCHES[ref['sample']]
    star=base/'targets'/(sid+'.json')
    src=load(star)['match']
    obs=base/'sectors'/f'{sid}_s{sector:04d}.json'
    data=load(obs)['sector']
    lc=ROOT/data['path']
    assert sha(lc)==data['sha256'] and src['tic_id']==ref['tic_id']
    header=fits.getheader(lc)
    cam,chip=header['CAMERA'],header['CCD']
    assert header['SECTOR']==sector and str(header['TICID'])==ref['tic_id']
    ra,dec=float(src['ra']),float(src['dec'])
    pos=SkyCoord(ra,dec,unit='deg')
    pins=[star,obs,lc]
    url='https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'
    here=D/(name+'.reply')
    memo=query(here,url+urlencode(dict(ra=ra,dec=dec,x=9,y=9,units='px',sector=sector)),
               dict(source_id=sid,request=name),fetch)
    pins.extend((memo,here))
    assert load(here)['results']==[] and 'sector' in load(here)['msg']
    anchors=[]
    for row in candidates:
        if (row['cutout'] and row['sector']==ref['sector'] and row['camera']==str(cam)
                and row['ccd']==str(chip)):
            f=ROOT/row['cutout']
            assert sha(f)==row['cutout_sha256']
            pins.append(f)
            w=WCS(fits.getheader(f,2))
            xy=np.array(w.world_to_pixel_values(ra,dec))
            anchors.append((np.linalg.norm(xy-4),f,w,xy))
    _,path,wcs,xy=min(anchors,key=lambda q:q[0])
    for offset in (1.8,2.8,3.6):
        inside=wcs.pixel_to_world(*np.add(xy,[0.,offset]))
        n=9 if offset<3 else 13
        q=url+urlencode(dict(ra=inside.ra.deg,dec=inside.dec.deg,x=n,y=n,units='px',sector=sector))
        field=D/(name+f'_y{offset:.1f}_{n}.zip')
        meta=query(field,q,dict(name=name,source_id=sid,camera=cam,ccd=chip,offset=offset,
                   side=n,anchor=str(path.relative_to(ROOT)),anchor_sha256=sha(path)),fetch)
        pins.extend((meta,field))
        assert sha(path)==load(meta)['anchor_sha256']
        if is_zipfile(field):
            break
        assert load(field)['results']==[]
    else:
        raise ValueError('No offset image for '+name)
    rows=[]
    with ZipFile(field) as z:
        [member]=[m for m in z.namelist() if m.endswith('.fits')]
        with fits.open(BytesIO(z.read(member))) as h:
            hdr=h[1].header
            assert (hdr['SECTOR'],hdr['CAMERA'],hdr['CCD'],hdr['TIMESYS'])==(sector,cam,chip,'TDB')
            x,y=[float(v) for v in WCS(h[2].header).world_to_pixel(pos)]
            assert 0<x<n and 0<y<n and h[1].data['FLUX'].shape[1:]==(n,n)
            d=h[1].data
            for e in group:
                assert e['source_id']==sid and int(e['sector'])==sector
                c,w=float(e['center_btjd']),float(e['duration_days'])
                select=(d['QUALITY']==0) & np.isfinite(d['TIME']) & (abs(d['TIME']-c)<max(1.5,2.5*w))
                result=aperture(d['FLUX'][select].astype(float),d['TIME'][select].astype(float),(x,y),c,w)
                rows.append(dict(event_id=e['event_id'],source_id=sid,tic_id=e['tic_id'],
                    sector=sector,camera=cam,ccd=chip,center_btjd=c,duration_days=w,raw_ppm=e['raw_ppm'],
                    offset=offset,nside=n,target_x=x,target_y=y,detector_row=hdr['2CRV4P']+y,
                    detector_col=hdr['1CRV4P']+x,field_sha256=sha(field),**result))
    return rows,pins


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    data=list(records(IMAGES/'measurements.csv'))
    assert len(data)==load(IMAGES/'summary.json')['events']
    groups={}
    for r in data:
        if r['image_status']=='error':
            name=f"tic{r['tic_id']}_s{int(r['sector']):04d}"
            groups.setdefault(name,[]).append(r)
    out,inputs=[],set()
    for name,group in sorted(groups.items()):
        rows,pins=measure(name,group,data,args.fetch)
        out.extend(rows)
        inputs.update(pins)
        for x in rows:
            print(x['tic_id'],x['sector'],round(x['detector_row'],2),x['inside'],x['clipped'],
                  x['aperture_ppm'],x['fixed_sky_ppm'],x['peak_pixels'])
    directory=OUT/'smoke' if args.smoke or args.fetch else CAT
    write(directory/'edge_apertures.csv',clean(out))
    dump((directory if directory!=CAT else D)/'edges.json',dict(
        events=len(out),fields=len(groups),table=sha(directory/'edge_apertures.csv'),
        inputs={str(f.relative_to(ROOT)):sha(f) for f in sorted(inputs)}))


if __name__=='__main__':
    run()

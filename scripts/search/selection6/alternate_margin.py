"""Offset cutouts for two TARS sectors missing from the standard cone.

Preserve the original no-coverage replies. The new pointing only changes
which stamp MAST returns, not the coordinates used for either measurement.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile,is_zipfile

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import tess_stars2px as tess

from . import OUT,CAT,ROOT,load,dump,sha
from .alternate_inputs import signals
from .alternate_checks import clock
from .catalog import write
from .census import source
from .edge_checks import query, aperture
from .epoch_checks import pin
from .field_cubes import model
from .roster import BATCHES
from .imaging import valid
from scripts.search.selection3_review import clean

CASES={('1415165305689733120',85),('4639745903061778432',89)}
FOLDER=OUT/'alternative/imaging'
URL='https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'


def position(row,star,delta):
    x,y=float(row['col']),float(row['row'])
    def sky(step):
        return np.array(tess.tess_stars2px_reverse_function_entry(
             int(row['sector']),int(row['camera']),int(row['ccd']),x,y+step,scInfo=model())[:2])
    change=sky(delta)-sky(0.)
    return (float(star['ra'])+change[0])%360.,float(star['dec'])+change[1]


def obtain(row,star,pins,fetch):
    sid,s=star['source_id'],int(row['sector'])
    camera,ccd=map(int,(row['camera'],row['ccd']))
    base=FOLDER/sid
    name=f's{s:04d}'
    reply=base/(name+'.zip')
    assert load(reply)['results']==[] and 'Missing sector' in load(reply)['msg']
    pin(pins,reply)
    anchor=base/(name+'.json')
    assert 0.<float(row['row'])<10.
    for dy in (3.5,3.,2.5,2.,4.):
        a,d=position(row,star,dy)
        url=URL+urlencode(dict(ra=a,dec=d,x=9,y=9,units='px',sector=s))
        archive=base/f'{name}_north{dy:.1f}.zip'
        memo=query(archive,url,dict(source_id=sid,sector=s,pixel_shift_y=dy),fetch)
        pin(pins,memo)
        pin(pins,archive)
        if not is_zipfile(archive):
            assert load(archive)['results']==[]
            continue
        with ZipFile(archive) as z:
            images=[m for m in z.namelist() if m.endswith('.fits')]
            for i,item in enumerate(images):
                file=base/Path(item).name
                if fetch and not file.exists():
                    file.write_bytes(z.read(item))
                assert valid(file,s)
                pin(pins,file)
                with fits.open(file) as h:
                    hd=h[1].header
                    if (hd['CAMERA'],hd['CCD'])!=(camera,ccd):
                        continue
                    x,y=WCS(h[2].header).world_to_pixel_values(float(star['ra']),float(star['dec']))
                    x,y=float(x),float(y)
                    ok=np.isfinite(h[1].data['FLUX']).all(axis=(1,2))&(h[1].data['QUALITY']==0)
                    print(star['tic_id'],s,dy,x,y,hd['2CRV4P']+y,ok.sum(),flush=True)
                    if not (-.5<=x<8.5 and -.5<=y<8.5):
                        continue
                record=dict(source_id=sid,sector=s,requested=url,reused_zip=False,
                            path=str(file.relative_to(ROOT)),sha256=sha(file),detector_shift=dy,
                            original_response_sha256=sha(reply),offset_product_sha256=sha(archive),x=x,y=y)
                if fetch and not anchor.exists():
                    dump(anchor,record)
                pin(pins,anchor)
                assert load(anchor)==record
                return file,record
    raise ValueError('No covering stamp for '+sid)


def run(fetch,smoke):
    pins={}
    pin(pins,OUT/'pointing/reader/tess_stars2px.py')
    projected={(r['source_id'],int(r['sector'])):r for r in source(OUT/'footprint/projected.csv.gz',pins)
               if (r['source_id'],int(r['sector'])) in CASES and r['camera']==r['ccd']=='4'}
    assert projected.keys()==CASES
    tasks={}
    for q,t,entries in signals(pins):
        e,visits=clock(q,t,entries)
        for v in visits:
            key=(q['source_id'],v['sector'])
            if key in CASES:
                if key not in tasks:
                    file=BATCHES[q['sample']]/'targets'/(q['source_id']+'.json')
                    pin(pins,file)
                    star=load(file)['match']
                    assert star['source_id']==q['source_id'] and star['tic_id']==q['tic_id']
                    stamp,m=obtain(projected[key],star,pins,fetch)
                    tasks[key]=(stamp,m,[])
                tasks[key][2].append(v)
    assert tasks.keys()==CASES
    if fetch:
        return
    rows=[]
    for (sid,s),(stamp,m,visits) in tasks.items():
        with fits.open(stamp) as h:
            d=h[1].data
            xy=np.array([m['x'],m['y']])
            for v in visits:
                c,w=v['center_btjd'],v['duration_days']
                select=(d['QUALITY']==0)&np.isfinite(d['TIME'])&(abs(d['TIME']-c)<max(1.5,2.5*w))
                stars=d['FLUX'][select].astype(float)
                t=d['TIME'][select].astype(float)
                v.update(x=m['x'],y=m['y'],offset=m['detector_shift'])
                if len(t)<15 or (abs(t-c)<w/2).sum()<2:
                    v.update(result='sparse')
                else:
                    v.update(result='measured',**aperture(stars,t,xy,c,w))
                rows.append(v)
    dest=OUT/('smoke/alternate_margin' if smoke else 'alternate_margin')
    dest.mkdir(exist_ok=True,parents=True)
    path=(dest if smoke else CAT)/'alternate_margin.csv'
    write(path,clean(rows))
    summary=dict(epochs=len(rows),measured=sum(r['result']=='measured' for r in rows),sectors=len(tasks))
    dump(dest/'checks.json',dict(inputs=pins,files={path.name:sha(path)},summary=summary))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

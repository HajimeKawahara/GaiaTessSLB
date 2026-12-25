"""Larger TESS FFIs for an independent reduction of the selected 181-day signal.

The exposure times and sky photons are shared with the seven-pixel cutouts.
Do not treat a different detector footprint as an independent observation.
"""
import time
from urllib.parse import urlencode
from zipfile import ZipFile

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

from . import CAT,OUT,ROOT,dump,load,sha
from .census import source
from .chord_test import SID,KEY
from scripts.common.archive import http

AREA=OUT/'chord_field/imaging'
SIZE=13


def query(star,s):
    ra,dec=float(star['ra']),float(star['dec'])
    endpoint='https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'
    return endpoint+urlencode(dict(ra=ra,dec=dec,x=SIZE,y=SIZE,units='px',sector=s))


def valid(star,s,where):
    with fits.open(where) as hd:
        hdr=hd[1].header
        m=hd[1].data
        assert int(hdr['SECTOR'])==s and hdr['TIMESYS']=='TDB'
        assert m['FLUX'].shape[1:]==(SIZE,SIZE) and len(m)>50
        xy=WCS(hd[2].header).world_to_pixel_values(float(star['ra']),float(star['dec']))
        assert np.max(np.abs(np.array(xy)-(SIZE-1)/2))<1.5


def obtain(star,s):
    url=query(star,s)
    receipt=AREA/f's{s:04d}.json'
    if receipt.exists():
        q=load(receipt)
        assert q['requested']==url and q['sha256']==sha(ROOT/q['path'])
        valid(star,s,ROOT/q['path'])
        return q
    archive=AREA/f's{s:04d}.zip'
    result=http(url,archive,max_time=400)
    if result['curl_exit'] or result['http_status']!='200':
        raise RuntimeError(result)
    with ZipFile(archive) as series:
        files=[key for key in series.namelist() if key.endswith('.fits')]
        assert len(files)==1
        target=AREA/f's{s:04d}.fits'
        target.write_bytes(series.read(files[0]))
    valid(star,s,target)
    q=dict(source_id=SID,sector=s,path=str(target.relative_to(ROOT)),sha256=sha(target),
           requested=url,archive=str(archive.relative_to(ROOT)),archive_sha256=sha(archive),
           fits_name=files[0])
    dump(receipt,q)
    return q


def collect():
    AREA.mkdir(exist_ok=True,parents=True)
    star,=[s for s in source(CAT/'census.csv.gz',{}) if s['source_id']==SID]
    sectors=sorted({int(q['sector']) for q in source(CAT/'direct_opportunities.csv.gz',{}) if q['test_id']==KEY})
    for j in range(4):
        remaining=[]
        for s in sectors:
            try:
                info=obtain(star,s)
                print('Checked',s,info['fits_name'],flush=True)
            except Exception as exc:
                remaining.append(s)
                print('Retry',s,repr(exc)[:160],flush=True)
            time.sleep(4.)
        sectors=remaining
        if not sectors:
            return
        time.sleep(30.)
    raise RuntimeError(sectors)


if __name__=='__main__':
    collect()

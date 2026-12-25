"""Public bandpasses for an indicative blackbody beaming scale.

Profiles from the SVO Filter Profile Service. Integrate photon counts.
A blackbody gives a scale for this check. Extinction, line blanketing,
model atmosphere spectra and a second luminous source can modify it.
"""
import argparse
from datetime import datetime,timezone
import time
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

import numpy as np
from astropy.table import Table
from scripts.common.archive import http
from . import OUT,ROOT,sha,dump,load
from .epoch_checks import pin

BASE='https://svo2.cab.inta-csic.es/theory/fps/fps.php'
FILTERS={'g':'GAIA/GAIA4.G','bp':'GAIA/GAIA4.Gbp','rp':'GAIA/GAIA4.Grp',
         'ztf1':'Palomar/ZTF.g','ztf2':'Palomar/ZTF.r','ztf3':'Palomar/ZTF.i'}
DEST=OUT/'beam_fit'/'response'


def response(path,name):
    root=ET.parse(path).getroot()
    meta={v.get('name'):v.get('value') for v in root.iter() if v.tag.split('}')[-1]=='PARAM'}
    assert meta.get('filterID')==name,meta.get('filterID')
    tab=Table.read(path,format='votable')
    x=tab['Wavelength'].quantity.to_value('nm')
    y=np.asarray(tab['Transmission'],float)
    assert np.isfinite(x+y).all() and np.all(np.diff(x)>0.)
    assert x.min()>150. and x.max()<1300. and len(x)>=20 and y.max()>0.
    return x,y


def read(pins,download=False):
    for key,name in FILTERS.items():
        url=BASE+'?'+urlencode(dict(ID=name))
        dest=DEST/(key+'.vot')
        req=dest.with_suffix('.request.json')
        if not req.exists() and download:
            stamp=datetime.now(timezone.utc)
            status=http(url,dest,max_time=120)
            if status['http_status']!='200' or status['curl_exit']:
                raise ValueError((key,status))
            x,y=response(dest,name)
            dump(req,dict(time_utc=stamp.isoformat(),response=status,band=key,filter=name,
                 path=str(dest.relative_to(ROOT)),sha256=sha(dest),samples=len(x)))
            time.sleep(2.)
        r=load(req)
        assert r['response']['url']==url and r['filter']==name and r['band']==key
        assert ROOT/r['path']==dest and r['response']['http_status']=='200'
        pin(pins,req)
        pin(pins,dest,r['sha256'])
        x,y=response(dest,name)
        assert len(x)==r['samples']
        yield key,(x,y)


def coefficient(profile,teff):
    x,y=profile
    # x in nm. Photon rate density is proportional to lambda B_lambda.
    u=1.4387768775e7/(float(teff)*x)
    w=np.maximum(y,0.)/(x**4*np.expm1(u))
    f=-u/np.expm1(-u)
    return np.trapezoid(f*w,x)/np.trapezoid(w,x)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    for key,p in read({},cli.parse_args().fetch):
        x,y=p
        print(key,len(x),x.min(),x.max(),y.min(),y.max(),coefficient(p,5075.),flush=True)

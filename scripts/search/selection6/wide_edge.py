"""Recover a TESSCut missed at a detector boundary using a small pointing offset.

Use the QLP CCD and nominal TESS focal-plane model only to choose the
request position. All flux and astrometry subsequently use the true
source coordinates in the returned cutout WCS, without extrapolating
missing pixels.
"""
import argparse
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import tess_stars2px as fp

from . import ROOT,OUT,load,dump,sha,imaging
from .wide_data import STORE


def recover(sid,sector,dx,dy):
    folder=STORE/sid
    receipt=folder/f's{sector:04d}.json'
    problem=receipt.with_suffix('.zip')
    assert not receipt.exists() and 'Missing sector information' in load(problem).get('msg','')
    source=OUT/'targets'/(sid+'.json')
    record=OUT/'sectors'/f'{sid}_s{sector:04d}.json'
    star=load(source)['match']
    sec=load(record)['sector']
    assert sec['source_id']==sid==star['source_id'] and sec['sector']==sector
    original=ROOT/sec['path']
    with fits.open(original) as h:
        cam,ccd=(h[0].header[k] for k in ('CAMERA','CCD'))
        assert int(h[0].header['SECTOR'])==sector
    sky=np.asarray([star['ra'],star['dec']],float)
    x,y=fp.tess_stars2px_function_entry(1,*sky,trySector=sector)[6:8]
    assert len(x)==len(y)==1
    def reverse(ix,iy):
        return np.array(fp.tess_stars2px_reverse_function_entry(sector,cam,ccd,float(x[0]+ix),float(y[0]+iy))[:2])
    requested=sky+(reverse(dx,dy)-reverse(0,0))
    alternate=folder/f'offset_{dx}_{dy}'
    (alternate/sid).mkdir(exist_ok=True,parents=True)
    with patch.object(imaging,'FIELDS',alternate):
        result=imaging.cube(dict(star,ra=requested[0],dec=requested[1]),sector)
    with fits.open(ROOT/result['path']) as hd:
        hdr=hd[1].header
        assert (hdr['CAMERA'],hdr['CCD'],hdr['SECTOR'])==(cam,ccd,sector)
        xy=np.array(WCS(hd[2].header).world_to_pixel_values(*sky),float)
        assert np.all(abs(xy-4.)<=3.5),xy
        tab=hd[1].data
        ok=(tab['QUALITY']==0)&np.isfinite(tab['TIME'])
        valid=np.isfinite(tab['FLUX'][ok])
        assert min(valid.shape[1:])==9 and valid[:,round(xy[1]),round(xy[0])].all()
        print(sid,sector,cam,ccd,xy,valid[0].sum(),len(valid))
    pins={f.relative_to(ROOT).as_posix():sha(f) for f in (source,record,original,problem)}
    result.update(target_xy=xy.tolist(),offset_requested=[dx,dy],offset_sources=pins)
    assert not receipt.exists()
    dump(receipt,result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sid')
    cli.add_argument('sector',type=int)
    cli.add_argument('dx',type=float)
    cli.add_argument('dy',type=float)
    recover(**vars(cli.parse_args()))

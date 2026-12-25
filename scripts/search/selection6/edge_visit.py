"""Recover a repeat-visit cutout rejected near the edge of the MAST footprint."""
import argparse
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from . import ROOT, OUT, sha, dump, load
from . import imaging, image_visits


def recover(sid,sector,dx,dy):
    dest = image_visits.NEW/sid/f's{sector:04d}.json'
    assert not image_visits.find(sid,dest.name).exists()
    issue = dest.with_suffix('.zip')
    assert issue.is_file() and 'Missing sector information' in load(issue).get('msg','')
    t = load(OUT/'targets'/(sid+'.json'))['match']
    m = load(OUT/'sectors'/f'{sid}_s{sector:04d}.json')['sector']
    path = ROOT/m['path']
    assert m['source_id']==sid==t['source_id'] and m['sector']==sector
    with fits.open(path) as h:
        cam,ccd = h[0].header['CAMERA'],h[0].header['CCD']
        wcs = WCS(h[2].header)
        star = np.array([float(t[k]) for k in ['ra','dec']])
        xy = np.asarray(wcs.world_to_pixel_values(*star))
        req = [float(a) for a in wcs.pixel_to_world_values(*(xy+[dx,dy]))]
    imaging.FIELDS = image_visits.AREA/'edge'/f'{dx}_{dy}'
    (imaging.FIELDS/sid).mkdir(exist_ok=True,parents=True)
    r = imaging.cube(dict(t,ra=req[0],dec=req[1]),sector)
    with fits.open(ROOT/r['path']) as h:
        head = h[1].header
        assert (cam,ccd)==(head['CAMERA'],head['CCD'])
        assert h[1].data['FLUX'].shape[1:]==(9,9)
        pos = np.asarray(WCS(h[2].header).world_to_pixel_values(*star))
        print(sid,sector,'camera',cam,'CCD',ccd,'requested at',req,'target column,row in stamp',pos)
        assert np.max(abs(pos-4))<=3.25
    r.update(target_xy=pos.tolist(),offset_requested=[dx,dy],offset_wcs=m['path'],
             offset_wcs_sha256=sha(path),original_response=str(issue.relative_to(ROOT)),
             original_sha256=sha(issue))
    assert not dest.exists()
    dump(dest,r)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sid')
    cli.add_argument('sector',type=int)
    cli.add_argument('dx',type=int)
    cli.add_argument('dy',type=int)
    recover(**vars(cli.parse_args()))

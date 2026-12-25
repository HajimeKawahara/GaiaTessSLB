"""Fetch larger TESS windows midway to two suspected contaminating eclipses."""
import time

from astropy.coordinates import SkyCoord
from astropy import units as u

from . import CAT, OUT, load, imaging
from .census import BATCH,source
from .epoch_checks import pin

DIR=OUT/'paired_eclipses'
NEARBY={'5526774331797759488':'5526774297438026624',
        '5932680622811390976':'5932680661530319744'}


def systems(pins):
    stars={q['source_id']:q for q in source(CAT/'census.csv.gz',pins) if q['source_id'] in NEARBY}
    assert set(stars)==set(NEARBY)
    for sid,target in stars.items():
        _,base,_=BATCH[target['sample']]
        field=OUT/'signed_positions/imaging'/sid/'field.csv'
        pin(pins,field.with_suffix('.json'))
        pin(pins,field,load(field.with_suffix('.json'))['sha256'])
        other=NEARBY[sid]
        companion,=[q for q in source(field,pins) if q['source_id']==other]
        a,b=[SkyCoord(float(r['ra']),float(r['dec']),unit='deg') for r in (target,companion)]
        east,north=[k.arcsec for k in a.spherical_offsets_to(b)]
        axis=a.spherical_offsets_by(east/2*u.arcsec,north/2*u.arcsec)
        request=dict(ra=axis.ra.deg,dec=axis.dec.deg,source_id=sid,tic_id='')
        pairs=dict(nearby=other,east=east,north=north,separation=a.separation(b).arcsec,
                   neighbor_g=float(companion['phot_g_mean_mag']),neighbor_rp=float(companion['phot_rp_mean_mag']))
        sectors=[int(q['sector']) for q in source(base/'ledger/sectors.csv.gz',pins)
                 if q['source_id']==sid and q['usable']=='True']
        yield target,request,pairs,sorted(sectors)


def collect():
    imaging.FIELDS=DIR/'pixels'
    for target,request,neighbor,sectors in systems({}):
        sid=target['source_id']
        path=imaging.FIELDS/sid
        path.mkdir(parents=True,exist_ok=True)
        for s in sectors:
            for j in range(5):
                try:
                    row=imaging.cube(request,s)
                    assert row['source_id']==sid and row['sector']==s and not row['reused_zip']
                    print(target['tic_id'],s,row['path'],flush=True)
                    break
                except Exception as exc:
                    if j==4:
                        raise
                    print('Retry',target['tic_id'],s,str(exc)[:110],flush=True)
                    time.sleep(5+j*10)


if __name__=='__main__':
    collect()

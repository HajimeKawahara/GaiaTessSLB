"""Collect TESS cutouts along the full Gaia timing error ellipse.

Retain all sectors of the signed winners, even at the boundary of the
pipeline time range. Also test any other TESS sector intersecting the
three-sigma projected ellipse at either permitted foreground node. Use
the measured sector spans, extended only by one pulse duration.
"""
import argparse
from collections import Counter,defaultdict
import math
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from . import CAT,OUT,ROOT,load,dump,sha
from . import rank_frames as rank,anchor_frames,direct_coverage,direct_fields,imaging
from .catalog import write
from .census import source
from .epoch_checks import pin

STORE=OUT/'arc_archive/imaging'


def recover_margin(pins=None,fetch=True):
    """Recenter one truncated field on rows with data using its own WCS.

    A cone centered at the Gaia position returns no S111 stamp. Evaluate
    the target at its actual sky position, close to the first CCD row.
    """
    sid='5421974346632352768'
    s=111
    if pins is None:
        pins={}
    r,=[r for r in source(CAT/'field_recovery.csv',pins) if r['source_id']==sid and int(r['sector'])==s]
    assert r['method']=='finite' and sha(ROOT/r['file'])==r['raw_sha256']
    pin(pins,ROOT/r['file'],r['raw_sha256'])
    with fits.open(ROOT/r['file']) as h:
        assert h[1].data['FLUX'].shape[1:]==(11,11)
        z=h[1].data
        use=np.isfinite(z['FLUX'][z['QUALITY']==0]).all(axis=0)
        assert use[2:].all() and not use[:2].any()
        old=WCS(h[2].header)
        a,d=old.pixel_to_world_values(5.,6.)
    star,=[u for u in source(CAT/'census.csv.gz',pins) if u['source_id']==sid]
    info=dict(source_id=sid,tic_id=star['tic_id'],ra=float(a),dec=float(d))
    base=STORE/sid
    if fetch:
        base.mkdir(exist_ok=True,parents=True)
    # Keep the original sky position for the common detector reduction.
    if fetch:
        with patch.object(imaging,'FIELDS',STORE):
            imaging.cube(info,s)
    receipt=base/f's{s:04d}.json'
    pin(pins,receipt)
    q=load(receipt)
    assert q['source_id']==sid and q['sector']==s
    pin(pins,ROOT/q['path'],q['sha256'])
    with fits.open(ROOT/q['path']) as h,fits.open(ROOT/r['file']) as original:
        xy=WCS(h[2].header).world_to_pixel_values(float(star['ra']),float(star['dec']))
        assert int(h[1].header['CAMERA'])==4 and int(h[1].header['CCD'])==1
        assert abs(xy[0]-4.)<=1. and -.5<xy[1]<1.5
        z=h[1].data
        assert np.isfinite(z['FLUX'][z['QUALITY']==0]).all(axis=(1,2)).sum()>=4500
        large=original[1].data
        for key in ('TIME','QUALITY'):
            assert np.array_equal(z[key],large[key],equal_nan=True)
        assert np.array_equal(z['FLUX'],large['FLUX'][:,2:,1:10],equal_nan=True)
        print(sid,s,xy,q['path'],len(z),flush=True)
    return q


def coverage(row,first,last):
    p,c,w,sp,sc,cov,f=[float(row[k]) for k in ('period_days','center_btjd','central_width_days',
            'sigma_period','sigma_tc','covariance_pt','chi2dof')]
    scale=3.*math.sqrt(max(1.,f))
    assert sp>0. and sc>0. and abs(cov)<=sp*sc
    # The timing search limits period changes to 6 percent. Bound all cycles,
    # including observations earlier than the pivot time.
    bound=math.ceil((max(abs(first-c),abs(last-c))+scale*sc+w)/(.94*p))+1
    for n in range(-bound,bound+1):
        center=c+p*n
        distance=max(0.,first-center,center-last)
        if distance<=w+scale*math.sqrt(max(0.,sc**2+n**2*sp**2+2*n*cov)):
            yield n


def inventory(preview,pins):
    all_stars={r['source_id']:(r,events,needed) for r,events,needed in rank.sample(preview,pins)}
    ids=set(all_stars)
    spans=direct_coverage.sectors(ids,pins)
    stamp={(r['source_id'],int(r['sector'])):r for r in source(CAT/'detector_sectors.csv.gz',pins)
           if r['source_id'] in ids and r['status']=='measured'}
    entries=defaultdict(list)
    for r in source((OUT/'smoke/predict_epochs' if preview else CAT)/'gaia_predictions.csv.gz',pins):
        if (r['source_id'] in ids and r['velocity_mask']=='valid' and r['geometry']=='central'
                and r['node']!='opposite' and r['eligible']=='True' and float(r['delta'])<=16.):
            entries[r['source_id']].append(r)
    assert ids==entries.keys()
    for sid,(star,events,needed) in all_stars.items():
        direct_fields.read(star,pins)
        for s,q in spans[sid].items():
            first,last=float(q['first_btjd']),float(q['last_btjd'])
            possible=sorted(set(n for r in entries[sid] for n in coverage(r,first,last)))
            used=s in needed
            row=dict(source_id=sid,tic_id=star['tic_id'],sector=s,first=first,last=last,
                     original=used,possible=' '.join(map(str,possible)),requested=bool(used or possible))
            if not row['requested']:
                yield star,row
                continue
            if (sid,s) in stamp:
                v=stamp[sid,s]
                row.update(origin=v['origin'],file=v['file'],raw_sha256=v['raw_sha256'])
            else:
                meta=rank.lookup(star,s) or STORE/sid/f's{s:04d}.json'
                if meta.is_file():
                    pin(pins,meta)
                    v=load(meta)
                    assert v['source_id']==sid and int(v['sector'])==s
                    if sid=='5421974346632352768' and s==111:
                        assert v==recover_margin(pins,fetch=False)
                    row.update(origin='stamp',file=v['path'],raw_sha256=v['sha256'],
                               metadata=str(meta.relative_to(ROOT)))
            yield star,row


def run(preview,smoke,check,fetch,passes):
    assert not preview or smoke or check or fetch
    pins={}
    sectors=[]
    missing=[]
    for star,row in inventory(preview,pins):
        sectors.append(row)
        if row['requested'] and not row.get('file'):
            missing.append((star,row['sector']))
    counts=dict(stars=len({q['source_id'] for q in sectors}),sectors=len(sectors),
                original=sum(v['original'] for v in sectors),needed=sum(v['requested'] for v in sectors))
    print('Coverage',counts,'missing',len(missing),flush=True)
    if check:
        return
    if fetch:
        with patch.object(anchor_frames,'PLACE',STORE):
            anchor_frames.fetch(sorted(missing,key=lambda job:job[0]['no_nss_solution']!='True'),passes)
        return
    assert not missing
    assert len(sectors)==len({(v['source_id'],v['sector']) for v in sectors})
    cached={(v['source_id'],int(v['sector'])):v for v in
            source((OUT/'smoke/rank_frames' if preview else CAT)/'rank_assets.csv.gz',pins)}
    assert len(cached)==counts['original']
    for r in sectors:
        if r['requested']:
            pin(pins,ROOT/r['file'],r['raw_sha256'])
        if r['original']:
            v=cached[r['source_id'],r['sector']]
            assert all(v[k]==r[k] for k in ('file','raw_sha256'))
    root=(OUT/'smoke' if smoke else OUT)/'arc_frames'
    root.mkdir(exist_ok=True,parents=True)
    path=(root if smoke else CAT)/'arc_frames.csv.gz'
    write(path,sectors)
    counts.update(origin=Counter(v.get('origin','excluded') for v in sectors))
    dump(root/'checks.json',dict(inputs=pins,summary=counts,files={path.name:sha(path)}))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ('smoke','preview','check','fetch'):
        cli.add_argument('--'+flag,action='store_true')
    cli.add_argument('--passes',type=int,default=6)
    cli.add_argument('--margin',action='store_true')
    args=vars(cli.parse_args())
    if args.pop('margin'):
        recover_margin()
    else:
        run(**args)

"""Locate the apparent positive train of TIC 394400967 in detector units.

The provisional 4.856 d spacing was apparent in the trigger timestamps.
Use it only to assign cycles. Fit one time per cycle, then compare signed
difference images on a common tangent plane. The grid and width are
diagnostic choices, independent of any promotion threshold.
"""
import argparse
from collections import Counter

import numpy as np
from astropy.coordinates import SkyCoord

from scripts.pixels.tic52869343 import contrast
from scripts.search.selection3_review import clean
from . import ROOT, dump, load, sha
from .catalog import write
from .census import BATCH, source
from .differential import detector
from .epoch_checks import pin

SID='5853242149032200704'
TIC='394400967'
CAT,OUT,_=BATCH['faint']
WIDTH=.23
HALF=1.2


def ephemeris(pins):
    rows=[r for r in source(CAT/'events.csv.gz',pins)
          if r['source_id']==SID and r['kind']=='single']
    rows.sort(key=lambda r:float(r['center_btjd']))
    first=float(rows[0]['center_btjd'])
    which={}
    for r in rows:
        n=round((float(r['center_btjd'])-first)/4.856)
        if n not in which or float(which[n]['score'])<float(r['score']):
            which[n]=r
    n=np.array(list(which))
    t=np.array([float(r['center_btjd']) for r in which.values()])
    p,c=np.polyfit(n,t,1)
    timing=[]
    for r in rows:
        epoch=float(r['center_btjd'])
        k=round((epoch-first)/4.856)
        timing.append(dict(event_id=r['event_id'],tic_id=TIC,source_id=SID,sector=r['sector'],
                           score=r['score'],center_btjd=epoch,priority=r['priority'],cycle=k,
                           used=r is which[k],residual_days=epoch-c-k*p))
    return float(c),float(p),timing


def grid(limit=40,step=1):
    q=np.arange(-limit,limit+.1,step,dtype=float)
    return np.array(np.meshgrid(q,q)).reshape(2,-1).T


def projected(a,offsets,c,p):
    """Average local continuum-subtracted images within a sector."""
    xy=a.center+offsets@np.linalg.inv(a.sky).T
    spatial=np.array([a.profile(v) for v in xy])@a.proj.T
    weight=np.sum(spatial**2,axis=1)
    used=[]
    for n in np.unique(np.rint((a.times-c)/p).astype(int)):
        m,counts=contrast(a.times,c+n*p,a.cad,WIDTH,HALF)
        if m is None:
            continue
        diff=m.w@(a.pixels[m.sl]-a.ref)
        used.append((n,m.norm,spatial@(a.proj@diff),counts))
    return weight,used


def best(num,den,offsets):
    assert np.min(den)>0
    peak=np.argmax(-num/np.sqrt(den))
    zero=np.argmin(np.linalg.norm(offsets,axis=1))
    east,north=offsets[peak]
    return dict(east=east,north=north,separation=np.hypot(east,north),
                eps=num[peak]/den[peak],target_eps=num[zero]/den[zero]),peak


def near(star,position,pins):
    field=OUT/'imaging'/SID/'field.csv'
    receipt=field.with_suffix('.json')
    pin(pins,receipt)
    pin(pins,field,load(receipt)['sha256'])
    folder=OUT/'inverted/field'
    def extra(name):
        receipt=folder/(name+'.json')
        path=folder/(name+'.csv')
        pin(pins,receipt)
        info=load(receipt)
        pin(pins,path,info['sha256'])
        data={r['source_id']:r for r in source(path,pins)}
        assert len(data)==info['rows']
        return data
    flags=extra('bright')
    orbit=extra('nss_two_body_orbit')
    assert set(flags)==set(load(folder/'bright.json')['queried'])
    origin=SkyCoord(float(star['ra']),float(star['dec']),unit='deg')
    matches=[]
    for r in source(field,pins):
        if float(r['separation_deg'])*3600>40:
            continue
        sky=SkyCoord(float(r['ra']),float(r['dec']),unit='deg')
        east,north=[v.arcsec for v in origin.spherical_offsets_to(sky)]
        d=np.hypot(east-position['east'],north-position['north'])
        if d<=10 or r['source_id']==SID:
            matches.append(dict(tic_id=TIC,source_id=SID,member=r['source_id'],east=east,north=north,
                            residual_arcsec=d,rp=r['phot_rp_mean_mag'],g=r['phot_g_mean_mag'],
                            variable_class=flags.get(r['source_id'],{}).get('phot_variable_best_class'),
                            class_queried=r['source_id'] in flags,
                            orbital_period=orbit.get(r['source_id'],{}).get('period'),
                            solution=orbit.get(r['source_id'],{}).get('solution_type')))
    return sorted(matches,key=lambda r:r['residual_arcsec'])


def run(smoke):
    folder=OUT/('smoke/inverted' if smoke else 'inverted')
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    c,p,timing=ephemeris(pins)
    file=OUT/'ledger/targets'/(SID+'.json')
    pin(pins,file)
    meta=load(file)
    path=OUT/'targets'/file.name
    pin(pins,path,meta['source_sha256'])
    star=load(path)['match']
    offsets=grid()
    num,den=[],[]
    groups=[]
    table=[]
    for r in meta['sectors']:
        if not r['usable']:
            continue
        assert r['provenance']=='TESScut aperture' and r['tic_id']==TIC
        pin(pins,ROOT/r['file'],r['raw_sha256'])
        a=detector(star,r,pins)
        scale,used=projected(a,offsets,c,p)
        assert used
        groups.append((a.sector,scale,used))
        num.append(sum(u/s**2 for n,s,u,k in used))
        den.append(scale*sum(1/s**2 for n,s,u,k in used))
        pos,_=best(num[-1],den[-1],offsets)
        row=dict(tic_id=TIC,source_id=SID,sector=a.sector,cycles=len(used),**pos)
        table.append(row)
        print('Sector',a.sector,len(used),np.round(list(pos.values()),2),flush=True)
    summed=np.sum(num,axis=0)
    total=np.sum(den,axis=0)
    position,index=best(summed,total,offsets)
    central=np.argmin(np.linalg.norm(offsets,axis=1))
    visits=[]
    for i,(s,scale,values) in enumerate(groups):
        omitted,_=best(summed-num[i],total-den[i],offsets)
        table[i].update(without_east=omitted['east'],without_north=omitted['north'])
        for n,noise,signal,k in values:
            visits.append(dict(tic_id=TIC,source_id=SID,sector=s,cycle=n,center_btjd=c+n*p,
                         eps=signal[index]/scale[index],target_eps=signal[central]/scale[central],**k))
    field=near(star,position,pins)
    assert field[0]['solution']=='EclipsingBinary' and field[0]['variable_class']=='ECL'
    used=[r['residual_days'] for r in timing if r['used']]
    info=dict(tic=TIC,period_days=p,center_btjd=c,openorbit_days=float(star['period_days']),
              pulses=len(timing),tiers=Counter(r['priority'] for r in timing),cycle_times=len(used),
              rms_minutes=np.std(used)*1440,measured=len(visits),sectors=len(groups),
              negative=sum(r['eps']<0 for r in visits),period_difference_seconds=(float(field[0]['orbital_period'])-p)*86400,
              nearest=field[0],**position)
    print(info,flush=True)
    tabledir=folder if smoke else CAT
    files={}
    for name,rows in [('inverted_timing.csv',timing),('inverted_images.csv',table),
                      ('inverted_neighbors.csv',field),('inverted_visits.csv',visits)]:
        file=tabledir/name
        write(file,clean(rows))
        files[name]=sha(file)
    dump(folder/'checks.json',clean(dict(inputs=pins,files=files,summary=info)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

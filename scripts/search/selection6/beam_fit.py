"""Independent photometric tests of the velocity scale implied by each orbit.

Estimate a signed beaming coefficient. Use a blackbody reference integrated
over a public bandpass, not an atmosphere likelihood. Keep every band
separate and allow a nuisance tide. This is a consistency check only.
"""
import argparse
from collections import Counter,defaultdict
import math
import numpy as np
from astropy.table import Table
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import beam_math as calc,passbands,direct_orbits
from .waveforms import tide
from .rv import rv,fore,wrap
from .catalog import write
from .census import source


def angle_map(star,pins,preview):
    """Join the scan orientation on the actual DR4 transit ID."""
    try:
        root=direct_orbits.product(star,'epoch_astrometry',preview,pins)
    except (AssertionError,FileNotFoundError):
        if preview:
            return {}
        raise
    if not root:
        return {}
    sid=star['source_id']
    tab=Table.read(root/sid/'epoch_astrometry.vot',format='votable')
    assert len(set(tab['transit_id']))==len(tab) and set(map(str,tab['source_id']))=={sid}
    ang={}
    for v in tab:
        x=np.ma.filled(np.ma.asarray(v['scan_pos_angle'][1:10],float),np.nan)
        x=np.radians(x[np.isfinite(x)])
        if len(x):
            ang[str(v['transit_id'])]=np.arctan2(np.sin(x).mean(),np.cos(x).mean())
    return ang


def curves(pins,preview):
    ca=OUT/'smoke/ca_spectra' if preview else CAT
    gaia=OUT/'smoke/gaia_light' if preview else CAT
    models=defaultdict(list)
    for r in source(ca/'ca_orbits.csv.gz',pins):
        if r['expected_k']:
            models[r['source_id']].append(r)
    angles={}
    for r in source(CAT/'census.csv.gz',pins):
        if r['source_id'] not in models:
            continue
        angles[r['source_id']]=angle_map(r,pins,preview)
    pool=defaultdict(lambda:defaultdict(list))
    for r in source(gaia/'gaia_light_samples.csv.gz',pins):
        sid=r['source_id']
        if sid not in models:
            continue
        for mode in ('use','strict'):
            if r[mode]=='True':
                point=(float(r['btjd']),float(r['flux']),float(r['flux_error']),sid,r['transit_id'])
                pool[sid][r['band'],mode].append(point)
    for file in [CAT/'ztf_more_curves.csv.gz',OUT/'ground/checks/curves.csv.gz']:
        for r in source(file,pins):
            sid=r['source_id']
            if sid not in models:
                continue
            # A time-independent per-object zero point is fitted below.
            # Do not use the moving local median of the pulse measurement.
            for mode in ('raw','peers'):
                b=r['zero_mmag']
                if mode=='peers' and not b:
                    continue
                mag=float(r['mag'])+(float(b)*1.e-3 if mode=='peers' else 0.)
                y=10.**(-.4*(mag-15.))
                e=y*math.log(10.)*.4*float(r['error_mag'])
                if not math.isfinite(y+e) or e<=0.:
                    continue
                point=(float(r['approx_btjd']),y,e,r['objectid'],r['hmjd'])
                pool[sid]['ztf'+r['filterid'],mode].append(point)
    if not preview:
        assert pool.keys()==models.keys()
    for sid in sorted(pool):
        for (band,key),pts in sorted(pool[sid].items()):
            times,signal,err,obj,tag=[np.asarray(v) for v in zip(*sorted(pts),strict=True)]
            angle=np.asarray([angles[sid].get(x,np.nan) for x in tag])
            yield models[sid],band,key,(times,signal,err,obj,angle)


def regress(model,profile,band,key,pts):
    t,y,e,obj,angle=pts
    p,k,ec,w,tp,inc,teff=[float(model[a]) for a in ('period_days','expected_k','eccentricity','omega_rad',
                                                     'periastron_btjd','inclination_deg','teff')]
    theta=[p,k,ec,w,tp,0.]
    beam=-1.e6*rv(theta,t)/calc.C
    eclipse=min(.02*p,1.)
    off=np.ones(len(t),bool)
    for omega in (w,w+np.pi):
        off&=abs(wrap(t-tp-fore(p,ec,omega),p))>eclipse
    thermal=passbands.coefficient(profile,teff)
    tides=tide(t,theta,inc)
    base={k0:model[k0] for k0 in ('source_id','tic_id','model','mode','control_tic','no_nss_solution')}
    base.update(band=band,quality=key,temperature=teff,expected_k=k,reference=thermal,
                expected_ppm=thermal*k*1.e6/calc.C,total=len(t),masked=len(t)-int(off.sum()))
    year=t*(2.*math.pi/365.25)
    time_terms=np.column_stack([fn(year*k) for k in (1,2) for fn in (np.sin,np.cos)]+[year-np.mean(year)])
    variants=[('all',np.ones(len(t),bool),False,None,obj),('away',off,False,None,obj),
              ('tide',off,True,None,obj),('annual',off,True,time_terms,obj)]
    if band.startswith('ztf'):
        season=np.cumsum(np.r_[0,np.diff(t)>60.])
        by_season=np.asarray([str(o)+'_'+str(i) for o,i in zip(obj,season,strict=True)])
        freq=Counter(by_season[off])
        use=off&np.array([freq[q]>=6 for q in by_season])
        variants.append(('season',use,True,None,by_season))
    else:
        mask=off&np.isfinite(angle)
        terms=np.column_stack([fn(angle*k) for k in (2,4) for fn in (np.sin,np.cos)])
        variants.append(('angle',mask,True,terms,obj))
    for label,ok,nuisance,extra,ids in variants:
        result,details=calc.solve(t[ok],y[ok],e[ok],ids[ok],beam[ok],tides[ok] if nuisance else None,
                                  extra[ok] if extra is not None else None)
        rec=dict(base,fit=label,retained=int(ok.sum()),**result)
        sample=[]
        if details is not None:
            z=result['beta']
            rec.update(ppm=z*k*1.e6/calc.C,error_ppm=result['uncertainty']*k*1.e6/calc.C,
                       reference_residual=(z-thermal)/result['uncertainty'])
            # Save all sufficient components to cross-check amplitudes by day.
            buckets=defaultdict(list)
            for j,i in enumerate(np.flatnonzero(ok)):
                buckets[math.floor(t[i])].append(j)
            for day,ids in buckets.items():
                x=details['xr'][ids]
                weight=details['weight'][ids]
                sample.append(dict(model=model['model'],band=band,quality=key,fit=label,
                    btjd_day=day,samples=len(ids),precision=np.sum(weight*x**2),
                    numerator=np.sum((weight*x)*details['yr'][ids]),
                    residual_moment=np.sum((weight*x)*details['residual'][ids])))
        yield rec,sample


def run(smoke,preview):
    assert smoke or not preview
    root=OUT/('smoke/beam_fit' if smoke else 'beam_fit')
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    profiles=dict(passbands.read(pins))
    tests,days=[],[]
    for models,band,key,data in curves(pins,preview):
        for r in models:
            for info,values in regress(r,profiles[band],band,key,data):
                tests.append(info)
                days+=values
        print(models[0]['tic_id'],band,key,len(data[0]),len(days),flush=True)
    files={}
    for name,rows in [('tests',tests),('days',days)]:
        path=(root if smoke else CAT)/('beam_'+name+'.csv.gz')
        write(path,clean(rows))
        files[path.name]=sha(path)
    tally=dict(stars=len({r['source_id'] for r in tests}),tested=len(tests),days=len(days),
               status=Counter(r['status'] for r in tests),bands=Counter(r['band'] for r in tests))
    dump(root/'checks.json',dict(summary=tally,inputs=pins,files=files,passbands=passbands.FILTERS))
    print(tally,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

"""Test whether a common orbit can produce the observed pulse of TIC 274625582.

Freeze the recorded TESS clocks. Compare a dark companion with the
public Gaia epoch measurements, then integrate its finite-source pulse
and fit the TESS scale. Re-use the search covariance and estimate excess
scatter away from the candidate with the search chord. This is a
consistency test conditional on the times. No search probability or
posterior weight is attached to a model in this table.
"""
import argparse
from math import sqrt,atan2,sin,cos

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import direct_orbits,dynamics,rv,lead_grid,lens_curve as lc,lead_binary as binary
from .census import source
from .catalog import write
from .lead_map import SID,TIC

# The nominal grid and the held seasons use the cold WD. Change one
# assumption at a time for the preselected lens and dense clocks.
BASE=dict(mass=1.,radius=1.,u=.6,inflate=1.)
VARIANTS=dict(mass_lo=dict(mass=.85),mass_hi=dict(mass=1.15),
              radius_lo=dict(radius=.85),radius_hi=dict(radius=1.15),
              warm=dict(inflate=1.10),point=dict(inflate=0.),
              weak_limb=dict(u=.35),strong_limb=dict(u=.85))
COMPARE='lens dense'.split()
CORE=COMPARE+['omit_1','omit_2','omit_3']


def gather(q,preview,pins):
    def from_table(stage,filename):
        return source((OUT/'smoke'/stage if preview else CAT)/filename,pins)
    target=next(r for r in source(CAT/'census.csv.gz',pins) if r['source_id']==SID)
    assert target['tic_id']==TIC and q['source_id']==SID
    dynamics.FOLDER=direct_orbits.product(target,'epoch_astrometry',False,pins)
    rv.FOLDER=direct_orbits.product(target,'epoch_rv',False,pins)
    al=dynamics.astrometric_epochs(SID)
    *velocity,use=rv.read_velocity(SID)
    velocities={'valid':velocity,'strict':[a[use] for a in velocity]}
    assert len(al[0])==73 and len(velocity[0])==29 and use.sum()==26
    planned={}
    pivot=float(q['center_btjd'])
    for row in from_table('lead_windows','lead_alternatives.csv'):
        if row['label_cycle']!='60':
            continue
        p,c=map(float,(row['period_days'],row['t0_btjd']))
        planned[row['clock']]=(p,c+round((pivot-c)/p)*p)
    assert len(planned)==26
    impact={'lens':.5}
    omit={}
    for r in from_table('lead_grid','lead_grid_choices.csv.gz'):
        if r['method']=='union' and r['sign']=='1':
            name='dense' if r['held']=='all' else 'omit_'+r['test_id'].split('.')[-1]
            impact[name]=float(r['impact'])
            assert r['model']=='wd'
            np.testing.assert_allclose(planned[name],list(map(float,(r['period_days'],r['center_btjd']))),
                                       atol=1.e-8,rtol=0.)
            if name!='dense':
                omit[name]=set(map(int,r['held'].split()))
    assert set(impact)==set(CORE)
    row=next(r for r in from_table('lens_search','lens_fits.csv.gz')
         if r['source_id']==SID and r['sign']=='1' and r['rule']=='repeat')
    assert float(row['impact'])==impact['lens'] and row['model']=='wd'
    clocks={'free':None,'openorbit':(float(q['catalog_period']),float(q['initial_tc']))}
    for label in ['center_gaia','bls','shared','rank',*CORE,'dense_dip']:
        clocks[label]=planned[label]
    e,w=float(q['eccentricity']),float(q['omega_rad'])
    seed=np.array([float(q['period_days']),pivot,e*cos(w),e*sin(w),0.,float(q['signed_k']),
                   atan2(float(q['east_coeff']),float(q['north_coeff']))])
    return al,velocities,seed,clocks,impact,omit


def projected(c,h):
    chol,_=lc.precision(c.t,c.tau,c.ratio)
    return lc.apply(chol,c.ratio,h)-c.a@(c.inv@(c.a.T@h))


def photo(orbit,model,curves,take,opt,calibration,check):
    rec=[]
    for sector,curve in curves.items():
        if sector not in take:
            continue
        n=round((np.median(curve.t)-model['center_btjd'])/orbit.p)
        t=model['center_btjd']+n*orbit.p
        mu=sqrt(1.-model['b']**2)
        width=model['width']
        small=np.abs(curve.t-t)<.75
        dt=curve.t[small]-t
        value,peak=binary.exposure(orbit,dt,curve.cad,opt['u'],opt['inflate'])
        assert peak>0.
        entry=dict(model_id=model['model_id'],sector=sector,cycle=n,btjd=t,
                   cad=curve.cad,peak_ppm=peak,n=int(small.sum()))
        if check:
            again,b=binary.exposure(orbit,dt,curve.cad,opt['u'],opt['inflate'],24,20)
            entry['integration_check']=max(abs(b-peak),np.max(abs(again-value),initial=0.))
        coverage,ok=lc.parts(curve,[t],width,mu)[0,2:]
        entry.update(coverage=coverage,status='measured' if ok else 'gap')
        rec.append(entry)
        if not ok:
            continue
        h=np.zeros(len(curve.t))
        h[small]=value/peak
        v=projected(curve,h)
        norm=h@v
        assert norm>0.
        amp=h@curve.v/norm
        se=curve.white/sqrt(norm)
        # Calibrate with a chord having the measured duration and
        # closest approach, with the same amplitude convention.
        key=sector,round(width,8),round(mu,8)
        if key not in calibration:
            grid=lc.map_times(curve,sector,width,mu,orbit.p)
            calibration[key]=(grid.scatter,grid.bias)
        scatter,bias=calibration[key]
        height=amp-se*bias
        error=se*scatter
        gain=(height*peak-.5*peak**2)/error**2
        entry.update(raw=amp,formal=se,scatter=scatter,bias=bias,ppm=height,error=error,
                     z=height/error,gain=gain,scale=height/peak,sigma=error/peak)
    return rec


def combine(rows):
    samples=[v for v in rows if v['status']=='measured']
    if not samples:
        return dict(measured=0)
    h,se,ref,raw,form=np.array([[v[k] for k in ('ppm','error','peak_ppm','raw','formal')]
                                for v in samples]).T
    y,w=h/ref,(ref/se)**2
    fit=np.average(y,weights=w)
    err=1./sqrt(w.sum())
    best=np.argmax(h/se)
    keep=np.arange(len(w))!=best
    m=np.average(h,weights=se**-2)
    return dict(measured=len(samples),positive=int((h>0.).sum()),ppm=m,error=1./np.linalg.norm(1./se),
                expected=np.average(ref,weights=se**-2),ratio=fit,ratio_err=err,z=fit/err,
                drop=np.sum((w*y)[keep])/sqrt(w[keep].sum()) if keep.any() else None,
                strongest=samples[best]['sector'],chi2_scale=w@((y-fit)**2),chi2_fixed=w@((y-1.)**2),
                raw_z=np.sum((ref/form)*(raw/form))/np.linalg.norm(ref/form),
                improvement=sum(2.*v['gain'] for v in samples))


def alternatives(mask,label):
    yield 'free_i',None,BASE
    if label in CORE:
        yield 'chord',1.,BASE
    if label in COMPARE and mask=='valid':
        for name,opt in VARIANTS.items():
            yield name,1.,dict(BASE,**opt)


def run(preview,smoke,light):
    assert smoke or not (light or preview)
    pins={}
    q,curves,parts,_=lead_grid.setup(preview,pins)
    al,velocities,start,clocks,impact,omit=gather(q,preview,pins)
    assert list(omit.values())==parts and len(curves)==12
    mass,radius,bias=[float(q[k]) for k in ('primary_mass_msun','primary_radius_rsun','parallax_bias')]
    root=(OUT/'smoke' if smoke else OUT)/'lead_dynamics'
    root.mkdir(exist_ok=True,parents=True)
    fits=[]
    events=[]
    calibration={}
    references={}
    masks={}
    for mask,vel in velocities.items():
        for label,clock in clocks.items():
            for name,height,opt in alternatives(mask,label):
                if light and (name not in ('chord','free_i') or label not in ('free','lens','dense')):
                    continue
                study=mask+'.'+label+'.'+name
                problem=binary.Fit(al,vel,bias,mass*opt['mass'],radius*opt['radius'])
                nuisance=(mask,opt['mass'],opt['radius'])
                if nuisance not in references:
                    references[nuisance]=problem.solve(start)
                seed,ref=references[nuisance]
                if clock is None:
                    z,raw=seed,ref
                elif height is None:
                    z,raw=problem.solve(seed,clock)
                else:
                    side=impact[label]
                    tries=[problem.solve(seed,clock,value) for value in sorted({-side,side})]
                    z,raw=min(tries,key=lambda a:a[1]['chi2'])
                delta=raw['chi2']-ref['chi2']
                assert delta>=-1.e-6
                model=dict(model_id=study,source_id=SID,tic_id=TIC,velocity=mask,clock=label,
                           prescription=name,fixed_b=impact[label] if height is not None else None,
                           u=opt['u'],wd_ratio=opt['inflate'],**raw,reference=ref['chi2'],delta=delta)
                visit=[]
                if model['b']<1.:
                    verify=mask=='valid' and label in COMPARE and name=='chord'
                    visit=photo(problem.unpack(z),model,curves,omit.get(label,set(curves)),opt,calibration,verify)
                    events.extend(visit)
                model.update(combine(visit))
                if label in omit:
                    masks.setdefault((mask,name),[]).extend(visit)
                if model['measured']:
                    model['improvement_less_orbit']=model['improvement']-delta
                fits.append(model)
                print(study,*[round(model[k],4) if k in model else None
                              for k in ('delta','b','expected','ppm','error','z','drop')],flush=True)
    held=[]
    for (mask,name),visits in masks.items():
        assert {v['sector'] for v in visits}==set(curves) and len(visits)==len(curves)
        held.append(dict(velocity=mask,prescription=name,**combine(visits)))
    files={}
    for file,records in [('lead_orbits',fits),('lead_orbit_visits',events),('lead_orbit_held',held)]:
        path=(root if smoke else CAT)/(file+'.csv')
        write(path,clean(records or [dict(deferred=True)]))
        files[path.name]=sha(path)
    peak=max(v['integration_check'] for v in events if 'integration_check' in v)
    assert peak<.04,peak
    stats=dict(sectors=len(curves),al=len(al[0]),rv=len(velocities['valid'][0]),
               strict=len(velocities['strict'][0]),models=len(fits),visits=len(events),
               measured=sum(v['status']=='measured' for v in events),holds=len(held),
               max_ppm_error=peak)
    dump(root/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--light',action='store_true')
    run(**vars(parser.parse_args()))

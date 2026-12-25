"""TIC 47641816: can the 24-day TESS feature arise from eccentric tides?

Frozen Gaia DR4 SB1 and Gaia AL+RV clocks, and one sensitivity test
permitting a periastron-time shift. K95+ equilibrium tide shape as in
https://doi.org/10.3847/1538-4357/ae0e63, Eq. 1. Treat amplitude as a
free nonnegative parameter. Exclude a complete sector to set it and the
shift, then remove the same continuum and detector basis on both sides
of every comparison. Compare with the selected positive periodic pulse,
which already used the tested sectors for its timing. Also allow a
separate nonnegative pulse on top of the AL+RV tide. This is a test
of predictive shape and not a binary light-curve solution.
"""
import argparse
from collections import defaultdict
from types import SimpleNamespace
import gzip
import json

import numpy as np
from scripts.pixels.tic52869343 import mad,pulse
from scripts.search.selection3_review import clean
from . import ROOT,OUT,CAT,sha,load,dump
from . import scene_fit as scene,differential,lia_search as lia,dynamics as dyn,rv
from .catalog import write
from .census import source
from .epoch_checks import pin

SID='2940592755558901376'
SB1=ROOT/'data/raw/compact20261207_parameters_nss_two_body_orbit_0133.csv'
FITS=OUT/'alternative_orbits/fits'/(SID+'_coherent.json.gz')
SHIFTS=np.arange(-120,121)/100.


def geometry(times,theta,inc):
    p,k,e,w,tp,gamma=theta
    mean=2.*np.pi*rv.wrap(times-tp,p)/p
    E=mean.copy()
    for j in range(12):
        E-=(E-e*np.sin(E)-mean)/(1-e*np.cos(E))
    assert np.max(np.abs(E-e*np.sin(E)-mean))<1.e-10
    r=1-e*np.cos(E)
    sinv=np.sqrt(1-e*e)*np.sin(E)/r
    cosv=(np.cos(E)-e)/r
    u=sinv*np.cos(w)+cosv*np.sin(w)
    return (1-3*(np.sin(np.radians(inc))*u)**2)/r**3


def orbits(star,pins):
    receipt=SB1.with_suffix('.request.json')
    pin(pins,receipt)
    info=load(receipt)
    pin(pins,SB1,info['sha256'])
    assert info['complete'] and 'gaiadr4.nss_two_body_orbit' in info['query'].lower()
    row,=[r for r in source(SB1,pins) if r['source_id']==SID and r['solution_type']=='SB1']
    p,e,w,tp,k=lia.elements(row)
    gamma=float(row['center_of_mass_velocity'])
    pin(pins,FITS)
    with gzip.open(FITS,'rt') as f:
        fit=json.load(f)
    assert fit['source_id']==SID
    model=fit['joint']['valid']['fits']['free']
    items=[('sb1',[p,k,e,w,tp,gamma],float(star['inclination_deg'])),
           ('joint',model['theta'],float(model['i_deg']))]
    elements={}
    table=[]
    for key,theta,i in items:
        elements[key]=(theta,i)
        p,k,e,w,tp,gamma=theta
        epoch=tp+rv.fore(p,e,w)
        if key=='joint':
            assert abs(rv.wrap(epoch-model['t0_btjd'],p))<1.e-7
        for angle in (i,90.):
            extra=dyn.scales(star,theta,np.cos(np.radians(angle)))
            table.append(dict(orbit=key,period_days=p,K=k,e=e,omega_deg=np.degrees(w),tp=tp,
                              gamma=gamma,conjunction=epoch,i_deg=angle,**extra))
    return elements,table


def bins(a,x,level,c,half):
    index=np.floor((a.times-c)*48.+.5)
    use=np.flatnonzero(abs(a.times-c)<half)
    if not len(use):
        return
    indices=np.split(use,1+np.flatnonzero(np.diff(index[use])))
    selected=[v for v in indices if len(v)>=max(1.,.55/48./a.cad)]
    if len(selected)<max(25,half*24):
        return
    t=np.array([a.times[v].mean() for v in selected])
    y=np.array([x.flux[v].mean()*1.e6/level for v in selected])
    pc=np.array([x.components[v].mean(axis=0) for v in selected])
    return t,y,pc


def visit(orbit,a,x,c,w,level,info,half,npc):
    test=bins(a,x,level,c,half)
    if test is None:
        return
    t,y,pc=test
    d=t-c
    design=np.column_stack([np.vander(d/half,3,increasing=True),pc[:,:npc]])
    u,s,_=np.linalg.svd(design/np.maximum(1.e-12,np.linalg.norm(design,axis=0)),full_matrices=False)
    q=u[:,s>s[0]*1.e-9]
    def project(a):
        return a-q@(q.T@a)
    raw=project(y)
    noise=mad(np.diff(raw))/np.sqrt(2.)
    assert noise>0
    direct=pulse(d,w,1./48.)
    models={'periodic':direct[:,None]}
    for role,(theta,inc) in orbit.items():
        models[role]=geometry(t,theta,inc)[:,None]
        models[role+'_time']=geometry(t[:,None]-SHIFTS,theta,inc)
    projected={key:project(m) for key,m in models.items()}
    meta=dict(info,half_days=half,pc=npc,bins=len(t),before=sum(d<-w/2.),after=sum(d>w/2.),
              pulse_support=sum(direct>.02),sigma_30min=noise,rms=np.sqrt(np.mean(raw**2)))
    for label,(theta,_) in orbit.items():
        p,k,e,omega,tp,gamma=theta
        meta[label+'_from_conj']=rv.wrap(c-tp-rv.fore(p,e,omega),p)
        meta[label+'_from_peri']=rv.wrap(c-tp,p)
    return SimpleNamespace(t=t,y=y,q=q,raw=raw,project=project,meta=meta,models=models,templates=projected,
                           weight=1./noise**2,sector=info['sector'])


def train(data,key,combined=False):
    yx=sum(a.weight*(a.raw@a.templates[key]) for a in data)
    xx=sum(a.weight*np.sum(a.templates[key]**2,axis=0) for a in data)
    assert (xx>0.).all()
    coefficient=np.maximum(yx/xx,0.)
    improve=coefficient*yx
    extra=np.zeros(len(xx))
    if combined:
        # Nonnegative least squares with two columns. Test both
        # boundaries and the interior for each possible tide phase.
        xh=sum(a.weight*(a.templates['periodic'][:,0]@a.templates[key]) for a in data)
        hh=sum(a.weight*(a.templates['periodic'][:,0]@a.templates['periodic'][:,0]) for a in data)
        yh=sum(a.weight*(a.templates['periodic'][:,0]@a.raw) for a in data)
        pure=max(yh/hh,0.)
        boundary=pure*yh>improve
        extra[boundary]=pure
        coefficient[boundary]=0.
        improve[boundary]=pure*yh
        det=xx*hh-xh*xh
        assert np.all(det>1.e-9*xx*hh)
        tide=(yx*hh-yh*xh)/det
        pulse_scale=(yh*xx-yx*xh)/det
        better=(tide>0.)&(pulse_scale>0.)&(tide*yx+pulse_scale*yh>improve)
        coefficient[better]=tide[better]
        extra[better]=pulse_scale[better]
        improve[better]=(tide*yx+pulse_scale*yh)[better]
    i=int(np.argmax(improve))
    shift=SHIFTS[i] if len(xx)>1 else 0.
    return i,float(coefficient[i]),float(shift),float(improve[i]),float(extra[i])


def held(data,key,omit):
    keep=[a for a in data if a.sector!=omit]
    test=[a for a in data if omit==-1 or a.sector==omit]
    assert keep and test
    role=key.removesuffix('_both')
    j,k,shift,gain,extra=train(keep,role,role!=key)
    traces=[]
    obs=[]
    for a in test:
        h=a.templates['periodic'][:,0]
        shape=a.models[role][:,j]*k+extra*a.models['periodic'][:,0]
        predicted=a.templates[role][:,j]*k+extra*h
        error=a.raw-predicted
        assert np.allclose(error,a.project(a.y-shape))
        def at_pulse(v):
            return v@h/(h@h) if h@h>.1 else None
        change=a.weight*(a.raw@a.raw-error@error)
        row=dict(a.meta,model=key,holdout=omit,scale_ppm=k,additional_ppm=extra,shift_days=shift,training_gain=gain,
                 gain=change,weighted_ss=a.weight*(a.raw@a.raw),final_rms=np.sqrt(np.mean(error**2)),
                 apparent_ppm=at_pulse(a.raw),after_ppm=at_pulse(error),information=a.weight*(h@h))
        obs.append(row)
        if key=='joint_time' and omit!=-1 and a.meta['pc']==4 and a.meta['half_days']==4.:
            for t,raw,hb,fit,res in zip(a.t,a.raw,shape,predicted,error,strict=True):
                traces.append(dict(sector=omit,cycle=a.meta['cycle'],center_btjd=a.meta['center_btjd'],
                               btjd=t,dt=t-a.meta['center_btjd'],projected_ppm=raw,tide=hb,projected_tide=fit,
                               residual_ppm=res,scene_ppm=res+hb))
    if omit==-1:
        assert np.isclose(gain,sum(q['gain'] for q in obs),rtol=1.e-8,atol=1.e-5)
    return obs,traces


def summary(rows):
    first=rows[0]
    info={k:first[k] for k in ('half_days','pc','model')}
    info['set']='all' if first['holdout']==-1 else 'by_sector'
    info['visits']=len(rows)
    info['sectors']=len({r['sector'] for r in rows})
    gain=sum(r['gain'] for r in rows)
    denom=sum(r['weighted_ss'] for r in rows)
    valid=[r for r in rows if r['after_ppm'] is not None]
    w=[r['information'] for r in valid]
    for name in ('apparent_ppm','after_ppm'):
        info[name]=np.average([r[name] for r in valid],weights=w)
    return dict(info,extra_median=np.median([r['additional_ppm'] for r in rows]),
                scale_median=np.median([r['scale_ppm'] for r in rows]),
                shift_median=np.median([r['shift_days'] for r in rows]),
                lower_shift=min(r['shift_days'] for r in rows),upper_shift=max(r['shift_days'] for r in rows),
                improved=sum(r['gain']>0 for r in rows),gain=gain,weighted_ss=denom,fraction=gain/denom)


def select(pins):
    star,=[r for r in source(CAT/'census.csv.gz',pins) if r['source_id']==SID]
    level,=[float(v['nominal_eps']) for v in source(CAT/'detector_series.csv.gz',pins) if v['source_id']==SID]
    ep,=[r for r in source(CAT/'direct_clocks.csv',pins) if r['source_id']==SID and r['kind']=='periodic']
    w=float(ep['duration_days'])
    stamps={int(q['sector']):q for q in source(CAT/'detector_sectors.csv.gz',pins) if q['source_id']==SID}
    visits=[q for q in source(CAT/'direct_opportunities.csv.gz',pins) if q['test_id']==ep['test_id']]
    tables=scene.fields.read(star,pins)
    assert len(visits)==5
    for v in visits:
        s=int(v['sector'])
        if s in stamps:
            path=stamps[s]
        else:
            assert s==87
            file=OUT/'alternative/imaging'/SID/'s0087.json'
            pin(pins,file)
            info=load(file)
            assert info['source_id']==SID and info['sector']==s
            path=dict(sector=s,file=info['path'],raw_sha256=info['sha256'])
        pin(pins,ROOT/path['file'],path['raw_sha256'])
        a=differential.detector(star,path,pins)
        design=scene.design(a,tables,'bright')[0]
        x=scene.fit(a,design)[0]
        entry=dict(tic_id=v['tic_id'],source_id=SID,sector=s,cycle=int(v['cycle']),center_btjd=float(v['center_btjd']),
                   prfs=design.shape[1],duration_days=w,period_days=float(v['period_days']))
        yield a,x,entry,star,level


def run(smoke):
    dest=(OUT/'smoke' if smoke else OUT)/'tidal'
    dest.mkdir(exist_ok=True,parents=True)
    table=dest if smoke else CAT
    pins={}
    jobs=list(select(pins))
    hypotheses,orbits_out=orbits(jobs[0][3],pins)
    raw=[]
    traces=[]
    groups=defaultdict(list)
    for half in [4.,3.,5.]:
        for npc in [0,4,8]:
            usable=[]
            for a,x,meta,star,signal in jobs:
                q=visit(hypotheses,a,x,meta['center_btjd'],meta['duration_days'],signal,meta,half,npc)
                if q:
                    usable.append(q)
            sectors=sorted(set(a.sector for a in usable))
            for key in [*usable[0].templates,'joint_both','joint_time_both']:
                for omit in [-1]+sectors:
                    out,curves=held(usable,key,omit)
                    raw.extend(out)
                    traces.extend(curves)
                    groups[half,npc,key,omit==-1].extend(out)
    totals=[summary(group) for group in groups.values()]
    files={}
    for suffix,rows in [('orbits.csv',orbits_out),('summary.csv',totals),('visits.csv',raw),('profiles.csv.gz',traces)]:
        path=table/('tidal_'+suffix)
        write(path,clean(rows))
        files[path.name]=sha(path)
    counts=dict(source_id=SID,opportunities=len(jobs),sectors=len({v['sector'] for v in traces}),
                summary=len(totals),visits=len(raw),profiles=len(traces))
    print(counts,flush=True)
    dump(dest/'checks.json',dict(summary=counts,files=files,inputs=pins))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

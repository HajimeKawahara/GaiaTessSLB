"""Test the 181-day TIC 382302753 signal on explicitly transiting chords.

Hold the period and conjunctions of the direct stack fixed throughout.
Take e, omega and tp from the conditional central AL fit. For a grid of
chords refit the linear astrometry on both sides of i=90 deg. Derive
conditional dark masses from the photocentre. Ignore companion light.
Approximate the pulse as a small lens with linear limb darkening and a
constant sky speed, retaining the actual exposure durations.

This describes a candidate selected with these same TESS data. It is
not a joint posterior, a new period search or a global significance test.
"""
import argparse
import gzip
import json
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from astropy.time import Time
from scipy.optimize import brentq
from scripts.pixels.tic52869343 import catalog_positions,mad
from scripts.search.selection3_review import clean
from . import ROOT,CAT,OUT,dump,sha,dynamics as dyn,rv,repeat_images
from . import scene_fit as scene,direct_orbits,prf,differential
from .catalog import write
from .census import source
from .epoch_checks import pin

SID='4766375351563534336'
KEY='direct_'+SID+'_stack_all'
U=.6
HALVES=(1.3,2.5)
MODELS=('solo','bright','close')
METHODS=('native','pc4','pc8')


def chord(t,center,width,cadence,mu):
    """Boxcar integration of (1-u)+u*mu*sqrt(1-x^2), unit mid-height."""
    assert 0<mu<=1 and width>0 and cadence>0
    def integ(q):
        x=np.clip(q,-1.,1.)
        return (1.-U)*x+.5*U*mu*(x*np.sqrt(1.-x*x)+np.arcsin(x))
    z=2*(t-center)/width
    h=cadence/width
    return (integ(z+h)-integ(z-h))/(2*h*(1-U+U*mu))


def window(t,center,cadence,width,half,mu):
    a,b=np.searchsorted(t,[center-half,center+half])
    sl=slice(a,b)
    d=t[sl]-center
    if min(np.count_nonzero(d*sign>width/2) for sign in (-1,1))<max(6,.20/cadence):
        return
    h=chord(d,0.,width,cadence,mu)
    area=width*(1-U+U*mu*np.pi*.25)/(1-U+U*mu)
    coverage=h.sum()*cadence/area
    if coverage<.85 or coverage>1.15 or np.sum(h>.02)<2:
        return
    base=np.vander(d/half,3,increasing=True)
    r=h-base@np.linalg.lstsq(base,h,rcond=None)[0]
    if r@r<.20:
        return
    return SimpleNamespace(sl=sl,dt=d,h=h,w=r/(r@r),base=base,coverage=coverage)


def orbit_grid(star,al,fixed,selected_width,free_chi):
    p,e,w,tp=(fixed[k] for k in ('p','e','omega','tp'))
    t,y,err,base,_=al
    m1=float(star['primary_mass_msun'])
    radius=float(star['primary_radius_rsun'])
    for i,mu in enumerate([selected_width/fixed['scales']['central_width_days']]+[q/10. for q in range(1,11)]):
        b=np.sqrt(max(0.,1-mu**2))
        for side in (-1,1):
            los=fixed['scales']['separation_au']
            for _ in range(8):
                ci=side*b*radius*dyn.RSUN_AU/los
                X=dyn.apparent(t,base,p,e,w,tp,ci)
                a=np.linalg.lstsq(X/err[:,None],y/err,rcond=None)[0]
                chi=np.sum(((X@a-y)/err)**2)
                ax=np.hypot(*a[-2:])
                f=(ax/a[4])**3/(p/365.25)**2
                m2=brentq(lambda m:m**3/(m1+m)**2-f,.001,100)
                K=(f*(1-ci**2)**1.5/(1.036149e-7*p*(1-e**2)**1.5))**(1/3)
                physics=dyn.scales(star,[p,K,e,w,tp,0.],ci)
                los=physics['separation_au']
            assert np.isclose(physics['b'],b) and np.isclose(m2,physics['companion_mass_msun'])
            if i==10:
                assert abs(chi-fixed['chi2'])<1.e-4
            yield dict(index=i,model=('width' if not i else 'central' if i==10 else 'grid'),
                       mu=mu,side=side,i_deg=np.degrees(np.arccos(ci)),period_days=p,e=e,omega=w,tp=tp,
                       chi2=chi,delta=chi-free_chi,axis_mas=ax,px=a[4],K=K,**physics)


def velocities(obs,model):
    t,y,err,ok=obs
    assert len(t)==6 and ok.all()
    p,e,w,tp,K=(model[k] for k in ('period_days','e','omega','tp','K'))
    curve=rv.rv([p,1.,e,w,tp,0.],t)
    detail=[]
    tests=[]
    for omit in [-1]+list(range(len(t))):
        use=np.arange(len(t))!=omit
        u,v,s=curve[use],y[use],err[use]
        def fit(k):
            gamma=np.average(v-k*u,weights=1/s**2)
            return gamma,np.sum(((v-k*u-gamma)/s)**2)
        mat=np.column_stack((u,np.ones(len(u))))/s[:,None]
        a,b=np.linalg.lstsq(mat,v/s,rcond=None)[0]
        sigma=np.sqrt(np.linalg.inv(mat.T@mat)[0,0])
        g,dark=fit(K)
        chi=fit(a)[1]
        assert np.isclose(dark-chi,((a-K)/sigma)**2)
        tests.append(dict(omit=omit,n=len(v),K_dark=K,K_free=a,K_error=sigma,
                          gamma=b,gamma_dark=g,chi_free=chi,chi_flat=fit(0.)[1],chi_dark=dark,chi_reversed=fit(-K)[1]))
        if omit==-1:
            for j in range(len(t)):
                detail.append(dict(index=j,t_btjd=t[j],rv_kms=y[j],sigma=err[j],phase=(t[j]-tp)/p%1.,
                                   unit=curve[j],predicted=K*curve[j]+g,fitted=a*curve[j]+b))
    return tests,detail


def reference(a,when,p,w,h,mu):
    tests=[]
    for tau in np.arange(a.times[0],a.times[-1],max(.07,2*a.cad,np.ptp(a.times)/165)):
        if abs(prf.offset(tau,when,p/2))<h+max(.6,w/2):
            continue
        m=window(a.times,tau,a.cad,w,h,mu)
        if m is not None:
            tests.append(m)
    return tests


def sample(model,a,m,controls,level):
    r=repeat_images.regression(m,a.flux,a.components)
    if r is None:
        return
    samples=[repeat_images.regression(v,a.flux,a.components) for v in controls]
    scores=np.array([q[:,0]*q[:,1] for q in samples if q is not None])
    if len(scores)<20:
        return
    for j,method in enumerate(METHODS):
        y,k=r[j]
        ref=scores[:,j]
        ppm=(y-np.median(ref)/k)*1.e6/level
        err=mad(ref)*1.e6/(k*level)
        assert err>0
        yield dict(model=model,method=method,ppm=ppm,error=err,snr=ppm/err,
                   controls=len(ref),at_least=int(np.sum(ref>=y*k)),support=m.coverage,relative_info=(k/r[0,1])**2)


def light_curve(m,x,epoch,level,info):
    """Keep baseline-subtracted, non-folded target data for the two illustrative chords."""
    matrix=np.column_stack((m.h,m.base,x.components[m.sl,:4]))
    fit=np.linalg.lstsq(matrix,x.flux[m.sl],rcond=1.e-10)[0]
    model=matrix[:,1:]@fit[1:]
    residual=(x.flux[m.sl]-model)*1.e6/level
    pred=info['expected']*m.h
    for t,y,prediction in zip(m.dt,residual,pred,strict=True):
        yield dict(info,dt=t,btjd=t+epoch,ppm=y,expected_ppm=prediction)


def field_test(a,field,m,ctrl,level,s,n,pivots):
    """Location check independent of the time components. No sky trials correction."""
    if m is None or len(ctrl)<20:
        return []
    year=Time(2457000.,np.median(a.times),format='jd',scale='tdb').tcb.jyear
    places=catalog_positions(field,year,a.wcs)
    ids={q['source_id']:p for q,p in zip(field,places,strict=True)}
    near='4766375351562366976'
    sky=np.arange(-36.,37.,2.)
    trial=np.array(np.meshgrid(sky,sky)).reshape(2,-1).T
    targets=[('target',places[0]),('neighbor',ids[near]),('bright',ids['4766375351563536000'])]
    grid=[('grid',xy) for xy in places[0]+trial@np.linalg.inv(a.sky).T]
    tests=targets+grid
    positions=np.array([v for _,v in tests])
    sep=(positions-places[0])@a.sky.T
    profiles=np.array([a.profile(v) for v in positions])
    z=profiles@a.proj.T
    norm=np.sum(z*z,axis=1)
    valid=norm>np.max(norm)*1.e-5
    def flux(r):
        return r.w@(a.pixels[r.sl]-a.ref)*np.linalg.norm(r.h-r.base@np.linalg.lstsq(r.base,r.h,rcond=None)[0])
    observed=m.w@(a.pixels[m.sl]-a.ref)
    comparison=np.array([flux(r) for r in ctrl])*np.linalg.norm(m.w)
    op=(z@a.proj)/np.maximum(1.e-30,norm[:,None])
    y=op@observed
    nb=comparison@op.T
    bias=np.median(nb,axis=0)
    sigma=1.4826*np.median(abs(nb-bias),axis=0)
    assert np.isclose(norm[0],norm[3+len(grid)//2],rtol=1.e-6)
    for j,((label,pos),delta) in enumerate(zip(tests,sep,strict=True)):
        if valid[j] and sigma[j]>0:
            pivots.append(dict(sector=s,cycle=n,index=j,origin=label,east=delta[0],north=delta[1],
                               ppm=1.e6*(y[j]-bias[j])/level,error=1.e6*sigma[j]/level,snr=(y[j]-bias[j])/sigma[j]))


def pool(rows):
    v=np.array([r['ppm'] for r in rows])
    s=np.array([r['error'] for r in rows])
    w=1./s**2
    good=np.arange(len(v))!=np.argmax(v/s)
    a=np.average(v,weights=w)
    e=w.sum()**-.5
    return dict(n=len(v),positive=np.sum(v>0),ppm=a,error=e,snr=a/e,
                other=np.sum((v*w)[good])/np.sqrt(np.sum(w[good])) if len(v)>1 else None,
                chi2=np.sum(((v-a)/s)**2))


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'chord_test'
    dest.mkdir(exist_ok=True,parents=True)
    place=dest if smoke else CAT
    pins={}
    meta,=[q for q in source(CAT/'census.csv.gz',pins) if q['source_id']==SID]
    level,=[float(v['nominal_eps']) for v in source(CAT/'detector_series.csv.gz',pins) if v['source_id']==SID]
    stamp={int(r['sector']):r for r in source(CAT/'detector_sectors.csv.gz',pins) if r['source_id']==SID}
    timing,=[q for q in source(CAT/'direct_clocks.csv',pins) if q['test_id']==KEY]
    p,c,w=[float(timing[k]) for k in ('period_days','center_btjd','duration_days')]
    opportunities=[r for r in source(CAT/'direct_opportunities.csv.gz',pins) if r['test_id']==KEY]
    orbit=(OUT/'smoke' if preview else OUT)/'direct_orbits/fits'/(KEY+'.json.gz')
    pin(pins,orbit)
    with gzip.open(orbit,'rt') as f:
        fit=json.load(f)
    assert fit['source_id']==SID and fit['test_id']==KEY
    fixed=fit['fixed_clock']['central']
    assert fixed['p']==p and abs(prf.offset(fixed['c'],c,p))<1.e-7
    dyn.FOLDER=direct_orbits.product(meta,'epoch_astrometry',preview,pins)
    rv.FOLDER=direct_orbits.product(meta,'epoch_rv',preview,pins)
    al=dyn.astrometric_epochs(SID)
    grid=list(orbit_grid(meta,al,fixed,w,fit['gaia']['fits']['free']['chi2']))
    chosen={j:min([q for q in grid if q['index']==j],key=lambda r:r['chi2']) for j in range(11)}
    velocities_fit,vel_data=velocities(rv.read_velocity(SID),chosen[0])
    field=scene.fields.read(meta,pins)
    data,miss,pivots,curves=[],[],[],[]
    for v in opportunities:
        s,n,t=int(v['sector']),int(v['cycle']),float(v['center_btjd'])
        raw=stamp[s]
        pin(pins,ROOT/raw['file'],raw['raw_sha256'])
        assert abs(t-c-n*p)<1.e-7
        a=differential.detector(meta,raw,pins)
        measurements={mode:scene.fit(a,scene.design(a,field,mode)[0])[0] for mode in MODELS}
        for j,q in chosen.items():
            width,mu,expected=q['duration_days'],q['mu'],q['crossing_wd_peak_ppm']
            for h in HALVES:
                info=dict(sector=s,cycle=n,index=j,half=h,btjd=t,width=width,expected=expected,mu=mu)
                m=window(a.times,t,a.cad,width,h,mu)
                if m is None:
                    miss.append(info)
                    continue
                controls=reference(a,t,p,width,h,mu)
                for name,x in measurements.items():
                    measured=list(sample(name,x,m,controls,level))
                    assert len(measured)==3
                    for r in measured:
                        data.append(dict(info,**r))
                    if name=='bright' and j in (0,10) and h==HALVES[1]:
                        curves.extend(light_curve(m,x,t,level,info))
                if j==0 and h==HALVES[0]:
                    field_test(a,field,m,controls,level,s,n,pivots)
        print('Sector',s,'cycle',n,'measurements',len(data),'gaps',len(miss),flush=True)
    grouped=defaultdict(list)
    for q in data:
        grouped[q['index'],q['model'],q['method'],q['half']].append(q)
    summaries=[]
    for (j,mode,method,half),r in grouped.items():
        a=chosen[j]
        stats=pool(r)
        predicted=a['crossing_wd_peak_ppm']
        summaries.append(dict(index=j,model=mode,method=method,half=half,width=a['duration_days'],
                            mu=a['mu'],b=a['b'],expected=predicted,**stats,
                            residual=(stats['ppm']-predicted)/stats['error']))
    positions=[]
    by_index=defaultdict(list)
    for v in pivots:
        by_index[v['index']].append(v)
    for j,r in by_index.items():
        positions.append(dict(index=j,origin=r[0]['origin'],east=np.mean([v['east'] for v in r]),
                              north=np.mean([v['north'] for v in r]),**pool(r)))
    files={}
    for suffix,values in [('orbits.csv',grid),('velocity_fits.csv',velocities_fit),('velocities.csv',vel_data),
                          ('summary.csv',summaries),('visits.csv.gz',data),('profiles.csv.gz',curves),
                          ('missing.csv',miss),('positions.csv.gz',pivots),('map.csv',positions)]:
        out=place/('chord_'+suffix)
        write(out,clean(values))
        files[out.name]=sha(out)
    stats=dict(source_id=SID,opportunities=len(opportunities),spectra=len(vel_data),transits=len(al[0]),
               chords=len(chosen),tests=len(summaries),gaps=len(miss),observations=len(data),pixels=len(positions))
    assert len(data)+9*len(miss)==len(chosen)*len(HALVES)*len(opportunities)*9
    print(stats,flush=True)
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

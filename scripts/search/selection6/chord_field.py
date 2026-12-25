"""Fit 13x13 TESS images at the frozen 181-day TIC 382302753 ephemeris.

Use a local reference fit and per-sector mission PRF gradients. The
same photons appear in the smaller cutouts. A larger detector area,
two sky models and a close-neighbor fit are sensitivity checks. They
are not additional independent data or a false alarm calibration.
"""
import argparse
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.time import Time
from scipy.optimize import least_squares,nnls

from scripts.pixels.tic52869343 import catalog_positions,mad
from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,sha,dump,load
from . import chord_frames as frames,chord_test as chord,scene_fit as scene
from . import differential,repeat_images as repeat
from .catalog import write
from .census import source
from .epoch_checks import pin


def detector(star,stamp,pins):
    s=int(stamp['sector'])
    record=frames.AREA/f's{s:04d}.json'
    pin(pins,record)
    q=load(record)
    assert q['source_id']==star['source_id'] and s==q['sector']
    assert frames.query(star,s)==q['requested']
    p=ROOT/q['path']
    previous=ROOT/stamp['file']
    pin(pins,p,q['sha256'])
    pin(pins,previous,stamp['raw_sha256'])
    with fits.open(p) as new,fits.open(previous) as old:
        a,b=old[1],new[1]
        assert all(a.header[k]==b.header[k] for k in ['CAMERA','CCD','SECTOR','TIMEDEL','TIMESYS'])
        for k in ['TIME','TIMECORR','QUALITY']:
            assert np.array_equal(a.data[k],b.data[k],equal_nan=True)
        for k in ('1CRV4P','2CRV4P'):
            assert a.header[k]-b.header[k]==3
        assert np.array_equal(a.data['FLUX'],b.data['FLUX'][:,3:-3,3:-3],equal_nan=True)
    raw=dict(sector=s,file=q['path'],raw_sha256=q['sha256'])
    a=differential.detector(star,raw,pins)
    assert a.shape==(13,13)
    assert len(a.times)==int(stamp['frames'])
    return a


def coordinates(a):
    y,x=np.indices(a.shape,dtype=float).reshape(2,-1)
    return x-a.center[0],y-a.center[1]


def sky(a,n):
    x,y=coordinates(a)
    basis=[np.ones_like(x),x,y,x*x,x*y,y*y]
    return np.column_stack(basis[:n])


def project(nuisance,error):
    design=nuisance/error[:,None]
    q,s,_=np.linalg.svd(design,full_matrices=False)
    q=q[:,s>s[0]*1.e-9]
    return (np.eye(len(q))-q@q.T)/error[None,:]


def field_fit(a,field,when):
    # Use only the inner area for the static registration. Fainter
    # neighbors are assessed in the variable fit; the close pair is
    # unresolved in the reference.
    year=Time(2457000.,np.median(a.times),format='jd',scale='tdb').tcb.jyear
    pos=catalog_positions(field,year,a.wcs)
    dist=np.linalg.norm((pos-pos[0])@a.sky.T,axis=1)
    close=np.argmin(dist[1:])+1
    assert field[close]['source_id']=='4766375351562366976'
    indices=[0]
    for j in sorted(range(1,len(field)),key=lambda i:scene.magnitude(field[i])):
        if dist[j]<=88. and scene.magnitude(field[j])<17.8 and min(np.linalg.norm(pos[j]-pos[indices],axis=1))>.55:
            indices.append(j)
    assert close not in indices
    assert field[indices[1]]['source_id']=='4766375351563536000'
    x,y=coordinates(a)
    region=np.hypot(x,y)<3.8
    sky6=sky(a,6)
    ref=np.median(a.pixels[abs(a.times-when)>1.],axis=0)
    err=np.hypot(.6,.015*np.maximum(0.,ref-np.median(ref)))
    proj=project(sky6[region],err[region])
    def profiles(shift):
        return np.column_stack([a.profile(v) for v in pos[indices]+shift])
    def residual(shift,save=False):
        v=profiles(shift)[region]
        rate,_=nnls(proj@v,proj@ref[region])
        r=ref[region]-v@rate
        if save:
            X=sky6[region]
            return rate,r-X@np.linalg.lstsq(X/err[region,None],r/err[region],rcond=None)[0]
        return proj@r
    sol=least_squares(residual,[0.,0.],bounds=(-.5,.5))
    assert sol.success and np.max(abs(sol.x))<.49
    rate,r=residual(sol.x,True)
    assert rate[0]>0
    M=profiles(sol.x)
    motion=np.column_stack([((profiles(sol.x+h)-profiles(sol.x-h))@rate)/(.08*rate[0]) for h in .04*np.eye(2)])
    targets=np.column_stack((M,a.profile(pos[close]+sol.x)))
    status=dict(shift_x=sol.x[0],shift_y=sol.x[1],static_rms=np.sqrt(np.mean(r*r)),ref_eps=rate[0],
                bright_eps=rate[1],n_reference=len(indices),nearest_arcsec=dist[close],second_arcsec=dist[indices[1]])
    a.ref=ref
    return status,targets,motion


def diagnostics(a,m):
    x,y=coordinates(a)
    outer=np.hypot(x,y)>4.
    baseline=(a.pixels-a.ref)[:,outer]
    curve=np.median(baseline,axis=1)
    peak=m.h>.5
    on=np.median(curve[m.sl][peak])
    diff=m.w@(a.pixels[m.sl]-a.ref)
    X=sky(a,6)
    r=diff-X@np.linalg.lstsq(X[outer],diff[outer],rcond=None)[0]
    step=mad(np.diff(curve))/np.sqrt(2.)
    return dict(sky_on=on,sky_rank=np.mean(curve<=on),sky_step=step,sky_eps=m.w@curve[m.sl],
                sky_rms=np.sqrt(np.mean(r[outer]**2)),n_core=peak.sum(),n_frames=len(curve))


def estimate(x,m,ctrl,level):
    q=repeat.regression(m,x.flux,x.components)
    comp=[repeat.regression(v,x.flux,x.components) for v in ctrl]
    for j,method in enumerate(chord.METHODS):
        s=np.asarray([v[j,0]*v[j,1] for v in comp if v is not None])
        assert len(s)>=20
        y,k=q[j]
        b=np.median(s)
        err=mad(s)
        factor=1.e6/(k*level)
        snr=(k*y-b)/err
        yield method,dict(ppm=(k*y-b)*factor,error=err*factor,snr=snr,at_least=(s>=k*y).sum(),controls=len(s),
                    relative_info=(k/q[0,1])**2), (s-b)/err


def normalized_bins(x,m,level):
    X=np.column_stack((m.h,m.base,x.components[m.sl,:4]))
    a=np.linalg.lstsq(X,x.flux[m.sl],rcond=1.e-10)[0]
    residual=x.flux[m.sl]-X[:,1:]@a[1:]
    for dt,delta,h in zip(m.dt,residual,m.h,strict=True):
        yield dict(dt=dt,signal_ppm=1.e6*delta/level,h=h)


def temporal_control(values,epochs,seed):
    """Resample local off-phase scores by sector. Timing fixed after selection."""
    rng=np.random.default_rng(seed)
    n=20000
    w=np.array([1./v['error'] for v in epochs])
    w/=np.linalg.norm(w)
    score=np.array([v['snr'] for v in epochs])@w
    cache=[]
    for z in values:
        cache.append(rng.choice(z,size=n,replace=True))
    stack=np.column_stack(cache)
    draws=stack@w
    aligned=int(np.sum(np.min(stack,axis=1)>0))
    pos=int(np.sum(draws>=score))
    neg=int(np.sum(draws<=-abs(score)))
    other=float(np.quantile(draws,.995))
    return dict(draws=n,tail_ge=pos,tail_neg=neg,all_positive=aligned,control_q995=other)


def process(a,field,s,t,p,n,expected,visits,profiles,levels,reference):
    static,X,J=field_fit(a,field,t)
    level=float(static['ref_eps'])
    info=dict(sector=s,btjd=t,cycle=n)
    fits={}
    for sky_terms in (3,6):
        a.proj=project(np.column_stack((sky(a,sky_terms),J)),a.noise)
        for sources in ('bright','close'):
            M=X[:,:-1] if sources=='bright' else X
            x,rates,_,gain,error=scene.fit(a,M)
            for star,index in (('target',0),('bright',1),('near',-1)):
                if star=='near' and sources!='close':
                    continue
                model=SimpleNamespace(times=x.times,flux=rates[:,index],components=x.components)
                fits[sky_terms,sources,star]=(model,gain,error)
    diag={}
    for k,q in expected.items():
        width,mu,peak=map(float,(q['duration_days'],q['mu'],q['crossing_wd_peak_ppm']))
        for h in chord.HALVES:
            m=chord.window(a.times,t,a.cad,width,h,mu)
            if m is None:
                continue
            ctrl=chord.reference(a,t,p,width,h,mu)
            if k==0 and h==chord.HALVES[0]:
                diag=diagnostics(a,m)
            for (terms,src,star),(x,gain,error) in fits.items():
                context=dict(info,index=k,half=h,sky_terms=terms,sources=src,member=star,
                             gain=gain,identity_error=error,coverage=m.coverage,expected_ppm=peak)
                for method,test,audit in estimate(x,m,ctrl,level):
                    visits.append(dict(context,method=method,**test))
                    key=(k,h,terms,src,star,method,n)
                    reference[key]=audit
                if k==0 and h==chord.HALVES[0] and terms==6 and src=='bright' and star=='target':
                    profiles.extend(dict(info,**r) for r in normalized_bins(x,m,level))
    levels.append(dict(info,**static,**diag))
    print('Sector',s,'ref',round(level,2),'background',round(diag.get('sky_on',0.),2),flush=True)


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'chord_field'
    dest.mkdir(exist_ok=True,parents=True)
    out=dest if smoke else CAT
    inputs={}
    star,=[q for q in source(CAT/'census.csv.gz',inputs) if q['source_id']==chord.SID]
    stamps={int(q['sector']):q for q in source(CAT/'detector_sectors.csv.gz',inputs) if q['source_id']==chord.SID}
    clocks=[q for q in source(CAT/'direct_opportunities.csv.gz',inputs) if q['test_id']==chord.KEY]
    grid=list(source((OUT/'smoke/chord_test' if preview else CAT)/'chord_orbits.csv',inputs))
    models={k:min((r for r in grid if int(r['index'])==k),key=lambda v:float(v['chi2'])) for k in (0,10)}
    field=scene.fields.read(star,inputs)
    visits,profiles,levels,reference=[],[],[],{}
    p=float(models[0]['period_days'])
    assert len(set(q['cycle'] for q in clocks))==len(clocks)
    for q in clocks:
        s=int(q['sector'])
        a=detector(star,stamps[s],inputs)
        process(a,field,s,float(q['center_btjd']),p,int(q['cycle']),models,visits,profiles,levels,reference)
    groups=defaultdict(list)
    for v in visits:
        key=tuple(v[j] for j in ['index','half','sky_terms','sources','member','method'])
        groups[key].append(v)
    ids=['index','half','sky_terms','sources','member','method']
    stats=[]
    for key,rows in groups.items():
        for flag in ('all','without96'):
            selected=[v for v in rows if flag=='all' or v['sector']!=96]
            a=chord.pool(selected)
            noise=[reference[key+(v['cycle'],)] for v in selected]
            pred=selected[0]['expected_ppm']
            z=(a['ppm']-pred)/a['error']
            sim=temporal_control(noise,selected,629034)
            stats.append(dict(zip(ids,key,strict=True),sample=flag,**a,**sim,expected_ppm=pred,
                              residual=z,delta_chi2=z*z-a['snr']**2))
    files={}
    for suffix,table in [('levels.csv',levels),('visits.csv.gz',visits),('curves.csv.gz',profiles),('summary.csv',stats)]:
        f=out/('wide_chord_'+suffix)
        write(f,clean(table))
        files[f.name]=sha(f)
    counts=dict(source_id=chord.SID,sectors=len(levels),all_measurements=len(visits),models=len(stats),
                frames=len(profiles),tested=len({v['sector'] for v in visits}))
    print(counts,flush=True)
    dump(dest/'checks.json',dict(inputs=inputs,files=files,summary=counts))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

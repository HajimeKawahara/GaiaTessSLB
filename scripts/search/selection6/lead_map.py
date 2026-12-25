"""Localize the TIC 274625582 pulse in original TESS FFI cutouts.

No epochs chosen from the image fits. Repeat the catalog-position measurement
and register the reference field by the earlier median-image translation.
The native filters and the three-source complement are diagnostics of the
position. Solo PC4 is a photometry check: its components can absorb a pulse
away from the target. No rotation count here corrects for choosing the clock.
"""
import argparse
import numpy as np
from astropy.time import Time
from scripts.pixels.tic52869343 import catalog_positions
from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,load,sha,dump
from . import direct_fields,differential as df,scene_fit,six_visits,prf
from . import difference_map as sky
from .catalog import write
from .census import source
from .epoch_checks import pin

SID='1419782601691058304'
TIC='274625582'
TRIALS=4095
SEED=624274
MODES=('native','solo4','registered','field4','derivatives')
MASKS=('all','ranked','additional')
GRID=np.array([(x,y) for y in range(-32,33,2) for x in range(-32,33,2)],float)
ORIGIN=int(np.argmin(np.linalg.norm(GRID,axis=1)))
PAIR=((0,1),(1,0),(0,2),(2,0))


def inputs(preview,pins):
    def get(path,name):
        return source((OUT/'smoke'/path if preview else CAT)/name,pins)
    star=next(r for r in source(CAT/'census.csv.gz',pins) if r['source_id']==SID)
    clock=next(q for q in get('rank_orbits','rank_orbits.csv') if q['source_id']==SID and q['sign']=='1')
    k=clock['test_id']
    epochs={int(q['sector']):q for q in get('rank_frames','rank_coverage.csv.gz') if q['test_id']==k}
    stamps={int(q['sector']):q for q in get('rank_frames','rank_assets.csv.gz') if q['source_id']==SID}
    check={int(q['sector']):q for q in get('rank_scene','rank_scene_visits.csv.gz')
           if q['test_id']==k and q['model']=='solo'}
    path=OUT/'prf'/(SID+'_periodic')/'result.json'
    pin(pins,path)
    reference={int(q['sector']):q for q in load(path)['calibrations']}
    assert set(stamps)>=epochs.keys()==check.keys()
    assert len(check)==len({q['cycle'] for q in epochs.values()})
    field=direct_fields.read(star,pins)
    assert field[0]['source_id']==SID
    for s in epochs:
        v=stamps[s]
        assert reference[s]['inputs'][v['file']]==v['raw_sha256']
        pin(pins,ROOT/v['file'],v['raw_sha256'])
    return star,clock,epochs,stamps,field,reference,check


def basis(a,field,ref,xy):
    """Use measured proper motions, and a fixed common shift for registration."""
    epoch=Time(2457000.,np.median(a.times),format='jd',scale='tdb').tcb.jyear
    loc=catalog_positions(field[:3],epoch,a.wcs)
    delta=(loc-loc[0])@a.sky.T
    assert np.max(abs([ref['ref_x'],ref['ref_y']]-loc[0]-np.array([ref['dx'],ref['dy']])))<.002
    pos=np.vstack((loc,loc[0]+xy@np.linalg.inv(a.sky).T))
    shift=np.array([ref['dx'],ref['dy']])
    # Camera rotates, while the sky grid stays in east and north arcseconds.
    raw=np.stack([a.profile(p) for p in pos])
    reg=np.stack([a.profile(p+shift) for p in pos])
    empty=np.empty((len(a.times),0))
    comp1=scene_fit.fit(a,raw[0,:,None])[0].components[:,:4]
    comp3=scene_fit.fit(a,reg[:3].T)[0].components[:,:4]
    b=loc[0]+shift
    yy,xx=np.indices(a.shape).reshape(2,-1)
    grad=[(a.profile(b+step)-a.profile(b-step))/.08 for step in .04*np.eye(2)]
    h=np.stack((np.ones_like(xx),xx-b[0],yy-b[1],*grad),axis=1)
    q,_=np.linalg.qr(h/a.noise[:,None])
    proj=(np.eye(len(q))-q@q.T)/a.noise[None,:]
    return delta,dict(native=(raw,empty,a.proj),solo4=(raw,comp1,a.proj),
                      registered=(reg,empty,a.proj),field4=(reg,comp3,a.proj),derivatives=(reg,empty,proj))


def measure(a,q,clock,field,ref,verify,grid):
    c,p,w=(float(clock[k]) for k in ('center_btjd','period_days','duration_days'))
    tc=float(q['center_btjd'])
    level=float(clock['nominal_eps'])
    assert abs(tc-c-int(q['cycle'])*p)<1.e-7
    half=min(.39*p,max(.75,2.5*w))
    m=six_visits.fit(a.times,tc,a.cad,w,half)
    meta=dict(tic_id=TIC,source_id=SID,test_id=clock['test_id'],sector=a.sector,
              cycle=int(q['cycle']),ranked=q['ranked']=='True',btjd=tc,
              reference_eps=ref['reference_e_s'],dx=ref['dx'],dy=ref['dy'])
    if not m:
        assert verify['status']=='sparse'
        return dict(meta,status='sparse'),{}
    assert verify['selected']=='True'
    windows=[m]
    for t in np.arange(a.times[0],a.times[-1],max(.04,2*a.cad,w/5,np.ptp(a.times)/160)):
        if abs(prf.offset(t,c,p/2))<min(.18*p,half+w/2):
            continue
        value=six_visits.fit(a.times,t,a.cad,w,half)
        if value is not None:
            windows.append(value)
    delta,items=basis(a,field,ref,grid)
    for j in (1,2):
        meta.update({f'east_{j}':delta[j,0],f'north_{j}':delta[j,1],f'separation_{j}':np.linalg.norm(delta[j])})
    results={}
    for label,(profiles,comp,proj) in items.items():
        info=sky.information(a,windows,comp,profiles,level,proj)
        gain=info.denominator[0]
        y=info.numerator[0,0]/gain
        err=gain**-.5
        if label in ('native','solo4'):
            col='native' if label=='native' else 'pc4'
            assert np.isclose(y,1.e6*float(verify[col+'_eps'])/level,atol=1.e-4)
            assert np.isclose(err,1.e6*float(verify[col+'_err'])/level)
        meta.update({label+'_ppm':y,label+'_error':err,label+'_snr':y/err,
                     label+'_controls':len(info.k)-1,label+'_power':info.k[0]**2})
        for j in (1,2):
            v,s,_,_=sky.residual(info,0,j)
            meta.update({label+f'_except{j}_ppm':v[0],label+f'_except{j}_error':s})
        results[label]=info
    return dict(meta,status='measured',core=m.n,coverage=m.coverage),results


def statistics(header,grid,slices,choices,field,wd):
    z,den,gain=sky.combine(slices,choices)
    sigma=sky.robust(z[1:])
    assert (sigma>0).all()
    err=1./np.sqrt(den)
    amp=z[0]*err
    assert np.allclose(z[:,0],z[:,ORIGIN+3]) and np.isclose(den[0],den[ORIGIN+3])
    gridz=z[:,3:]
    k,peaks,radius=sky.locate(gridz,grid)
    x,y=grid[k[0]]
    summary=dict(header,ppm=amp[0],error=err[0],z=z[0,0],off_mad=sigma[0],
                 fixed_ge=int(sum(z[1:,0]>=z[0,0])),grid_ge=int(sum(peaks[1:]>=peaks[0])),
                 best_east=x,best_north=y,radius=radius[0],best_z=peaks[0],
                 edge=bool(max(abs(x),abs(y))==32),best_off_mad=sigma[k[0]+3])
    for label,height in [('wd',wd),('fit',max(amp[0],0.))]:
        _,_,r=sky.inject(gridz[1:],grid,gain[3:,0],height)
        summary.update({label+'_injected':height,label+'_radius_ge':int(sum(r>=radius[0])),
                        label+'_r50':np.quantile(r,.5),label+'_r90':np.quantile(r,.9)})
    steps=[]
    for i,q in enumerate(field[:3]):
        score=z[0,i]
        entry=dict(header,member=i,gaia=q['source_id'],g=float(q['phot_g_mean_mag']),
                   rp=float(q['phot_rp_mean_mag']),ppm=amp[i],error=err[i],z=score,
                   off_mad=sigma[i],off_ge=int(sum(z[1:,i]>=score)),response=gain[0,i]*err[0],
                   corr=gain[0,i]*err[i])
        if i:
            # Compare the two simple fixed-position hypotheses at the respective
            # fitted non-negative heights. This is a sensitivity check, not odds.
            contrast=z[:,0]-z[:,i]
            ref=contrast[1:]+max(amp[0],0.)*(gain[0,0]-gain[i,0])
            alt=contrast[1:]+max(amp[i],0.)*(gain[0,i]-gain[i,i])
            entry.update(delta=contrast[0],target_le=int(sum(ref<=contrast[0])),
                         neighbor_ge=int(sum(alt>=contrast[0])))
        steps.append(entry)
    tests=[dict(header,**sky.pair(slices,choices,i,j)) for i,j in PAIR]
    pixels=[dict(header,east=int(x),north=int(y),ppm=amp[i],error=err[i],z=z[0,i],off_mad=sigma[i],
                 response=gain[i,0]*err[i]) for i,(x,y) in enumerate(grid,3)]
    return summary,steps,tests,pixels


def run(smoke,preview,trials):
    assert trials>1 and (smoke or (not preview and trials==TRIALS))
    dest=(OUT/'smoke' if smoke else OUT)/'lead_map'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    star,clock,epochs,stamps,field,reference,checks=inputs(preview,pins)
    visits=[]
    measured={}
    for s in sorted(epochs):
        a=df.detector(star,stamps[s],pins)
        v,info=measure(a,epochs[s],clock,field,reference[s],checks[s],GRID)
        visits.append(v)
        print(s,v['status'],v.get('solo4_ppm'),flush=True)
        if info:
            measured[s]=info
    totals,points,pairs,pixels=[],[],[],[]
    # Use the same uniform variates across reductions and masks. A sampling
    # sector contributes at most once, and the real visit never enters a draw.
    rng=np.random.default_rng(SEED)
    uniform={s:rng.random(trials) for s in measured}
    for model in MODES:
        for mask in MASKS:
            use=[s for s in measured if mask=='all' or (mask=='ranked')==(epochs[s]['ranked']=='True')]
            header=dict(tic_id=TIC,source_id=SID,mode=model,subset=mask,trials=trials,n=len(use))
            entries=[measured[s][model] for s in use]
            indices=[np.r_[0,1+(uniform[s]*(len(v.k)-1)).astype(int)] for s,v in zip(use,entries,strict=True)]
            row,members,tests,grid=statistics(header,GRID,entries,indices,field,float(clock['central_wd_ppm']))
            totals.append(row)
            points+=members
            pairs+=tests
            pixels+=grid
    files={}
    for tag,values in [('visits',visits),('summary',totals),('points',points),('pairs',pairs),('grid',pixels)]:
        path=(dest if smoke else CAT)/('lead_map_'+tag+('.csv.gz' if tag=='grid' else '.csv'))
        write(path,clean(values))
        files[path.name]=sha(path)
    stats=dict(visits=len(visits),measured=len(measured),trials=trials,maps=len(totals),
               pixels=len(pixels),members=len(points),pairs=len(pairs))
    dump(dest/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))

"""Measure candidate blends in larger TESS images and at both positions.

Two candidates showed strong apparent increases in the original stamps
at the same time as a *negative* peak toward a nearby star. Period ranges
come from inspecting those images. Refit both neighbors in 9 x 9 cutouts
and preserve every usable visit to measure the degree of cross-talk.
"""
import argparse
from types import SimpleNamespace

import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter

from scripts.pixels.tic52869343 import mad
from scripts.search.selection3_review import clean
from . import ROOT, CAT, OUT, load, dump, sha
from . import local_contrasts as lc
from . import differential, signed_windows as windows, signed_positions as pos
from .catalog import write
from .census import source
from .epoch_checks import pin
from .prf import offset


# Centers of two local period searches, selected from the smaller stamps.
CENTERS={'140137689':11.082,'426943994':10.339}
DURATIONS=np.arange(.10,.36,.025)


def photometry(info,star,pair,pins):
    pin(pins,info)
    r=load(info)
    file=ROOT/r['path']
    assert r['source_id']==star['source_id'] and not r['reused_zip']
    pin(pins,file,r['sha256'])
    a=differential.detector(star,dict(r,file=r['path'],raw_sha256=r['sha256']),pins)
    assert a.shape==(9,9)
    other=a.center+np.linalg.solve(a.sky,[pair['east'],pair['north']])
    assert np.all(np.abs(np.r_[a.center,other]-4)<3.7)
    model=a.proj@np.stack([a.profile(point) for point in (a.center,other)]).T
    op,_,rank,_=np.linalg.lstsq(model,a.proj,rcond=1.e-10)
    assert rank==2
    g,h=model.T
    joint,neighbor=op@(a.pixels-a.ref).T
    single=(a.pixels-a.ref)@(g@a.proj)/(g@g)
    leak=(g@h)/(g@g)
    assert np.allclose(single,joint+leak*neighbor,rtol=1.e-7,atol=1.e-8)
    scale=mad(np.diff(neighbor))/np.sqrt(2.)
    assert np.isfinite(scale) and scale>0
    size=2*int(.90/a.cad)+1
    high=neighbor-median_filter(neighbor,size=size,mode='reflect')
    return SimpleNamespace(a=a,single=single,joint=joint,neighbor=neighbor,high=high,
                           leak=leak,scale=scale,other=other)


def search(tic,items):
    """Use the joint neighbor light curve to find two independent times."""
    t=np.concatenate([r.a.times for r in items])
    y=np.concatenate([r.high for r in items])
    err=np.concatenate([np.full(len(r.high),r.scale) for r in items])
    trial=CENTERS[tic]+np.linspace(-.035,.035,7001)
    fit=BoxLeastSquares(t,y,dy=err)
    result=fit.power(trial,DURATIONS,oversample=20)
    j=np.argmax(result.power)
    per,epoch,width=[float(x[j]) for x in (result.period,result.transit_time,result.duration)]
    primary=dict(kind='primary',center=epoch,width=width)
    secondary=None
    phase=offset(t,epoch+per/2,per)
    rank=np.argsort(phase)
    phase=phase[rank]
    u=1./err[rank]**2
    # Only consider secondary eclipses away from the detected primary.
    grid=np.arange(-.21*per,.21*per,.0025)
    for w in DURATIONS:
        l=np.searchsorted(phase,grid-w/2)
        h=np.searchsorted(phase,grid+w/2)
        wt=np.r_[0,np.cumsum(u)]
        total=np.r_[0,np.cumsum(u*y[rank])]
        score=-(total[h]-total[l])/np.sqrt(np.maximum(wt[h]-wt[l],1.e-12))
        k=np.argmax(score)
        if secondary is None or secondary['score']<score[k]:
            secondary=dict(kind='secondary',center=epoch+per/2+grid[k],width=w,score=score[k])
    return per,primary,secondary


def candidates(tic,pins):
    """Retain the caution tests and the alternate positive BLS maximum."""
    table={}
    for r in source(CAT/'polarity_images.csv',pins):
        if r['tic_id']==tic and (r['priority']=='caution' or r['kind']=='periodic'):
            table[r['event_id']]=r
    return [(e,table[e['event_id']]) for e in source(CAT/'polarity_visits.csv.gz',pins)
            if e['event_id'] in table]


def contrast(obs,c,w,mode):
    weights=pos.coefficients(obs.a.times,c,w,mode)
    if weights is None:
        return None
    raw,fit,other=[weights@v for v in (obs.single,obs.joint,obs.neighbor)]
    assert np.isclose(fit,raw-obs.leak*other)
    return dict(single_eps=raw,joint_eps=fit,neighbor_eps=other,leak=obs.leak,
                leaked_eps=obs.leak*other,effective_frames=1./(weights@weights)),weights


def profiles(origin,observations,period,clocks):
    """Do not restrict the sky search to the proposed Gaia positions."""
    offsets=pos.grid(90,2)
    numer={k['kind']:np.zeros(len(offsets)) for k in clocks}
    denom={k['kind']:np.zeros(len(offsets)) for k in clocks}
    visits=[]
    folded=[]
    for sector,obs in observations.items():
        a=obs.a
        matrix,sq=pos.template(a,offsets)
        for ep in clocks:
            kind=ep['kind']
            c,w=ep['center'],ep['width']
            for n in np.unique(np.rint((a.times-c)/period).astype(int)):
                at=c+n*period
                if at<a.times.min() or at>a.times.max():
                    continue
                entry=dict(origin,kind=kind,sector=sector,cycle=n,center_btjd=at,duration_days=w)
                result=contrast(obs,at,w,'near')
                if not result:
                    visits.append(dict(entry,status='sampling'))
                    continue
                data,weights=result
                k=data['effective_frames']
                numerator=(matrix@(a.proj@(weights@(a.pixels-a.ref))))*k
                numer[kind]+=numerator
                denom[kind]+=sq*k
                place=pos.locate(numerator,sq*k,offsets,-1)
                visits.append(dict(entry,status='measured',**data,**{'image_'+k:v for k,v in place.items()}))
                x=(a.times-at)/w
                use=(abs(x)>.65)&(abs(x)<1.45)
                u=obs.neighbor-np.median(obs.neighbor[use])
                z=obs.joint-np.median(obs.joint[use])
                for lo in np.arange(-1.5,1.499,.05):
                    mask=(x>=lo)&(x<lo+.05)
                    if mask.any():
                        folded.append(dict(tic_id=origin['tic_id'],source_id=origin['source_id'],
                            kind=kind,sector=sector,cycle=n,hours=np.median(x[mask])*w*24,
                            neighbor_eps=np.median(u[mask]),joint_eps=np.median(z[mask]),frames=mask.sum()))
    rows=[]
    for ep in clocks:
        kind=ep['kind']
        place=pos.locate(numer[kind],denom[kind],offsets,-1)
        delta=np.hypot(place['east']-origin['east'],place['north']-origin['north'])
        epochs=[r for r in visits if r['kind']==kind]
        measured=[r for r in epochs if r['status']=='measured']
        rows.append(dict(origin,kind=kind,epoch_btjd=ep['center'],duration_days=ep['width'],
                         visits=len(epochs),measured=len(measured),negative=sum(q['neighbor_eps']<0 for q in measured),
                         depth_eps=-np.median([q['neighbor_eps'] for q in measured]),
                         median_joint=np.median([q['joint_eps'] for q in measured]),
                         delta_arcsec=delta,peak_east=place['east'],peak_north=place['north'],
                         peak_radius=place['radius'],peak_boundary=place['edge'],relative=place['relative_response']))
    return rows,visits,folded


def overlap(origin,observations,period,clocks,pins):
    for e,sign in candidates(origin['tic_id'],pins):
        t=float(e['center_btjd'])
        w=float(e['duration_days'])
        sector=int(e['sector'])
        nearest=min(clocks,key=lambda ep:abs(offset(t,ep['center'],period)))
        dt=offset(t,nearest['center'],period)
        row=dict(origin,event_id=e['event_id'],test=e['kind'],priority=sign['priority'],
                 trial_period=float(sign['period_days']),sector=sector,cycle=e['cycle'],
                 center_btjd=t,duration_days=w,near_kind=nearest['kind'],delta_days=dt,
                 eclipse_width=nearest['width'],intersects=abs(dt)<.5*(w+nearest['width']))
        for mode in ('near','far'):
            obs=observations[sector]
            result=contrast(obs,t,w,mode)
            if result is None:
                yield dict(row,mode=mode,status='sampling')
            else:
                curves=np.vstack([obs.a.times,obs.joint,obs.single])
                test=lc.scan(curves,1.e6,t,float(sign['period_days']),w,float(sign['center_btjd']),
                             lc.NEAR if mode=='near' else lc.FAR)
                out=dict(row,mode=mode,status='measured',**result[0],calibration=test['status'])
                if test['status']=='measured':
                    for name,key in [('joint','pc4'),('single','native')]:
                        out[name+'_snr']=test[key+'_mean_snr']
                        out[name+'_error']=test[key+'_mean_err']
                        out[name+'_corrected']=test[key+'_mean_ppm']
                    out.update(controls=test['controls'])
                yield out


def run(smoke):
    pins={}
    dest=OUT/('smoke/paired_eclipses' if smoke else 'paired_eclipses')
    dest.mkdir(exist_ok=True,parents=True)
    totals,visits,fold,checks=[],[],[],[]
    for target,request,near,sectors in windows.systems(pins):
        sid,tic=target['source_id'],target['tic_id']
        root=windows.DIR/'pixels'/sid
        items={s:photometry(root/f's{s:04d}.json',target,near,pins) for s in sectors}
        p,first,second=search(tic,items.values())
        origin=dict(source_id=sid,tic_id=tic,sectors=len(items),period_days=p,
                    secondary_phase=(second['center']-first['center'])/p,**near)
        print(tic,'period',p,'secondary',origin['secondary_phase'],flush=True)
        entries,events,curves=profiles(origin,items,p,[first,second])
        for r in entries:
            print(r['kind'],r['negative'],r['measured'],r['visits'],
                  *(round(float(r[q]),3) for q in ('delta_arcsec','depth_eps','median_joint')),flush=True)
        for v in overlap(origin,items,p,[first,second],pins):
            if v['mode']=='near':
                print(v['test'],v['sector'],v['near_kind'],round(float(v['delta_days']),4),
                      *(round(float(v.get(k,-99)),2) for k in ('single_eps','joint_eps','neighbor_eps')))
            checks.append(v)
        totals+=entries
        visits+=events
        fold+=curves
    assert len(totals)==4
    files={}
    for name,rows in [('paired_eclipses.csv',totals),('paired_epochs.csv',visits),
                      ('paired_profiles.csv.gz',fold),('paired_overlaps.csv',checks)]:
        output=(dest if smoke else CAT)/name
        write(output,clean(rows))
        files[name]=sha(output)
    stats=dict(systems=2,eclipses=len(totals),epochs=len(visits),
               measured=sum(r['status']=='measured' for r in visits),
               negative=sum(r['negative'] for r in totals),triggers=len(checks)//2,
               intersect=sum(r['intersects'] for r in checks if r['mode']=='near'))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=clean(stats)))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

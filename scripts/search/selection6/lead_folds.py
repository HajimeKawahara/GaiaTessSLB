"""Repeat the Gaia-timed TIC 274625582 trials on archived TESS light curves.

Measure the individual products separately, then use the intersection of
the FFI timestamps to compare simultaneous reductions. Difference errors
come from the corresponding off-time differences, including covariance.
The matched FFI contrast uses the same window and same pulse on all
reductions, adding four field components only in the image regression.
The two-minute target data overlap the FFIs and are not independent.
"""
import argparse
from collections import defaultdict,Counter
import gzip
import json
import numpy as np
from astropy.time import Time
from astropy.io import fits
from scripts.search.selection3_review import clean
from scripts.pixels.tic52869343 import mad,catalog_positions
from . import ROOT,OUT,CAT,load,dump,sha
from . import lead_map as lm,difference_map as sky
from . import scene_fit,six_visits,prf,repeat_test
from .catalog import write
from .census import source
from .epoch_checks import pin
from .rv import fore
from .lead_map import SID,TIC

FULL=('QLP_SAP','QLP_corrected','TESS-SPOC_SAP','TESS-SPOC_PDC','TARS_flux')
PROFILES=('field4','native',*FULL)
OLD=SID+'_periodic'


def clocks(preview,pins,clock):
    def obj(path):
        pin(pins,path)
        return load(path)
    def table(tag,name):
        return source((OUT/'smoke'/tag if preview else CAT)/name,pins)
    search=obj(OUT/'prf'/OLD/'result.json')
    shared=obj(OUT/'clock_scan'/SID/'results.json')['shared']['positive']
    seasons=obj(OUT/'season'/'predictions.json')
    phase=next(v for v in table('predict_epochs','gaia_predictions.csv.gz')
               if v['prediction']==clock['prediction'])
    folds=[v for v in table('transfer_seasons','transfer_splits.csv.gz') if v['original']==clock['test_id']]
    f=OUT/('smoke/rank_orbits' if preview else 'rank_orbits')/'fits'/(clock['test_id']+'.json.gz')
    pin(pins,f)
    with gzip.open(f) as data:
        fits=json.load(data)['joint']['valid']['fits']
    p,_,e,omega,_,_=map(float,fits['exact']['theta'])
    t=float(fits['exact']['t0_btjd'])
    delay=(fore(p,e,omega+np.pi)-fore(p,e,omega))%p
    assert abs(prf.offset(t,float(clock['center_btjd']),p))<1.e-6
    def params(q):
        return tuple(float(q[k]) for k in ('center_btjd','period_days','duration_days'))
    global_plans=dict(rank=params(clock),shorter=(t,p,float(clock['fixed_duration'])),
        center_gaia=params(phase),
        fit_gaia=(float(clock['free_tc']),float(clock['free_period']),float(clock['free_duration'])),
        bls=(search['center'],search['period'],search['width']),
        shared=(shared['center'],shared['period'],seasons['width']),
        opposite=(t+delay,p,float(clock['fixed_duration'])))
    out={}
    for i,season in enumerate(seasons['seasons'],1):
        sectors=set(season['sectors'])
        fold,=[v for v in folds if set(map(int,v['held'].split()))==sectors]
        old,=[v for v in seasons['fits'] if v['season']==i and v['direction']=='positive']
        assert old['valid'] and fold['status'] in ('covered','rank gaps')
        extra=dict(held=params(fold),image_held=(old['epoch'],old['period'],seasons['width']))
        for s in sectors:
            assert s not in out
            out[s]=(i,{**global_plans,**extra})
    return out


def image_rates(a,reference,field,clock):
    epoch=Time(2457000.,np.median(a.times),format='jd',scale='tdb').tcb.jyear
    poses=catalog_positions(field[:3],epoch,a.wcs)+np.array([reference['dx'],reference['dy']])
    x=np.column_stack([a.profile(p) for p in poses])
    v=a.proj@x[:,0]
    op=(v@a.proj)/(v@v)
    assert abs(op@x[:,0]-1.)<1.e-8
    y=(a.pixels-a.ref)@op*(1.e6/float(clock['nominal_eps']))
    pc=scene_fit.fit(a,x)[0].components[:,:4]
    return y,pc


def align(a,paths,items):
    """Match spacecraft times first, then the actual FFI cadence numbers.

    TESSCut uses a detector rather than star-specific time correction and
    its cadence column is zero. Recover the FFI number with the TESS-SPOC
    correction removed on both sides. QLP can differ by nearly one sample
    in TIME despite matching CADENCENO. TARS uses the cutout timestamps.
    """
    cut,pipe,quick=[fits.getdata(ROOT/paths[k],1) for k in ('image','TESS-SPOC','QLP')]
    def nearest(source,target,tol):
        assert np.all(np.isfinite(source)) and np.all(np.diff(source)>0.)
        idx=np.searchsorted(source,target).clip(1,len(source)-1)
        idx-=(abs(source[idx-1]-target)<abs(source[idx]-target)).astype(int)
        assert np.all(abs(source[idx]-target)<tol) and np.all(np.diff(idx)>0)
        return idx
    i=nearest(cut['TIME'],a.times,1.e-8)
    obs=a.times-cut['TIMECORR'][i]
    pool=pipe['TIME']-pipe['TIMECORR']
    finite=np.flatnonzero(np.isfinite(pool))
    j=finite[nearest(pool[finite],obs,.25*a.cad)]
    cadences=pipe['CADENCENO'][j]
    times=pipe['TIME'][j].astype(float)
    assert np.all(np.diff(cadences)>0.)
    corrections=[]
    match=[]
    valid=np.ones(len(times),bool)
    for label in FULL:
        t,v,_=items[label]
        if label=='TARS_flux':
            recorded=cadences[nearest(a.times,t,1.e-8)]
        else:
            raw=quick if label.startswith('QLP_') else pipe
            keep=np.flatnonzero(np.isfinite(raw['TIME']))
            recorded=raw['CADENCENO'][keep[nearest(raw['TIME'][keep],t,1.e-8)]]
        assert np.all(np.diff(recorded)>0)
        take=np.searchsorted(recorded,cadences).clip(0,len(recorded)-1)
        ok=recorded[take]==cadences
        valid&=ok
        match.append(v[take])
        corrections.append((t[take]-times)*86400.)
    assert valid.sum()>50
    out=dict(tic_id=TIC,source_id=SID,sector=a.sector,cadence_s=86400.*a.cad,cutout=len(a.times),
             overlap=int(valid.sum()),spacecraft_max_s=max(abs(obs-pool[j]))*86400.,
             cut_minus_star_s=np.median((a.times-times)[valid])*86400.,
             cut_max_s=max(abs(a.times-times))*86400.,
             qlp_minus_star_s=np.median(corrections[0][valid]),
             qlp_max_s=max(abs(corrections[0][valid])))
    # Check that the registered QLP and image fluctuations coincide.
    image=cut['FLUX'][i,3:6,3:6].sum((1,2))[valid]
    sap=match[0][valid]
    def diff(x):
        z=np.diff(x)
        return np.clip(z,-4*np.median(abs(z)),4*np.median(abs(z)))
    shifts=[np.corrcoef(diff(image),diff(np.roll(sap,k)))[0,1] for k in range(-2,3)]
    out.update(corr=shifts[2],best_shift=int(np.argmax(shifts))-2,
               next_corr=max(shifts[:2]+shifts[3:]))
    assert out['best_shift']==0
    return out,times,valid,np.column_stack(match),np.abs(np.array(corrections)[:,valid]).max()


def curves(a,reference,field,clock,items,paths,alignment):
    y,pc=image_rates(a,reference,field,clock)
    image=np.column_stack((y,y))
    yield 'full',a.times,a.cad,image,pc,PROFILES[:2],0.
    entries={label:(t,v,cad) for s,label,t,v,cad,_ in items if not label.endswith('_relax')}
    assert len(entries)==sum(not g[1].endswith('_relax') for g in items)
    assert set(FULL)<=entries.keys()
    for label,(t,v,cad) in entries.items():
        yield 'full',t,cad,v[:,None],None,(label,),0.
    record,star_time,ok,stack,lag=align(a,paths,entries)
    alignment.append(record)
    yield 'retimed',star_time,a.cad,image,pc,PROFILES[:2],record['cut_max_s']
    yield 'matched',star_time[ok],a.cad,np.column_stack((image,stack))[ok],pc[ok],PROFILES,lag


def evaluate(t,cad,height,components,names,when,width,half):
    m=six_visits.fit(t,when,cad,width,half)
    if m is None:
        return
    value=m.w@height[m.sl]
    inv=np.full(len(names),1./np.linalg.norm(m.w))
    if components is not None:
        assert names[0]=='field4'
        pair=sky.op(m,components)
        if pair is None:
            return
        w,inv[0]=pair
        value[0]=w@height[m.sl,0]
    return m,value,inv


def measure(plans,meta,where,t,cad,height,components,names,lag):
    base=dict(meta,support=where,frames=len(t),cadence_s=cad*86400.,max_lag_s=lag)
    half=.75
    controls={}
    for label,(c,p,width) in plans.items():
        assert 2.5*width<=half and .15<width<.3
        tc=c+p*round((.5*(t[0]+t[-1])-c)/p)
        vals=evaluate(t,cad,height,components,names,tc,width,half)
        state=dict(base,clock=label,epoch=c,period=p,width=width,btjd=tc)
        if vals is None:
            for name in names:
                yield dict(state,product=name,status='sparse')
            continue
        if width not in controls:
            draws=[]
            for d in np.arange(t[0],t[-1],max(.04,2*cad,width/5,np.ptp(t)/160)):
                if any(abs(prf.offset(d,a,b))<half+u/2 for a,b,u in plans.values()):
                    continue
                cmp=evaluate(t,cad,height,components,names,d,width,half)
                if cmp is not None:
                    draws.append(cmp[1]*cmp[2])
            controls[width]=np.array(draws)
        off=controls[width]
        if len(off)<25:
            for name in names:
                yield dict(state,product=name,status='short reference',windows=len(off))
            continue
        m,raw,k=vals
        obs=raw-np.median(off,axis=0)/k
        control=(off-np.median(off,axis=0))/k
        sigma=sky.robust(control)
        assert np.isfinite(sigma).all() and min(sigma)>0.
        for j,name in enumerate(names):
            rec=dict(state,product=name,status='measured',core=m.n,coverage=m.coverage,windows=len(off),
                     ppm=obs[j],error=sigma[j],snr=obs[j]/sigma[j],power=k[j]**2,
                     off_ge=int(sum(control[:,j]>=obs[j])))
            if where=='matched':
                rec.update(field_error=sigma[0],minus_field=obs[j]-obs[0],
                           minus_field_error=mad(control[:,j]-control[:,0]))
            yield rec


def aggregate(visits):
    groups=defaultdict(list)
    for r in visits:
        groups[r['support'],r['product'],r['clock']].append(r)
    for (support,name,clock),rows in sorted(groups.items()):
        use=[q for q in rows if q['status']=='measured']
        assert len({r['sector'] for r in rows})==len(rows)
        # Even the held forecasts with different periods are separated by
        # an entire conjunction or more to within the timing spread.
        assert all(gap>35. for gap in np.diff(sorted(q['btjd'] for q in use)))
        row=dict(tic_id=TIC,source_id=SID,product=name,support=support,clock=clock,
                 sectors=len(rows),measured=len(use),observed=' '.join(str(r['sector']) for r in use),
                 seasons=len({r['season'] for r in use}))
        if use:
            y,e=np.array([[q['ppm'],q['error']] for q in use]).T
            w=e**-2
            if support=='matched':
                w=np.array([q['field_error']**-2 for q in use])
            w=w/w.sum()
            h=w@y
            err=np.linalg.norm(w*e)
            row.update(ppm=h,error=err,snr=h/err,positive=int(sum(y>0.)),
                       chi2=sum(((y-h)/e)**2))
            if len(y)>1:
                sign=-1 if clock=='opposite' else 1
                top=np.argmax(sign*y/e)
                keep=np.arange(len(y))!=top
                row.update(strongest=use[top]['sector'],drop_z=(w[keep]@y[keep])/np.linalg.norm(w[keep]*e[keep]))
            if support=='matched':
                row.update(minus_field=w@np.array([q['minus_field'] for q in use]),
                           minus_field_error=np.linalg.norm(w*np.array([q['minus_field_error'] for q in use])))
        yield row


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'lead_folds'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    star,clock,_,_,field,reference,_=lm.inputs(preview,pins)
    forecasts=clocks(preview,pins,clock)
    assert reference.keys()==forecasts.keys() and len(reference)==17
    variants=defaultdict(list)
    paths=defaultdict(dict)
    alignment=[]
    for r in source(OUT/'variants'/SID/'products.csv',pins):
        assert r['source_id']==SID
        pin(pins,ROOT/r['path'],r['sha256'])
        paths[int(r['sector'])][r['provenance']]=r['path']
        variants[int(r['sector'])].extend(repeat_test.reductions(r))
    assert variants.keys()==reference.keys()
    visits=[]
    for s,(season,plans) in sorted(forecasts.items()):
        path=OUT/'imaging'/SID/f's{s:04d}.json'
        pin(pins,path)
        meta=load(path)
        assert reference[s]['inputs'][meta['path']]==meta['sha256']
        pin(pins,ROOT/meta['path'],meta['sha256'])
        a=lm.df.detector(star,dict(sector=s,file=meta['path'],raw_sha256=meta['sha256']),pins)
        paths[s]['image']=meta['path']
        for series in curves(a,reference[s],field,clock,variants[s],paths[s],alignment):
            visits+=list(measure(plans,dict(tic_id=TIC,source_id=SID,sector=s,season=season),*series))
        print('Checked',s,len(visits),flush=True)
    folds=list(aggregate(visits))
    assert sum(q['sectors'] for q in folds)==len(visits)
    assert sum(q['measured'] for q in folds)==sum(q['status']=='measured' for q in visits)
    files={}
    for suffix,values in [('visits.csv.gz',visits),('summary.csv',folds),('timestamps.csv',alignment)]:
        path=(dest if smoke else CAT)/('lead_fold_'+suffix)
        write(path,clean(values))
        files[path.name]=sha(path)
    stats=dict(sectors=len(forecasts),files=len(set(pins)),contrasts=len(visits),folds=len(folds),
               status=Counter(q['status'] for q in visits),products=len({q['product'] for q in visits}))
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

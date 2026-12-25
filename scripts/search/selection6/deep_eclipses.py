"""Inspect recurrent positive triggers beside deep eclipses.

Freeze approximate eclipse cycles from the negative light curves separately
from the survey's positive clocks. Measure primary and secondary dimmings in
the aperture flux and test full-width exclusions on the nine paired visits
of TIC 398879802. This is a sensitivity check following visual review.
Do not turn the regression S/N into a false alarm probability.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import json

import numpy as np

from scripts.pixels.tic52869343 import pulse, mad
from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import CAT, OUT, ROOT, dump, load, sha
from . import dip_masks, repeat_images, prf
from .catalog import write
from .roster import records, BATCHES
from .epoch_checks import pin

# Approximate dates read from the negative excursions in the aperture data.
# t0, P, minimum depth, half-width of the core search, outer window
DIPS = {'398879802': {'primary': (1572.82,30.1697,.07,.32,.96),
                     'secondary': (1580.30,30.1697,.035,.26,.96)},
        '157250996': {'deep': (1488.80,16.737,.03,.76,1.52)}}
MASKS = (.32,.36,.40)
WINDOWS = (1.2,1.7)
CHANNELS = ('survey','sap','prf','pc4','pc8')


def series(star,pins):
    base = BATCHES[star['sample']]
    sid = star['source_id']
    p = base/'targets'/(sid+'.json')
    pin(pins,p)
    obj = load(p)
    requested = set(obj['coverage']['footprint_sectors'])
    requested.update(map(int,obj['match'].get('supplied_sector_numbers','').split()))
    assert len(requested)==obj['requested_sectors']
    data = {}
    for s in sorted(requested):
        path = base/'sectors'/f'{sid}_s{s:04d}.json'
        pin(pins,path)
        obj = load(path)
        if not obj['complete']:
            continue
        m = obj['sector']
        assert m['source_id']==sid and m['sector']==s
        datafile = base/'processed'/(m['label']+'.npz')
        pin(pins,datafile)
        with np.load(datafile) as f:
            t,y,b = [f[k] for k in ['time','flux','sap']]
        assert np.all(np.isfinite(t+y+b))
        data[s] = dict(time=t,flux=y,sap=b,cad=m['search_bin_days'])
    return data


def minimum(lc,clock,span,half,threshold):
    t,f = lc['time'],lc['sap']
    j = np.abs(t-clock)<half
    x,y = t[j]-clock,f[j]
    outside = np.abs(x)>span
    valid = np.abs(x)<span
    if outside.sum()<8 or valid.sum()<4:
        return None
    ref = np.median(y[outside])
    depth = ref-y
    # Use depth-weighted moments. Reject isolated outliers and partial
    # events from the linear ephemeris, while keeping them in the table.
    m = valid & (depth>.35*threshold)
    clusters = np.split(np.flatnonzero(m),np.where(np.diff(x[m])>max(2.5*lc['cad'],.05))[0]+1)
    k = max(clusters,key=lambda k:np.sum(depth[k]))
    if len(k)<4 or np.median(np.sort(depth[k])[-3:])<threshold:
        return None
    low = float(np.average(x[k],weights=depth[k]))
    full = bool(x[k[0]]-min(x)>0 and max(x)-x[k[-1]]>0 and
                min(abs(x[k[0]]-low),abs(x[k[-1]]-low))>=.30*span and
                x[k[-1]]-x[k[0]]+lc['cad']>=1.08*span and
                x[k[0]]>-.97*span and x[k[-1]]<.97*span and
                np.all(np.diff(x[k[0]-1:k[-1]+2])<max(3*lc['cad'],.08)))
    return dict(n=len(k),center_btjd=clock+low,full=full,depth_ppm=1.e6*np.median(np.sort(depth[k])[-3:]),
                span_days=x[k[-1]]-x[k[0]]+lc['cad'],level=ref)


def clock(meta,series,name,params):
    c,p,threshold,span,half = params
    for i in range(3):
        rows = []
        for s,lc in series.items():
            t = lc['time']
            for cycle in range(int(np.ceil((t[0]-span-c)/p)),int(np.floor((t[-1]+span-c)/p))+1):
                result = minimum(lc,c+p*cycle,span,half,threshold)
                if result:
                    rows.append(dict(meta,kind=name,sector=s,cycle=cycle,**result))
        assert len(rows)>=3
        if i<2:
            ok = [q for q in rows if q['full']]
            assert len(ok)>=3
            x,y = np.array([[r[k] for k in ['cycle','center_btjd']] for r in ok]).T
            p,c = np.polyfit(x,y,1)
        else:
            for q in rows:
                q['residual_days'] = q['center_btjd']-c-p*q['cycle']
                q.update(t0_btjd=c,period_days=p)
    return rows


def channels(t,f,pc,dt,width,half,radius,delta):
    """Return norms and scores for masked designs, including all off-times."""
    keep = (abs(t)<half)&(abs(t-delta)>radius)
    v = t[keep]
    if min(sum(v*sgn>.5*width) for sgn in [-1,1])<4:
        return None
    q = abs(v)<.5*width
    if q.sum()<max(3,.70*width/dt):
        return None
    h = pulse(v,width,dt)
    full = pulse(t,width,dt)
    frac = (h@h)/(full@full)
    if frac<.90:
        return None
    design = np.vander(v/half,3,increasing=True)
    if pc is not None:
        a = pc[keep]
        design = np.column_stack([design,a/np.maximum(1.e-15,np.linalg.norm(a,axis=0))])
    out = []
    for n in ([0] if pc is None else [0,4,8]):
        X = design[:,:3+n]
        sig = h-X@np.linalg.lstsq(X,h,rcond=1.e-10)[0]
        norm = np.linalg.norm(sig)
        if norm**2<.002*(h@h):
            return None
        op = sig/norm
        assert np.isclose(op@h,norm,rtol=1.e-7,atol=1.e-8)
        out.extend([[(op@y),norm,frac] for y in f[keep].T])
    return np.array(out)


def measure(v,lc,a,clocks,offsets,mask,half,images):
    width = float(v['duration_days'])
    center = float(v['center_btjd'])
    delta = clocks[0][0]+round((center-clocks[0][0])/clocks[0][1])*clocks[0][1]-center
    if images:
        names,t,f,pc,cad = CHANNELS[2:],a.times,a.flux[:,None],a.components[:,:8],a.cad
    else:
        names,t = CHANNELS[:2],lc['time']
        f,pc,cad = np.column_stack([lc['flux'],lc['sap']])*1.e6,None,lc['cad']
    def point(tc):
        lo,hi = np.searchsorted(t,[tc-half,tc+half])
        return channels(t[lo:hi]-tc,f[lo:hi],pc[lo:hi] if pc is not None else None,
                        cad,width,half,mask,delta)
    controls = [point(tc) for tc in offsets if all(abs(prf.offset(tc,c,p))>half+.45 for c,p in clocks)]
    controls = np.array([z for z in controls if z is not None])
    test = point(center)
    good = test is not None and len(controls)>=25
    data = []
    for j,name in enumerate(names):
        r = dict(event_id=v['event_id'],source_id=v['source_id'],tic_id=v['tic_id'],sector=int(v['sector']),
                 cycle=int(v['cycle']),center_btjd=center,delay_days=-delta,width=width,mask=mask,half=half,
                 estimator=name,controls=len(controls),usable=good)
        if good:
            z,norm,frac = test[j]
            ref = controls[:,j,0]
            val = (z-np.median(ref))/norm
            err = mad(ref)/norm
            assert err>0.
            r.update(amplitude_ppm=val,error_ppm=err,snr=val/err,ge=int(np.sum(ref>=z)),retained=frac)
        data.append(r)
    return data


def checks(r,lc,clocks,pins):
    key = r['event_id']
    path = OUT/'repeat_images/fits'/(key+'.json.gz')
    pin(pins,path)
    archive = json.loads(gzip.decompress(path.read_bytes()))
    assert archive['summary']['event_id']==key
    c,p,w = [float(r[k]) for k in ('center_btjd','period_days','fit_duration_days')]
    results = []
    for v in archive['visits']:
        s = int(v['sector'])
        assert v['status']=='measured' and v['event_id']==key and v['source_id']==r['source_id']
        assert abs(c+int(v['cycle'])*p-float(v['center_btjd']))<1.e-6
        a = dip_masks.image(r['source_id'],s,r,c,p,w,archive,pins)
        ctrl = {k:np.array(z) for k,z in archive['details'][str(s)]['controls'].items()}
        row,_ = repeat_images.one(a,v,ctrl,w,min(.39*p,max(.75,2.5*w)))
        assert np.isclose(row['pc4_ppm'],v['pc4_ppm'],atol=.001,rtol=1.e-6)
        for half in WINDOWS:
            for mask in MASKS:
                for images in [False,True]:
                    results.extend(measure(v,lc[s],a,clocks,ctrl['time'],mask,half,images))
    return results

def run(smoke,quick):
    assert smoke or not quick
    place = OUT/('smoke/deep_eclipses' if smoke else 'deep_eclipses')
    place.mkdir(parents=True,exist_ok=True)
    dest = place if smoke else CAT
    pins = {}
    pin(pins,CAT/'repeated.csv')
    events = list(records(CAT/'repeated.csv'))
    dimmings,rows,groups = [],[],defaultdict(list)
    for tic,tests in DIPS.items():
        selected = [r for r in events if r['tic_id']==tic]
        assert selected and len({r['source_id'] for r in selected})==1
        lc = series(selected[0],pins)
        ephemerides = []
        for key,params in tests.items():
            meta = dict(tic_id=tic,source_id=selected[0]['source_id'])
            partial = clock(meta,lc,key,params)
            ephemerides.append((partial[0]['t0_btjd'],partial[0]['period_days']))
            dimmings.extend(partial)
            print(tic,key,*ephemerides[-1],len(partial),'full',sum(q['full'] for q in partial),
                  'depth ppm',np.median([q['depth_ppm'] for q in partial]),flush=True)
        if quick or tic!='398879802':
            continue
        for r in selected:
            recent = checks(r,lc,ephemerides,pins)
            rows.extend(recent)
            for q in recent:
                groups[tuple(q[k] for k in ('event_id','mask','half','estimator'))].append(q)
            print(r['event_id'],len(recent),sum(q['usable'] for q in recent),flush=True)
    totals = []
    for (key,mask,half,method),values in groups.items():
        good = [q for q in values if q['usable']]
        z = summary(good)
        meta = {k:values[0][k] for k in ('tic_id','source_id','event_id','mask','half','estimator')}
        totals.append(dict(meta,attempted=len(values),**z))
        if np.isclose(mask,.36) and half==1.2:
            print(key.split('_')[1],method,z['n'],*[round(z[k],2) for k in ('ppm','err','snr','other_snr')],flush=True)
    files = {}
    for fn,data in [('deep_eclipses.csv',dimmings),('eclipse_wings.csv',totals),('eclipse_trials.csv.gz',rows)]:
        write(dest/fn,clean(data))
        files[fn] = sha(dest/fn)
    stats = dict(stars=len(DIPS),dips=len(dimmings),tests=len(totals),checks=len(rows),
                 usable=sum(q['usable'] for q in rows),full_dips=sum(q['full'] for q in dimmings))
    dump(place/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--quick',action='store_true')
    run(**vars(cli.parse_args()))

"""Compare QLP and image photometry on the very same exposures.

Use the TIC 140968070 positive repeat clock and the original four control
clocks. The native time grid is the one used for image discovery. Estimate
the integer cadence lag from high-frequency fluctuations throughout the
series, outside any assessment of a particular event. Require unique
nearest matches and a correlation peak at the chosen lag. Compare the image, joint stellar fit and QLP
measurements, with two additional QLP fits using the image-derived
nuisance terms. Estimate paired differences from off-event
positions on the common grid. Never treat the products as independent.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from scripts.pixels.tic52869343 import mad

from . import CAT,OUT,ROOT,sha,load,dump
from . import lens_curve as lc,lens_search as ls,pipeline_photometry as ph
from .catalog import write
from .census import source
from .epoch_checks import pin,ASTEROID

TIC='140968070'
METHODS=('image','image_pc','sap','corrected','sap_pc','corrected_pc','separate_pc')
PAIRS=(('image_pc','sap'),('image_pc','corrected'),('image_pc','image'),
       ('image','sap'),('sap','corrected'),('image_pc','sap_pc'),('image_pc','corrected_pc'))


def variations(y):
    z=np.diff(y)
    a=4.*np.median(np.abs(z))
    return np.clip(z,-a,a)


def offset(t,u,values,other,cad):
    """Estimate relative timestamps without consulting the pulse clock."""
    trials=[]
    for lag in range(-3,4):
        y=u-lag*cad
        j=np.searchsorted(y,t).clip(1,len(y)-1)
        j-=(abs(y[j-1]-t)<abs(y[j]-t)).astype(int)
        keep=np.flatnonzero(abs(y[j]-t)<.49*cad)
        dest=j[keep]
        if len(keep)<50 or not np.all(np.diff(dest)>0):
            continue
        a=variations(values[keep])
        b=variations(other[dest])
        if not (np.std(a)>0. and np.std(b)>0.):
            continue
        trials.append((float(np.corrcoef(a,b)[0,1]),lag,keep,dest))
    if len(trials)<2:
        raise ValueError('insufficient overlap')
    trials.sort(key=lambda r:-r[0])
    peak,lag,left,right=trials[0]
    if peak<.1 or peak-trials[1][0]<.05:
        raise ValueError('uncertain alignment')
    return left,right,dict(alignment=lag,correlation=peak,next_correlation=trials[1][0],
                           offset_s=np.median(u[right]-t[left])*86400.,
                           max_s=np.max(abs(u[right]-t[left]))*86400.)


def comparison(x,y,when,w):
    assert np.allclose(x.center,y.center,rtol=0.,atol=1.e-9)
    ok=np.flatnonzero(abs(x.center-when)>w*1.5)
    assert len(ok)>40
    delta=(x.y[ok]-y.y[ok])/np.hypot(x.error[ok],y.error[ok])
    typical=np.median(delta)
    spread=mad(delta)
    assert np.isfinite(spread) and spread>0.
    return dict(comparisons=len(ok),bias=typical,scatter=spread)


def match(pair):
    r,clock,img,asteroid,path=pair
    sector=int(r['sector'])
    with np.load(path) as f:
        raw=f[r['sector']]
    assert len(raw)==int(img['n'])
    cad=float(img['cadence_days'])
    (_,t,sap),(_,u,corrected)=ph.data(r,asteroid)
    v,a,b=np.intersect1d(t,u,assume_unique=True,return_indices=True)
    assert len(v)>50
    ref=dict(clock,sector=sector,cadence_days=cad,archive=len(v),image=len(raw))
    try:
        i,j,info=offset(raw[:,0],v,raw[:,1],sap[a],cad)
    except ValueError as exc:
        return dict(ref,status=str(exc),common=0,cycles=0),[],[]
    x=raw[i,0]
    pc=raw[i,3:]
    y=dict(image=raw[i,1],image_pc=raw[i,1],sap=sap[a[j]],corrected=corrected[b[j]],
           sap_pc=sap[a[j]],corrected_pc=corrected[b[j]],separate_pc=raw[i,2])
    c,p,w,impact=[float(clock[k]) for k in ph.PARAMS]
    mu=np.sqrt(1.-impact**2)
    nmin=int(np.ceil((x[0]-c-.5*(w+cad))/p))
    nmax=int(np.floor((x[-1]-c+.5*(w+cad))/p))
    ns=range(nmin,nmax+1)
    registration=dict(ref,**info,status='aligned',common=len(x),cycles=len(ns),first=x[0],last=x[-1])
    if not ns:
        return registration,[],[]
    grids={}
    for kind in METHODS:
        vector=y[kind]
        terms=pc if kind.endswith('_pc') else np.empty((len(x),0))
        curve,_=lc.make(np.column_stack((x,vector,vector,terms)),cad)
        grids[kind]=lc.map_times(curve,sector,w,mu,p)
    events=[]
    differences=[]
    for n in ns:
        t=c+p*n
        base=dict(clock,sector=sector,cycle=n,btjd=t)
        cells={}
        for name,g in grids.items():
            result=lc.exact(g,t) if g is not None else dict(status='no comparison')
            cells[name]=dict(base,method=name,**result)
            events.append(cells[name])
        for left,right in PAIRS:
            a,b=cells[left],cells[right]
            q=dict(base,method=left+'-'+right,left=left,right=right)
            if a['status']!='measured' or b['status']!='measured':
                differences.append(dict(q,status='gap'))
                continue
            cal=comparison(grids[left],grids[right],t,w)
            nominal=np.hypot(a['error'],b['error'])
            observed=a['ppm']-b['ppm']
            height=observed-nominal*cal['bias']
            error=nominal*cal['scatter']
            differences.append(dict(q,**cal,raw_ppm=observed,scale=nominal,status='measured',
                                    ppm=height,error=error,z=height/error))
    return registration,events,differences


def jobs(pins,preview):
    def folder(key):
        return OUT/'smoke'/('pipeline_'+key) if preview else CAT
    clocks={r['tic_id']:r for r in source(folder('photometry')/'pipeline_timing.csv.gz',pins)}
    selected={r['tic_id'] for r in source(CAT/'controls.csv',pins)}|{TIC}
    rates={(r['tic_id'],r['sector']):r for r in source(CAT/'opportunity_rates.csv.gz',pins)
           if r['tic_id'] in selected}
    pin(pins,ASTEROID)
    asteroid=float(load(ASTEROID)['center_btjd'])
    paths={}
    for r in source(folder('data')/'pipeline_products.csv',pins):
        tic=r['tic_id']
        if r['provenance']!='QLP' or tic not in selected:
            continue
        if tic not in paths:
            paths[tic]=OUT/'opportunity_rates'/'series'/(r['source_id']+'.npz')
            pin(pins,paths[tic])
        q=rates[tic,r['sector']]
        assert q['status']=='measured' and clocks[tic]['source_id']==q['source_id']==r['source_id']
        pin(pins,ROOT/r['path'],r['sha256'])
        yield r,clocks[tic],q,asteroid,paths[tic]
    assert selected==set(paths)


def run(smoke,preview,workers):
    assert not preview or smoke
    pins={}
    tasks=list(jobs(pins,preview))
    root=(OUT/'smoke' if smoke else OUT)/'pipeline_common'
    root.mkdir(exist_ok=True,parents=True)
    alignments=[]
    fits=[]
    diffs=[]
    with ProcessPoolExecutor(workers) as pool:
        for r,events,d in pool.map(match,tasks):
            alignments.append(r)
            fits.extend(events)
            diffs.extend(d)
            if len(alignments)%20==0:
                print(len(alignments),len(fits),len(diffs),flush=True)
    groups=defaultdict(list)
    for r in fits+diffs:
        groups[r['tic_id'],r['method']].append(r)
    totals=[]
    for (tic,method),events in sorted(groups.items()):
        seen=[q for q in events if q['status']=='measured']
        assert len({q['cycle'] for q in seen})==len(seen)
        totals.append(dict(tic_id=tic,source_id=events[0]['source_id'],method=method,visits=len(events),
                           cycles=' '.join(str(q['cycle']) for q in seen),
                           observed=' '.join(str(q['sector']) for q in seen),**ls.heights(events,1)))
    files={}
    for name,rows in [('alignment',alignments),('overlap',fits),('difference',diffs),('common',totals)]:
        path=(root if smoke else CAT)/('pipeline_'+name+'.csv.gz')
        write(path,clean(rows))
        files[path.name]=sha(path)
    stats=dict(stars=len({v['tic_id'] for v in alignments}),sectors=len(alignments),
               alignment=Counter(q['status'] for q in alignments),samples=sum(q['common'] for q in alignments),
               fits=len(fits),differences=len(diffs),status=Counter(q['status'] for q in fits),groups=len(totals))
    dump(root/'checks.json',dict(files=files,inputs=pins,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))

"""A local, two-parameter Gaia clock check for long-period photometric leads.

The comparison is conditional on examining an already selected source. It
uses an approximate local Gaia covariance. Neighbor contamination, activity
and the original target-selection process are not simulated.
"""
import argparse
from collections import defaultdict
import numpy as np
from scripts.pixels.tic52869343 import contrast,mad
from scripts.search.selection3_review import clean,write_table
from . import OUT,ROOT,load,dump,sha
from .roster import records
from .repeat_test import reductions,images

LABELS=['PRF_mask','PRF_q0','TESS-SPOC_PDC','QLP_corrected']


def statistics(series,c,p,w):
    """Precompute a contrast grid at no more than five percent of the pulse width."""
    s,product,t,f,cad,quality=series
    half=max(.75,w*2.5)
    step=min(w/20,.0125)
    centers=np.arange(t[0],t[-1],step)
    numerator=np.zeros(len(centers))
    inverse=np.zeros(len(centers))
    for i,tc in enumerate(centers):
        m,_=contrast(t,tc,cad,w,half)
        if m is not None:
            inverse[i]=1./m.norm**2
            numerator[i]=inverse[i]*(m.w@f[m.sl])
    ok=inverse>0
    phase=abs((centers-c+p*.25)%(p*.5)-p*.25)
    use=ok&(phase>half+w/2)
    if use.sum()<80:
        return None
    sigma=mad(numerator[use]/np.sqrt(inverse[use]))
    if not sigma>0:
        return None
    return dict(sector=s,product=product,t=centers,step=step,sigma=sigma,
                weight=inverse/sigma**2,weighted=numerator/sigma**2)


def ellipse(center,period,covariance,nrad):
    """Uniform grid in whitened orbital period and reference time."""
    scale=np.linspace(-4.,4.,2*nrad+1)
    xy=np.column_stack([x.ravel() for x in np.meshgrid(scale,scale)])
    xy=xy[np.sum(xy**2,axis=1)<=16]
    delta=np.linalg.cholesky(covariance)@xy.T
    p,t=delta+np.array([period,center])[:,None]
    return p,t,np.sum(xy**2,axis=1)


def gather(visit,p,t,offsets):
    """Use the only possible center in each sector. Avoid interpolation across gaps."""
    assert np.ptp(visit['t'])+2*visit['step']<np.min(p)
    ref=(visit['t'][0]+visit['t'][-1])/2
    phase=(t-ref)/p+np.asarray(offsets)[:,None]
    ctr=ref+(phase-np.rint(phase))*p
    idx=np.rint((ctr-visit['t'][0])/visit['step']).astype(int)
    ok=(idx>=0)&(idx<len(visit['t']))
    take=np.where(ok,idx,0)
    z=np.where(ok,visit['weighted'][take],0.)
    b=np.where(ok,visit['weight'][take],0.)
    return z,b,ctr


def profile(data,p,tc,penalty,offsets):
    aa,bb=np.zeros((2,len(offsets),len(p)))
    n=np.zeros_like(aa,dtype=int)
    for r,shift in zip(data,offsets.T,strict=True):
        u,v,_=gather(r,p,tc,shift)
        aa+=u
        bb+=v
        n+=v>0.
    z=np.divide(aa,np.sqrt(bb),out=np.zeros_like(bb),where=bb>0)
    positive=np.where(n>=4,np.maximum(z,0.)**2-penalty,-np.inf)
    negative=np.where(n>=4,np.minimum(z,0.)**2-penalty,-np.inf)
    return aa,bb,n,positive,negative


def result(data,p,c,penalty,shifts):
    a,b,n,r,s=profile(data,p,c,penalty,np.zeros((1,len(data))))
    assert np.any(np.isfinite(r))
    surface=dict(score_pos=r[0],score_neg=s[0],a=a[0],b=b[0],n=n[0])
    peaks={}
    for sign,power in [('positive',r),('negative',s)]:
        i=int(np.argmax(power[0]))
        err=b[0,i]**-.5
        peaks[sign]=dict(period=p[i],center=c[i],n=n[0,i],height=a[0,i]/b[0,i],
                         error=err,snr=a[0,i]*err,gaia_penalty=penalty[i],
                         score=power[0,i])
    for label,offsets in shifts.items():
        maxima=[]
        for i in range(0,len(offsets),32):
            *_,pos,neg=profile(data,p,c,penalty,offsets[i:i+32])
            maxima.extend(zip(np.max(pos,axis=1),np.max(neg,axis=1)))
        u=np.array(maxima)
        surface[label]=u
        for j,sign in enumerate(['positive','negative']):
            good=np.isfinite(u[:,j])
            peaks[sign][label]=dict(n=sum(good),ge=sum(u[good,j]>=peaks[sign]['score']),
                       percentiles=np.percentile(u[good,j],[50,90,95,99]).tolist())
    return peaks,surface



def consensus(fields,p,c,penalty,draws,sid):
    """The weakest support at each shared clock, with identical shifts per exposure."""
    products=['PRF_mask','TESS-SPOC_PDC','QLP_corrected']
    sectors=sorted({v['sector'] for label in products for v in fields[label]})
    index={label:[sectors.index(v['sector']) for v in fields[label]] for label in products}
    def all_products(offsets):
        plus,minus=[],[]
        for label in products:
            _,_,_,a,b=profile(fields[label],p,c,penalty,offsets[:,index[label]])
            plus.append(a)
            minus.append(b)
        return np.min(plus,axis=0),np.min(minus,axis=0)
    pos,neg=all_products(np.zeros((1,len(sectors))))
    rng=np.random.default_rng([int(sid),20261223,433])
    peaks={}
    store={}
    for sign,values in [('positive',pos),('negative',neg)]:
        assert np.isfinite(values).any()
        i=int(np.argmax(values[0]))
        info=dict(score=values[0,i],period=p[i],center=c[i],gaia_penalty=penalty[i])
        info['products']={}
        for k in products:
            a,b,n,_,_=profile(fields[k],p[i:i+1],c[i:i+1],penalty[i:i+1],np.zeros((1,len(fields[k]))))
            info['products'][k]=dict(height=a[0,0]/b[0,0],err=b[0,0]**-.5,n=n[0,0],
                                    snr=a[0,0]/np.sqrt(b[0,0]))
        peaks[sign]=info
        store['consensus_'+sign]=values[0]
    for label,x in [('common',np.repeat(rng.random((draws,1)),len(sectors),axis=1)),
                    ('independent',rng.random((draws,len(sectors))))]:
        top=[]
        for i in range(0,draws,32):
            a,b=all_products(x[i:i+32])
            top.extend(zip(np.max(a,axis=1),np.max(b,axis=1)))
        maxima=np.array(top)
        store['consensus_'+label]=maxima
        for j,sign in enumerate(('positive','negative')):
            ok=np.isfinite(maxima[:,j])
            peaks[sign][label]=dict(n=sum(ok),ge=sum(maxima[ok,j]>=peaks[sign]['score']),
                                      percentiles=np.percentile(maxima[ok,j],[50,90,95,99]).tolist())
    print('Common clock',clean(peaks),flush=True)
    return peaks,store


def evaluate(sid,draws,nrad,smoke):
    key=sid+'_periodic'
    record=load(OUT/'prf'/key/'result.json')
    orbit=load(OUT/'gaia_checks'/(key+'.json'))['valid']['fits']['free']
    c0=orbit['t0_btjd']
    p0=orbit['theta'][0]
    w=record['width']
    assert p0>35 and w>0
    cov=np.array(orbit['epoch_period_covariance'])
    p,c,penalty=ellipse(c0,p0,cov,nrad)
    dest=OUT/('smoke/clock_scan' if smoke else 'clock_scan')/sid
    dest.mkdir(exist_ok=True,parents=True)
    fields=defaultdict(list)
    def add(d):
        if d[1] not in LABELS:
            return
        f=statistics(d,c0,p0,w)
        if f:
            fields[d[1]].append(f)
    folder=OUT/'variants'/sid
    path=folder/'products.csv'
    assert sha(path)==load(folder/'receipt.json')['sha256']
    for r in records(path):
        if r['provenance'] in ('TESS-SPOC','QLP'):
            for s in reductions(r):
                add(s)
    for s in images(OUT/'imaging'/sid,record):
        add(s)
    output={}
    surfaces=dict(period=p,center=c,penalty=penalty)
    best_cycles=[]
    gaia_cycles=[]
    for name in LABELS:
        data=sorted(fields[name],key=lambda r:r['sector'])
        assert len(data)==len({r['sector'] for r in data}) and len(data)>=4
        rng=np.random.default_rng([int(sid),20261223,433])
        # Uniform orbit-phase rotation keeps period coherence across sectors.
        # Independent rotations intentionally break that coherence.
        shifts=dict(common=np.repeat(rng.random((draws,1)),len(data),axis=1),
                    independent=rng.random((draws,len(data))))
        peaks,surface=result(data,p,c,penalty,shifts)
        output[name]=peaks
        for field,arr in surface.items():
            surfaces[name+'_'+field]=arr
        top=peaks['positive']
        print(name,round(top['score'],3),top['n'],round(top['height'],1),
              round(top['snr'],2),round(top['gaia_penalty'],2),top['common']['ge'],
              top['independent']['ge'],flush=True)
        for stream,d,ep in [(best_cycles,top['period'],top['center']),(gaia_cycles,p0,c0)]:
            for r in data:
                a,b,t=gather(r,np.array([d]),np.array([ep]),[0.])
                if b[0,0]>0:
                    stream.append(dict(product=name,sector=r['sector'],center=t[0,0],
                         ppm=a[0,0]/b[0,0],err=b[0,0]**-.5))
    shared,extra=consensus(fields,p,c,penalty,draws,sid)
    surfaces.update(extra)
    surfaces_path=dest/'profiles.npz'
    np.savez_compressed(surfaces_path,**surfaces)
    write_table(dest/'best.csv',clean(best_cycles))
    write_table(dest/'gaia.csv',clean(gaia_cycles))
    dump(dest/'results.json',clean(dict(source_id=sid,tic_id=record['tic_id'],period0=p0,center0=c0,
          width=w,covariance=cov.tolist(),draws=draws,points=len(p),profiles_sha256=sha(surfaces_path),peaks=output,shared=shared)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source')
    cli.add_argument('--draws',type=int,default=2000)
    cli.add_argument('--nrad',type=int,default=20)
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    evaluate(args.source,args.draws,args.nrad,args.smoke)

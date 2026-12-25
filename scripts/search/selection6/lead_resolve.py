"""Test the sensitivity of the ground-based neighbor photometry.

Inject the changes suggested by the TESS rates under a fixed Gaia RP
scaling. Include positional and PSF-width errors, and copies of measured
comparison-star profiles from the same image. Compare to a separate
resampling of nearby matched nights which shares the priority of each
night across all exposures that use it. These checks do not measure the
original TESS target, which is saturated in the ZTF images.
"""
import argparse
from collections import Counter,defaultdict
from copy import copy

import numpy as np
from astropy.io import fits
from scipy.ndimage import shift

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import lead_neighbor as scene,neighbor_psf as psf
from .catalog import write
from .census import source

SHIFTS=(('fit',0.,0.,1.),('xminus',-.2,0.,1.),('xplus',.2,0.,1.),
        ('yminus',0.,-.2,1.),('yplus',0.,.2,1.),('narrow',0.,0.,.9),('broad',0.,0.,1.1))
SEED=724612
TRIALS=16383


def stamp(source,target,reference):
    """Shift one observed star to the neighbor's subpixel phase.

    Remove a fitted local sky. Normalize to its own observed PSF count
    rate so the empirical injection uses the comparison-star flux scale.
    """
    r=source.r
    keep=(r>4.3)&(r<6.)&source.usable
    X=np.stack([np.ones_like(r),source.x,source.y],axis=2)
    coef=np.linalg.lstsq(X[keep],source.z[keep],rcond=None)[0]
    z=np.where(source.usable,source.z-X@coef,0.)/reference
    du=(source.x[6,6]-target.x[6,6],source.y[6,6]-target.y[6,6])
    return shift(z,du[::-1],order=3,mode='constant',cval=0.)


def copies(a,position,par,references):
    b=a.patches[position]
    for name,dx,dy,factor in SHIFTS:
        alt=par.copy()
        alt[:2]+=[dx,dy]
        alt[2]*=factor
        yield name,psf.profile(b.x,b.y,alt),0
    choices=[]
    for j in references:
        r=psf.measure(a,j,par,'halo')
        if r is None or r['rate']<40.*r['error']:
            continue
        p=stamp(a.patches[j],b,r['rate'])
        choices.append(p)
    assert len(choices)>0
    yield 'observed',np.mean(choices,axis=0),len(choices)


def recover(a,position,par,template,signal):
    """Measure the pixel response with and without the injected neighbor."""
    q=psf.measure(a,position,par,'halo')
    test=copy(a)
    b=copy(a.patches[position])
    test.patches={position:b}
    b.z=b.z+signal*template
    v=psf.measure(test,position,par,'halo')
    assert q['pixels']==v['pixels']
    return q['rate'],(v['rate']-q['rate'])/signal


def exposure(r,image,par,profiles,fraction):
    norm=float(r['normalization'])
    h=float(r['weight'])
    scale=float(r['correction'])*10.**(.4*(image.zp-26.))
    signal=h*fraction*norm*scale
    assert signal>0.
    for name,profile,count in profiles:
        rate,response=recover(image,int(r['position']),par,profile,signal)
        assert np.isclose(rate,float(r['flux'])*scale)
        yield dict(pid=r['pid'],night=r['night'],model=name,weight=h,templates=count,
                   counts=signal,fraction=fraction,input_change=h*fraction,
                   recovery=response,output_change=h*fraction*response)


def reductions(visits,changes,fraction):
    count=Counter(r['night'] for r in visits)
    power=sum(float(v['weight'])**2/count[v['night']] for v in visits)
    w=np.array([float(v['weight'])/count[v['night']]/power for v in visits])
    rows=[]
    for mode in [q[0] for q in SHIFTS]+['observed']:
        gain=w@np.array([changes[r['pid'],mode]['output_change'] for r in visits])
        rows.append(dict(model=mode,n=len(visits),nights=len(count),level=fraction,output=gain,
                    recovery=gain/fraction))
    return w,rows


def null(visits,w,flux,frames,trials,seed):
    # A single random priority per distinct comparison night for a whole
    # replicate. Thus repeated use of an exposure and overlapping sets of
    # control nights are not treated as independent draws.
    nights=sorted({frames[pid]['night'] for v in visits for pid in v['reference'].split()})
    ranks={k:j for j,k in enumerate(nights)}
    rng=np.random.default_rng(seed)
    priority=rng.random((trials,len(nights)))
    result=np.zeros(trials)
    for weight,r in zip(w,visits,strict=True):
        refs=r['reference'].split()
        cols=[ranks[frames[pid]['night']] for pid in refs]
        assert len(cols)==len(set(cols))>=4
        q=np.argmin(priority[:,cols],axis=1)
        values=np.array([flux[pid] for pid in refs])
        # Replace the exposure with one matched observation and compare
        # it to the remaining ones in its list. Centered by construction.
        y=(len(values)*values[q]-np.sum(values))/(len(values)-1.)
        result+=weight*y/float(r['normalization'])
    return result


def run(smoke,preview,trials):
    assert smoke or (not preview and trials==TRIALS)
    root=(OUT/'smoke' if smoke else OUT)/'lead_resolve'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    clocks,orders,scales,tasks=scene.read(preview,pins)
    folder=OUT/'smoke/lead_neighbor' if preview else CAT
    def table(key):
        return list(source(folder/('lead_neighbor_'+key+'.csv.gz'),pins))
    details=table('visits')
    controls=table('calibrated')
    frames={r['pid']:r for r in table('images')}
    selected=defaultdict(list)
    for v in details:
        if v['method']=='halo' and v['position'] in ('1','2'):
            key=int(v['position']),v['clock'],v['filter']
            selected[key].append(v)
    wanted={v['pid'] for rows in selected.values() for v in rows}
    images={}
    for file,r,stars in tasks:
        pid=str(r['pid'])
        if pid not in wanted:
            continue
        with fits.open(file) as hd:
            image=psf.field(hd[0].data,stars,hd[0].header)
        par,refs,mad,outlier=psf.calibrate(image)
        images[pid]=(image,par,refs)
    result=[]
    pulses=[]
    summary=[]
    arrays={}
    for j,(tags,visits) in enumerate(sorted(selected.items())):
        position,clock,band=tags
        meta=dict(position=position,member=visits[0]['member'],clock=clock,filter=band)
        level,error=scales[position,clock]
        entries={}
        for r in visits:
            a,par,refs=images[r['pid']]
            for line in exposure(r,a,par,copies(a,position,par,refs),level):
                entries[r['pid'],line['model']]=line
                pulses.append(dict(meta,**line))
        w,scores=reductions(visits,entries,level)
        result.extend(dict(meta,**q) for q in scores)
        flux={v['pid']:float(v['flux']) for v in controls if int(v['position'])==position
              and v['method']=='halo' and v['filter']==band}
        observed=w@np.array([float(r['fraction']) for r in visits])
        values=null(visits,w,flux,frames,trials,SEED+j)
        key=f'{position}.{clock}.{band}'
        arrays[key]=values
        score=next(v['output'] for v in scores if v['model']=='observed')
        lo,med,hi=np.quantile(values,[.025,.50,.975])
        info=dict(meta,draws=trials,seed=SEED+j,measured=observed,level=level,level_error=error,
                   n=scores[0]['n'],nights=scores[0]['nights'],empirical=score,
                   fraction=score/level,low=min(x['recovery'] for x in scores),high=max(x['recovery'] for x in scores),
                   q025=lo,q50=med,q975=hi,scatter=np.std(values),observed_ge=sum(values>=observed),
                   injection_le=sum(values+score<=observed),half_le=sum(values+.5*score<=observed))
        summary.append(info)
        print(key,len(visits),info['nights'],*(round(info[k],4) for k in
               'measured level empirical low high scatter q025 q975'.split()),
               info['injection_le'],info['half_le'],flush=True)
    files={}
    for name,rows in [('tests',result),('injections',pulses),('summary',summary)]:
        file=(root if smoke else CAT)/('lead_resolve_'+name+'.csv.gz')
        write(file,clean(rows))
        files[file.name]=sha(file)
    file=root/'repeats.npz'
    np.savez_compressed(file,**arrays)
    files[file.name]=sha(file)
    stats=dict(images=len(images),neighbors=len({v['member'] for v in summary}),cases=len(summary),
               trials=trials,tests=len(result),injections=len(pulses))
    dump(root/'checks.json',dict(summary=stats,files=files,inputs=pins,seed=SEED))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))

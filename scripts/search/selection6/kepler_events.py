"""Blind local pulse search on archival Kepler and K2 observations.

Follow the original six-width local filter in each program section. Use
quality zero and the same samples for both sources of flux. Find peaks on
the corrected series, measure both signs, and retain an aperture contrast,
the influence of the most favorable sample and two-sided shape checks.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import find_peaks

from scripts.common.pulse_search import DURATIONS,fit_pulse,robust_sigma,template
from scripts.search.selection3_review import clean
from . import OUT,CAT,sha,dump
from . import fast,kepler_light as kl
from .catalog import write
from .epoch_checks import pin


THRESHOLD=5.


def measure(t,x,c,w,cad,scatter):
    fit=fit_pulse(t,x,c,w,bin_days=cad)
    if not fit:
        return {}
    h=fit['half_window']
    m=abs(t-c)<h
    z=(t[m]-c)/h
    y=x[m]-np.polynomial.polynomial.polyval(z,fit['baseline'])
    shape=template(t[m],c,w)
    a=shape>0
    u=(t[m]-c)/w
    sign=np.sign(fit['amplitude_ppm'])
    b=sign*y[a]*1.e6
    wgt=shape[a]
    high=np.argmax(b*wgt)
    keep=np.arange(len(b))!=high
    drop=wgt[keep]@b[keep]/(wgt[keep]@wgt[keep])
    peak=fit['amplitude_ppm']
    noise=fit['noise_ppm']
    reduced=np.sum(((b-abs(peak)*wgt)/noise)**2)/(len(b)-1)
    # Keep a free estimate in the two neighboring equal-width windows.
    levels=[]
    for k in (-1.,1.):
        group=abs(u-k)<=.5
        if group.sum()>=3:
            levels.append(sign*np.median(y[group])*1.e6)
    fields=dict(amplitude_ppm=peak,error_ppm=fit['error_ppm']*scatter,noise_ppm=noise,
                local_snr=fit['local_snr'],z=fit['local_snr']/scatter,scale=scatter,
                samples=len(b),same=np.sum(b>0.),peak_sample=b[high],drop_sample=drop,
                reduced=reduced)
    if len(levels)==2:
        fields.update(left=levels[0],right=levels[1],contrast=np.median(b)-max(levels))
    return fields


def found(t,y,widths,cad,threshold):
    a=np.arange(t.min()+1.,t.max()-1.,cad)
    peaks=[]
    ref=[]
    for width in widths:
        if not len(a):
            continue
        z=fast.scan(t,y,a,width,cad)
        scale=max(1.,robust_sigma(z))
        ref.append(dict(width=width,grid=len(a),valid=np.isfinite(z).sum(),scale=scale))
        z/=scale
        for sign in (1,-1):
            m=sign*z
            where,_=find_peaks(np.where(np.isfinite(m),m,-1.e9),height=threshold-1.e-7,
                               distance=max(1.,width*.5/cad))
            for j in where:
                peaks.append((m[j],a[j],width,sign,scale))
    selected={1:[],-1:[]}
    result=[]
    for score,c,w,s,h in sorted(peaks,key=lambda q:-q[0]):
        if any(abs(c-a)<max(w,b)/2 for a,b in selected[s]):
            continue
        details=measure(t,y,c,w,cad,h)
        if not details or s*details['z']<threshold:
            continue
        delta=s*details['z']-score
        result.append(dict(center_btjd=c,duration_days=w,sign=s,grid_delta=delta,**details))
        selected[s].append((c,w))
    return result,ref


def inspect(job):
    star,file,groups=job
    prefix={k:star[k] for k in ('source_id','tic_id','mission','number','reference','no_nss_solution',
                                 'new_source','total_sectors','flag_bits')}
    raw=kl.read(file,groups,True)
    entries=[]
    scales=[]
    for j,data in raw.items():
        t,cad=data['time'],data['cad']
        x,y=(data[k]/np.median(data[k])-1. for k in ('pdc','sap'))
        tests,noise=found(t,x,DURATIONS,cad,THRESHOLD)
        by_width={}
        for w in {q['duration_days'] for q in tests}:
            g=np.arange(t.min()+1.,t.max()-1.,cad)
            by_width[w]=max(1.,robust_sigma(fast.scan(t,y,g,w,cad)))
        for q in noise:
            scales.append(dict(prefix,section=j,sap_scale=by_width.get(q['width']),**q))
        for r in tests:
            s,c,w=map(r.get,('sign','center_btjd','duration_days'))
            extra=measure(t,y,c,w,cad,by_width[w])
            row=dict(prefix,section=j,event=star['source_id']+'.ke'+str(len(entries)+1),**r)
            row.update({'sap_'+k:v for k,v in extra.items()})
            # Correction and aperture photometry reuse the same images.
            paired=s*extra.get('z',0.)>=2.
            stable=r['drop_sample']>=.5*abs(r['amplitude_ppm']) and r['same']>=.7*r['samples']
            crest=(r.get('contrast',-1.)>=.25*abs(r['amplitude_ppm']) and r['reduced']<=4.)
            row.update(paired=paired,stable=stable,crest=crest,supported=paired and stable and crest)
            entries.append(row)
    info=dict(prefix,sections=len(groups),trials=sum(z['grid'] for z in scales),
              valid=sum(z['valid'] for z in scales))
    for k,s in [('rise',1),('dip',-1)]:
        selected=[r for r in entries if r['sign']==s]
        info[k]=len(selected)
        info[k+'_supported']=sum(q['supported'] for q in selected)
        if selected:
            best=max(selected,key=lambda row:s*row['z'])
            info[k+'_event']=best['event']
            info[k+'_z']=best['z']
    return clean((info,scales,entries))


def run(smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    root=kl.archive('kepler_events',smoke)
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    pin(pins,OUT/'local_snr.so')
    tasks=list(kl.used(pins,preview))[:limit]
    print('Stars',len(tasks),flush=True)
    stars=[]
    scales=[]
    entries=[]
    with ProcessPoolExecutor(workers) as pool:
        for k,(q,g,ev) in enumerate(pool.map(inspect,tasks),1):
            stars.append(q)
            entries+=ev
            scales+=g
            if k%50==0:
                print(k,len(entries),flush=True)
    files={}
    for stem,group in [('local',stars),('scales',scales),('events',entries)]:
        dest=(root if smoke else CAT)/('kepler_'+stem+'.csv.gz')
        write(dest,group)
        files[dest.name]=sha(dest)
    total=lambda k:sum(r[k] for r in stars)
    summary=dict(stars=len(stars),groups=total('sections'),trials=total('trials'),valid=total('valid'),
                 events=len(entries),affected=len({r['source_id'] for r in entries}),rise=total('rise'),
                 dip=total('dip'),positive=total('rise_supported'),negative=total('dip_supported'),
                 largest_difference=max((abs(r['grid_delta']) for r in entries),default=0.))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=summary))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=5)
    run(**vars(cli.parse_args()))

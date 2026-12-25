"""Evaluate pulse shapes, consistency, eclipses and local control phases.

Work on read-only search and screening checkpoints. A promoted event needs
additional checks. No scalar here is a calibrated discovery significance.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

import numpy as np
from . import OUT, ROOT, BATCH, CONTROL, dump, load, sha
from .diagnose import sectors
from scripts.common.pulse_search import robust_sigma
from scripts.pixels.tic52869343 import contrast
from scripts.search.selection3_review import clean,write_table
from scripts.search.selection5_periodic import sidebands,summary

# The two single-pulse helpers resolve labels against the active batch here.
os.environ['GAIA_TESS_BATCH']=BATCH
from scripts.search import selection12_single_metrics as metrics, lc_lookalikes as profiles
os.environ['GAIA_TESS_BATCH']=BATCH

BASE=OUT


def phase(t,c,p):
    return (t-c+p/2)%p-p/2


def number(x,fallback=0.):
    return fallback if x is None or not np.isfinite(x) else float(x)


def alternates(data,c,p,w):
    """Exposure-integrated fits at a shorter baseline. No in-pulse clipping."""
    half=min(.4*p,max(.65,1.9*w))
    rows=[]
    binned=[]
    for t,y,s,dt in data:
        cycles=range(int(np.ceil((t[0]-c)/p)),int(np.floor((t[-1]-c)/p))+1)
        photon=robust_sigma(np.diff(y))/np.sqrt(2)
        if not photon>0:
            continue
        for n in cycles:
            tc=c+n*p
            m,_=contrast(t,tc,dt,w,half,2)
            if m is None:
                continue
            f=y[m.sl]
            v=m.w@f
            trend=m.base@np.linalg.lstsq(m.base,f-m.h*v,rcond=None)[0]
            res=f-trend
            oot=abs(m.dt)>.55*w
            noise=max(photon,robust_sigma(res[oot])) if oot.sum()>=6 else photon
            rows.append(dict(cycle=n,sector=s,amplitude_ppm=v*1.e6,error_ppm=noise*m.norm*1.e6))
            inside=abs(m.dt)<w/2
            v1=res[(m.dt<=0)&inside]
            v2=res[(m.dt>0)&inside]
            if not len(v1) or not len(v2):
                continue
            binned.append([np.mean(v1),np.mean(v2),noise*m.norm])
    res=summary(rows)
    if binned:
        a,b,err=np.array(binned).T
        for k,v in [('early',a),('late',b)]:
            res[k]=np.average(v,weights=err**-2)*1.e6
    return res


def eclipse(data,c,p,w):
    """Report deep negative excursions and repeated troughs in the full fold."""
    t,y=np.concatenate([(np.column_stack([t,f])) for t,f,_,_ in data]).T
    dt=phase(t,c,p)
    cyc=np.rint((t-c)/p).astype(int)
    scale=max(1.e-6,robust_sigma(y))
    # Preserve narrow eclipses by requiring consecutive depressed samples.
    deepest=0.
    deepest_dt=None
    near=0.
    for u,f,_,_ in data:
        if len(f)<3:
            continue
        v=phase(u[1:-1],c,p)
        trough=np.median(f)-np.maximum.reduce([f[:-2],f[1:-1],f[2:]])
        ix=np.argmax(trough)
        if trough[ix]>deepest:
            deepest,deepest_dt=trough[ix],v[ix]
        near=max(near,np.max(trough[abs(v)<3*w],initial=0))
    noise=np.median([robust_sigma(np.diff(f))/np.sqrt(2) for t,f,s,dt in data])
    limit=max(.002,8*noise)
    low=y<-limit
    repeated=0.
    count=0
    if low.sum()>=6:
        # Use all samples, including the bright ones, in bin medians.
        step=min(max(.025,w/4),.15,p/32)
        for shift in (0,.5):
            ib=np.floor(dt/step+shift).astype(int)
            lab,num=np.unique(ib[low],return_counts=True)
            for j in lab[num>=4]:
                use=ib==j
                m=len(np.unique(cyc[use & low]))
                if m>=2:
                    amp=-np.median(y[use])
                    if amp>repeated:
                        repeated,count=amp,m
    return dict(noise_ppm=noise*1.e6,spread_ppm=scale*1.e6,deepest_ppm=deepest*1.e6,
                deepest_dt=deepest_dt,nearby_dip_ppm=near*1.e6,folded_dip_ppm=repeated*1.e6,
                dip_cycles=count,negative_flag=bool(repeated>limit or near>max(.004,12*noise)))


def repeated(t,event,series):
    p,c,w=event['period_days'],event['center_btjd'],event['duration_days']
    ext=event['expected_duration_days']
    data=[(z['time'],z['flux'],m['sector'],m['search_bin_days']) for m,z in series]
    r=eclipse(data,c,p,w)
    match=two=recheck=side_pass=False
    for key,width in [('',w),('pred_',ext)]:
        side,_=sidebands(data,p,c,width)
        alt=alternates(data,c,p,width)
        for label in ['n','positive','median_ppm','controls','ge','relative']:
            r[key+'side_'+label]=side.get(label)
        for label in ['cycles','positive','snr','ppm','err','other_snr','chi2dof','early','late']:
            r[key+'short_'+label]=alt.get(label)
        def val(name):
            return number(event.get(key+name))
        # Include two-cycle signals and shorter-baseline repeats. They cannot
        # inherit the three-cycle classification from the primary screen.
        ok=val('point_joint_scale')>0
        clean=val('cycles')>=2 and val('snr')>=4 and val('other_snr')>=2.5
        match|=ok and clean
        two|=ok and clean and val('cycles')==2
        side_ok=(side['n']>=3 and number(side.get('relative'))>=3
                 and side['positive']>=.70*side['n'] and side.get('ge',99)<=2)
        alt_ok=alt['cycles']>=2 and number(alt.get('snr'))>=4 and number(alt.get('other_snr'))>=2.5
        scale=number(alt.get('ppm'))-2*number(alt.get('err'))<=1.5*val('point_q995_ppm')
        side_pass|=side_ok
        recheck|=bool(alt_ok and scale and (ok or side_ok or event['timing_priority']))
    r.update(two_cycle=two,two_or_more=match,side_pass=side_pass,alternate_repeat=recheck)
    return r


def isolated(t,event,series):
    meta,z=next((m,d) for m,d in series if m['sector']==event['sector'])
    assert meta['label']==event['label']
    metrics.series=profiles.series=lambda label:z
    c,w=event['center_btjd'],event['duration_days']
    result=metrics.local(event)
    m=profiles.metrics(event['label'],c,w,event['search_bin_days'])
    result.update(looks=bool(profiles.passes(m)),**{'wing_'+k:v for k,v in (m or {}).items()})
    sig=number(event['raw_snr'])
    plausible=bool(event['geometry_draws'] and event['geometry_contact_fraction']
                   and number(event['raw_ppm'])-2*event['error_ppm']<=1.5*number(event['point_q995_ppm']))
    result['plausible']=plausible
    if event['inspect'] or result['looks'] or (sig>=5 and plausible):
        r=dict(product=meta['provenance'],ra_deg=t['ra'],dec_deg=t['dec'])
        path=ROOT/meta['path']
        assert sha(path)==meta['sha256'],path
        try:
            raw=profiles.native(r,path)
            fits=profiles.compare(raw,c,w)
            result.update(**fits,close_native=bool(fits and profiles.close_fit(fits)))
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            result['native_error']=repr(exc)
    background=max(abs(number(result.get('background_snr'))),abs(number(result.get('cx_snr'))),
                   abs(number(result.get('cy_snr'))))
    result['instrumental_flag']=bool(background>5)
    result['negative_flag']=bool(number(result.get('dip_ppm'))>max(4000.,3*number(event['raw_ppm'])))
    return result


def flags(event,r):
    if event['kind']=='single':
        shape=bool(r.get('close_native'))
        physical=r['plausible'] and number(event['raw_snr'])>=5
        stable=(number(r.get('prepared_snr'))>=5 and number(r.get('peak_share'),1.)<.55
                and number(event['raw_shape'],3.)<=2.0)
        support=(physical or event['photometric_priority']) and stable
        check=(support and (event['inspect'] or (shape and physical))) or (r['looks'] and shape)
        return dict(native_shape=shape,coherent=False,follow=bool(check),scale_ok=physical,
                    focus=bool(check and physical and (shape or r['looks'] or event['repeat_priority'])))
    phot=(event['shared'] or r['two_or_more'] or r['alternate_repeat'])
    support=r['side_pass'] or r['alternate_repeat'] or event['strong_repeat']
    both=event['timing_priority'] and support and event['scale_priority'] is not False
    phase=number(event.get('geometry_joint'))>0 or number(event.get('pred_geometry_joint'))>0
    control=int(event['source_id']) in CONTROL
    attention=phot or (both and (event['strong_repeat'] or phase)) or control
    strong=phot and support and (phase or event['timing_priority'])
    return dict(coherent=phot,scale_ok=bool(event['shared'] or r['two_or_more']),
                follow=bool(attention),focus=bool(control or (strong and not r['negative_flag'])))

def audit(sid):
    src=BASE/'screen/targets'/(sid+'.json')
    dest=BASE/'review/targets'/src.name
    digest=sha(src)
    if dest.exists() and load(dest)['input']==digest:
        return
    a=load(src)
    target=BASE/'targets'/src.name
    assert a['signature']==sha(target)
    t=load(target)
    series=[(r['sector'],z) for r,z in sectors(t,BASE)] if a['events'] else []
    checked=[]
    for event in a['events']:
        method=isolated if event['kind']=='single' else repeated
        r=method(t['match'],event,series)
        result=dict(event_id=event['event_id'],source_id=sid,tic_id=event['tic_id'],
                    kind=event['kind'],**r,**flags(event,r))
        checked.append(clean(result))
    dump(dest,dict(input=digest,measurements=checked))


def collect():
    dest=BASE/'review'
    expected=load(BASE/'screen/summary.json')
    sets={'single':[],'periodic':[],'stack':[]}
    inputs={}
    for path in sorted((dest/'targets').glob('*.json')):
        item=load(path)
        assert item['input']==sha(BASE/'screen/targets'/path.name)
        inputs[path.stem]=sha(path)
        for r in item['measurements']:
            sets[r['kind']].append(r)
    assert len(inputs)==expected['complete_targets']
    info={}
    for kind,rows in sets.items():
        assert len(rows)==len({r['event_id'] for r in rows})==expected[kind]['events']
        rows.sort(key=lambda r:(not r['focus'],not r['follow'],r['event_id']))
        info[kind]=dict(total=len(rows),follow=sum(r['follow'] for r in rows),
                        focus=sum(r['focus'] for r in rows),sources=len({r['source_id'] for r in rows if r['follow']}),
                        negative=sum(r['negative_flag'] for r in rows))
        write_table(dest/(kind+'.csv'),rows)
    dump(dest/'digests.json',inputs)
    dump(dest/'summary.json',info)
    print('Complete',info,flush=True)


def run(workers,watch=False,smoke=False):
    global BASE
    if smoke:
        BASE=OUT/'smoke'
    dest=BASE/'review'
    (dest/'targets').mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(metrics.__file__),Path(profiles.__file__),
           BASE/'screen/manifest.json',ROOT/'scripts/pixels/tic52869343.py',
           ROOT/'scripts/search/selection5_periodic.py',Path(__file__).with_name('diagnose.py')]
    state={str(f.relative_to(ROOT)):sha(f) for f in files}
    marker=dest/'manifest.json'
    if marker.exists():
        assert state==load(marker)
    else:
        dump(marker,state)
    done=set()
    with ProcessPoolExecutor(workers) as executor:
        while True:
            final=(BASE/'screen/summary.json').exists()
            todo=[p.stem for p in sorted((BASE/'screen/targets').glob('*.json')) if p.stem not in done]
            for j,_ in enumerate(executor.map(audit,todo,chunksize=4),1):
                if j%1000==0:
                    print('Checked',j+len(done),flush=True)
            done.update(todo)
            print('Checked',len(done),'new',len(todo),flush=True)
            if final:
                break
            if not watch:
                return
            time.sleep(120)
    collect()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

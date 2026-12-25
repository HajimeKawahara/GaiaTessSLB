"""Contemporaneous TESS image controls for selected rises and four known stars.

Select the nearest non-overlapping distinct stars imaged on the same
detector. Reapply the *same* TESS image filter at exactly the target
epochs and exactly the same off-epoch times. TESScut uses the same
time stamps on one CCD. Keep the response of the matched pulse in
electrons per second. Compare direct subtraction of the contemporaneous
median to fitting its coefficient outside the selected windows.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import re

import numpy as np
from astropy.io import fits
from scripts.pixels.tic52869343 import mad
from scripts.search.selection3_review import clean
from . import CAT,ROOT,OUT,sha,dump
from . import ccd,differential as diff,detector_inputs,prf,six_visits
from .census import BATCH,source
from .catalog import write
from .epoch_checks import pin

CASES={'382302753':'stack','255546835':'stack','353782850':'weak','332914134':'periodic',
       '7415956':'single','337181672':'single'}
MAX=40
MIN=6
METHODS=('native','pc4','pc8')


def tasks(pins,tic):
    detector_inputs.grid(pins)
    stars={r['source_id']:dict(source_id=r['source_id'],tic_id=r['tic_id'],ra=r['ra'],dec=r['dec'],
                              xyz=ccd.vector(r)) for r in source(CAT/'census.csv.gz',pins)}
    additional={(r['source_id'],int(r['sector'])):(int(r['camera']),int(r['ccd'])) for cat,_,_ in BATCH.values()
                for r in source(cat/'field_recovery.csv',pins) if r['status']=='measured'}
    covered=defaultdict(list)
    raw={}
    for r in source(CAT/'detector_sectors.csv.gz',pins):
        if r['status']!='measured':
            continue
        sid,s=r['source_id'],int(r['sector'])
        tag=re.search(r'tess-s(\d+)-(\d)-(\d)_',r['file'])
        if tag:
            assert int(tag[1])==s
            key=s,int(tag[2]),int(tag[3])
        else:
            key=(s,*additional[sid,s])
        u=dict(stars[sid],group=key,record=r)
        raw[sid,s]=u
        covered[key].append(u)
    positions={k:np.array([r['xyz'] for r in refs]) for k,refs in covered.items()}
    clocks={}
    for r in source(CAT/'direct_clocks.csv',pins):
        case=r['tic_id']
        if tic and case not in tic:
            continue
        if r['branch']=='direct' and ((r['control_tic'] and r['kind']=='coherent') or CASES.get(case)==r['kind']):
            clocks[r['event_id']]=r
    items=defaultdict(list)
    for v in source(CAT/'direct_image_visits.csv.gz',pins):
        if v['event_id'] not in clocks or v['selected']!='True':
            continue
        r=clocks[v['event_id']]
        items[r['source_id'],int(v['sector'])].append((r,v))
    for (sid,s),tests in sorted(items.items(),key=lambda g:(g[0][0]!='4766375351563534336',g[0])):
        target=raw[sid,s]
        key=target['group']
        before=ccd.choose(target,covered[key],positions[key])
        nearby=[(r,d) for r,d in before if d>=240.][:MAX]
        for r,distance in [(target,0.),*nearby]:
            rec=r['record']
            pin(pins,ROOT/rec['file'],rec['raw_sha256'])
        yield target,nearby,tests


def image(r,refs):
    with fits.open(ROOT/r['record']['file']) as f:
        assert tuple(int(f[1].header[k]) for k in ('SECTOR','CAMERA','CCD'))==r['group']
    return diff.fit_target(diff.detector(r,r['record'],refs))


def controls(a,c,p,w,h):
    grid=np.arange(a.times[0],a.times[-1],max(.04,2*a.cad,w/5,np.ptp(a.times)/160))
    for x in grid:
        if abs(prf.offset(x,c,p/2))<min(.18*p,h+w/2):
            continue
        m=six_visits.fit(a.times,x,a.cad,w,h)
        if m is not None:
            yield x,m


def offset_samples(a,training):
    scores=[]
    for t,m in training:
        q=diff.repeat_images.regression(m,a.flux,a.components)
        if q is None:
            raise ValueError('degenerate control fit')
        scores.append(q[:,0]*q[:,1])
    stats=np.array(scores)
    width=np.array([mad(v) for v in stats.T])
    if not np.all(width>0):
        raise ValueError('singular control dispersion')
    zero=np.median(stats,axis=0)
    return (stats-zero)/width,zero,width


def compare(target,other):
    """Target and comparison values start with the selected epoch then offsets.

    Estimate the response to common detector features at off-event
    times, with a small ridge penalty and clipping of the fit residuals.
    Separate common-mode diagnostics from the native dispersion.
    """
    assert target.ndim==1 and other.shape[1]==len(target)>20
    x=np.median(other,axis=0)
    train=np.arange(len(x))>0
    keep=train.copy()
    for _ in range(3):
        slope=np.dot(x[keep],target[keep])/(1.+np.dot(x[keep],x[keep]))
        residual=target-slope*x
        noise=mad(residual[keep])
        ok=train&(abs(residual-np.median(residual[keep]))<4.*noise)
        if ok.sum()<12 or np.array_equal(keep,ok):
            break
        keep=ok
    stats=dict(common=x[0],ge=np.sum(other[:,0]>=target[0]),positive=np.sum(other[:,0]>0),
               slope=slope,common_sigma=mad(x[1:]),common_ge=np.sum(x[1:]>=x[0]))
    for label,s in [('raw',0.),('median',1.),('trained',slope)]:
        r=target-s*x
        y=r[0]-np.median(r[1:])
        err=mad(r[1:])
        stats.update({label+'_score':y,label+'_noise':err,label+'_snr':y/err,
                      label+'_ge':np.sum(r[1:]>=r[0])})
    return stats,x


def measure(job):
    target,group,tests=job
    pins={}
    a=image(target,pins)
    s,cam,ccd_id=target['group']
    info=dict(source_id=target['source_id'],tic_id=target['tic_id'],sector=s,camera=cam,ccd=ccd_id)
    rows=[]
    samples=[]
    attempts=[]
    others=[]
    for r,d in group:
        record=dict(info,other=r['source_id'],other_tic=r['tic_id'],distance=d)
        try:
            b=image(r,pins)
        except (ValueError,np.linalg.LinAlgError) as exc:
            attempts.append(dict(record,status=str(exc)))
            continue
        if not np.array_equal(b.times,a.times):
            attempts.append(dict(record,status='different frame selection'))
            continue
        assert b.cad==a.cad
        others.append((record,b))
        attempts.append(dict(record,status='paired'))
    fit_inputs=[]
    by_clock=defaultdict(list)
    for r,v in tests:
        by_clock[r['test_id']].append((r,v))
    for k,entries in by_clock.items():
        test=entries[0][0]
        c,p,w=map(float,[test[x] for x in ('center_btjd','period_days','duration_days')])
        h=min(.39*p,max(.75,2.5*w))
        check=list(controls(a,c,p,w,h))
        baseline,zero,scatter=offset_samples(a,check)
        refs=[]
        for item,b in others:
            try:
                data=offset_samples(b,check)
            except (ValueError,np.linalg.LinAlgError):
                continue
            refs.append((item,b,data))
        for r,v in entries:
            t=float(v['center_btjd'])
            q=six_visits.fit(a.times,t,a.cad,w,h)
            assert q is not None
            orig=diff.repeat_images.regression(q,a.flux,a.components)
            sel=(orig[:,0]*orig[:,1]-zero)/scatter
            np.testing.assert_allclose(sel,[float(v[name+'_snr']) for name in METHODS],atol=1.e-8)
            assert len(check)==int(v['controls'])
            good=[]
            step=dict(info,test_id=k,cycle=int(v['cycle']),btjd=t,duration_days=w)
            for item,b,(grid,bias,scale) in refs:
                u=diff.repeat_images.regression(q,b.flux,b.components)
                if u is None:
                    continue
                comp=(u[:,0]*u[:,1]-bias)/scale
                good.append(np.vstack((comp,grid)))
                fit_inputs.append(dict(step,other=item['other'],distance=item['distance'],
                                   **dict(zip(METHODS,comp,strict=True))))
            for i,name in enumerate(METHODS):
                rate=float(v[name+'_err'])
                base=dict(step,method=name,controls=len(check),nearby=len(group),paired=len(good),
                          target=sel[i],target_eps=sel[i]*rate,err=rate,
                          contaminated=target['tic_id']=='63082902' and s==46)
                if len(good)<MIN:
                    rows.append(dict(base,status='few'))
                    continue
                own=np.r_[sel[i],baseline[:,i]]
                neighbors=np.array([z[:,i] for z in good])
                stats,med=compare(own,neighbors)
                assert np.isclose(stats['raw_snr'],sel[i])
                rows.append(dict(base,status='measured',**stats))
                for j,epoch in enumerate([t,*[z for z,m in check]]):
                    samples.append(dict(step,method=name,offset=j,epoch=epoch,
                                      target_score=own[j],common_score=med[j]))
    return clean((rows,samples,attempts,fit_inputs,pins))


def pool(data):
    tests=defaultdict(list)
    for r in data:
        tests[r['test_id'],r['method']].append(r)
    for (k,name),entries in sorted(tests.items()):
        for subset in ('all','clean'):
            use=[r for r in entries if r['status']=='measured' and (subset=='all' or not r['contaminated'])]
            if not use:
                continue
            for reg in ('raw','median','trained'):
                y=np.array([v[reg+'_score']*v['err'] for v in use])
                e=np.array([v[reg+'_noise']*v['err'] for v in use])
                u=e**-2
                w=np.average(y,weights=u)
                er=u.sum()**-.5
                top=np.argmax(y/e)
                drop=np.arange(len(y))!=top
                other=(y[drop]@u[drop])/np.sqrt(u[drop].sum()) if drop.any() else None
                yield clean(dict(tic_id=entries[0]['tic_id'],source_id=entries[0]['source_id'],
                    test_id=k,method=name,subset=subset,regression=reg,available=len(entries),used=len(use),
                    positive=sum(y>0),common_positive=sum(r['common']>0 for r in use),eps=w,error=er,snr=w/er,
                    drop=other,chi2=np.sum(((y-w)/e)**2)))


def run(smoke,tic,workers):
    assert smoke or not tic
    pins={}
    dest=(OUT/'smoke' if smoke else OUT)/'image_ensemble'
    dest.mkdir(parents=True,exist_ok=True)
    jobs=list(tasks(pins,tic))
    print('Fields',len(jobs),'stars considered',sum(len(x) for _,x,_ in jobs),'selected epochs',sum(len(x) for _,_,x in jobs),flush=True)
    fits=[]
    attempts=[]
    offsets=[]
    data=[]
    with ProcessPoolExecutor(workers) as pool_process:
        for j,(a,b,c,d,refs) in enumerate(pool_process.map(measure,jobs),1):
            assert all(pins[f]==h for f,h in refs.items())
            fits.extend(a)
            offsets.extend(b)
            attempts.extend(c)
            data.extend(d)
            if j%10==0 or j<=3:
                print(j,len(fits),len(offsets),len(data),flush=True)
    summary=list(pool(fits))
    files={}
    for label,records in [('summary',summary),('epochs',fits),('offsets',offsets),('stars',attempts),('fits',data)]:
        file=(dest if smoke else CAT)/('ensemble_'+label+'.csv.gz')
        write(file,records)
        files[file.name]=sha(file)
    counts=dict(fields=len(jobs),tests=len({r['test_id'] for r in fits}),comparisons=len(attempts),fits=len(data),
                summaries=len(summary),statuses=Counter(q['status'] for q in attempts),
                tested=Counter(r['status'] for r in fits),offsets=len(offsets))
    dump(dest/'checks.json',dict(summary=counts,inputs=pins,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

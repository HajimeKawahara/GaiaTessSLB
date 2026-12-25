"""Remeasure the wide screen with explicit rejection of deep adjacent structure.

A reduced chi square or a large dip can look harmless if a nearby trough
has already changed the fitted reference level. Always leave the entire
pulse template in the fit. Estimate a robust quadratic baseline only on
its exterior, mark large residuals of either sign, and compare signed fits
before and after removing these exterior outliers. Estimate the local
dispersion by repeating the procedure at other times in the same sector.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.pixels.tic52869343 import mad,pulse
from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha,prf
from . import dense_grid as dg,draw_search as ds,kepler_light as kl
from .catalog import write
from .census import source

PROBES=96
MIN_CONTROL=16
CLIP=4.5


def amplitude(X,h,y,valid):
    A=X[valid]
    u=h[valid]
    if len(u)<10:
        return
    q=u-A@np.linalg.lstsq(A,u,rcond=1.e-10)[0]
    length=np.linalg.norm(q)
    if length**2<.12*(h@h):
        return
    return (q@y[valid])/length,length


def window(t,y,c,cad,w,half):
    i,j=np.searchsorted(t,[c-half,c+half])
    dt=t[i:j]-c
    if len(dt)<24:
        return
    a=y[i:j]
    h=pulse(dt,w,cad)
    coverage=cad*h.sum()/((.4+.15*np.pi)*w)
    if not (.85<=coverage<=1.15) or (h>.02).sum()<2:
        return
    use=np.ones(len(a),dtype=bool)
    X=np.vander(dt/half,3)
    original=amplitude(X,h,a,use)
    if original is None:
        return
    # Dips near the center cannot be cleanly removed. A guard around
    # the core prevents the outlier cut from creating a pulse.
    train=abs(dt)>.6*w+.5*cad
    def supported(mask):
        return min((mask&(dt<0)).sum(),(mask&(dt>0)).sum())>=6
    if not supported(train):
        return
    keep=train.copy()
    steps=0
    for _ in range(6):
        trend=X@np.linalg.lstsq(X[keep],a[keep],rcond=1.e-10)[0]
        resid=a-trend
        sigma=mad(resid[keep])
        if not np.isfinite(sigma) or sigma<=0:
            return
        cut=keep&(abs(resid-np.median(resid[keep]))<=CLIP*sigma)
        if np.array_equal(cut,keep):
            break
        if not supported(cut):
            return
        keep=cut
        steps+=1
    mask=train&~keep
    assert (h[mask]==0.).all()
    filtered=amplitude(X,h,a,~mask) if steps else original
    if filtered is None:
        return
    high=int((mask&(resid>0)).sum())
    low=int(mask.sum())-high
    return dict(plain=original[0],plain_norm=original[1],clipped=filtered[0],clipped_norm=filtered[1],
                coverage=coverage,low=low,high=high,iterations=steps,white=sigma,points=len(dt),
                minimum=np.min(resid[train]),maximum=np.max(resid[train]))


def visit(test,v,section):
    t,y,cad=section
    p,t0,w=[float(test[k]) for k in ('period_days','center_btjd','duration_days')]
    c=float(v['center_btjd'])
    half=min(.39*p,max(.9,3.5*w))
    keys=('source_id','tic_id','test_id','cycle','sector','product','center_btjd')
    row={k:v[k] for k in keys}
    assert np.isclose(t0+int(v['cycle'])*p,c,rtol=0,atol=1.e-7)
    row.update(sign=test['sign'],cadence=cad,half=half,search_z=v['z'])
    primary=window(t,y,c,cad,w,half)
    if not primary:
        return dict(row,status='sampling')
    values=[]
    for x in np.linspace(t[0],t[-1],PROBES):
        if abs(prf.offset(x,t0,p))<min(.44*p,half+.55*w):
            continue
        scan=window(t,y,x,cad,w,half)
        if scan:
            values.append(scan)
    row.update(**primary,probes=len(values))
    if len(values)<MIN_CONTROL:
        return dict(row,status='controls')
    for mode in ('plain','clipped'):
        a=np.array([d[mode] for d in values])
        bias=np.median(a)
        dispersion=mad(a)
        uncertainty=max(dispersion,primary['white'])
        sign=int(test['sign'])
        ppm=(primary[mode]-bias)/primary[mode+'_norm']
        err=uncertainty/primary[mode+'_norm']
        ge=int(np.sum(sign*(a-primary[mode])>=0))
        r=dict(ppm=ppm,error=err,z=sign*ppm/err,bias=bias,dispersion=dispersion,ge=ge,
               tail=(ge+1.)/(len(a)+1.))
        row.update({mode+'_'+k:x for k,x in r.items()})
    return dict(row,status='measured')


def combine(visits):
    picked=[r for r in visits if r['status']=='measured']
    result=dict(epochs=len(visits),measured=len(picked),sectors=len({v['sector'] for v in picked}),
                clipped=sum(v['high']+v['low']>0 for v in picked),
                high=sum(v['high'] for v in picked),low=sum(v['low'] for v in picked))
    if not picked:
        return result
    sign=int(visits[0]['sign'])
    result.update(minimum=min(v['minimum'] for v in picked),maximum=max(v['maximum'] for v in picked))
    for k in ('plain','clipped'):
        y=np.array([q[k+'_ppm'] for q in picked])
        e=np.array([q[k+'_error'] for q in picked])
        sector=np.array([q['sector'] for q in picked])
        inv=e**-2
        a=inv@y/inv.sum()
        best=np.argmax(y*sign/e)
        stats=dict(ppm=a,error=inv.sum()**-.5,z=a*sign*inv.sum()**.5,
                   positive=int(sum(y*sign>0.)),chi2=np.sum(((y-a)/e)**2),peak_sector=sector[best])
        for label,keep in [('drop1',np.arange(len(y))!=best),('away',sector!=sector[best])]:
            if keep.any():
                stats[label]=inv[keep]@y[keep]*sign/inv[keep].sum()**.5
        result.update({k+'_'+key:val for key,val in stats.items()})
    n=len(picked)
    result['persistent']=bool(n>=2 and result['clipped_positive']>=max(2.,.6*n) and
        result['clipped_z']>=3. and result['clipped_drop1']>=2. and result.get('clipped_away',0)>=2.)
    result['sensitive']=bool(result['clipped'] and result['plain_z']>=3. and result['clipped_z']<2.)
    return result


def process(task):
    job,tests,visits=task
    star,_,supply,chosen,extra,asteroid=job
    series={}
    # The pair search uses supplied photometry, while the dense grid
    # can replace it by a direct extraction at the same sector number.
    for _,curves in ds.pf.instruments(star,supply,chosen,extra,asteroid):
        for s,name,(t,f,_,cad,_) in curves:
            y=np.diff(f)
            if np.any(np.diff(t)==0):
                t,inv,count=np.unique(t,return_inverse=True,return_counts=True)
                y=np.bincount(inv,weights=y)/count
            if (s,name) in series:
                assert np.array_equal(series[s,name][0],t) and np.array_equal(series[s,name][1],y)
            series[s,name]=t,y,cad
    out=[]
    values=[]
    seen={}
    for r in tests:
        key=r['test_id']
        measurements=[]
        for v in visits[key]:
            sector=int(v['sector'])
            product=v['product']
            flux=series[sector,product]
            assert star['source_id']==v['source_id']
            # Exact duplicate clocks can use the same scan of the flanks
            # and comparison times. Keep a row for each hypothesis.
            ident=(v['sector'],product,r['period_days'],r['center_btjd'],r['duration_days'],r['sign'],v['cycle'])
            if ident not in seen:
                seen[ident]=visit(r,v,flux)
            measurements.append(dict(seen[ident],test_id=key,search_z=v['z']))
        data={k:r[k] for k in ('source_id','tic_id','statistic','test_id','control_tic','sign','period_days',
             'center_btjd','duration_days','no_nss_solution','new_source','no_astro_two_body','pass_cuts')}
        data.update(search_z=r['z'],search_ppm=r['ppm'],search_error=r['error'],search_tail=r['tail'])
        out.append(dict(data,**combine(measurements)))
        values.extend(measurements)
    return clean((out,values))


def tasks(pins,preview):
    base=kl.table('wide_review',preview)
    samples=defaultdict(list)
    clocks=set()
    for r in source(base/'wide_clocks.csv.gz',pins):
        sid=r['source_id']
        samples[sid].append(r)
        assert r['test_id'] not in clocks
        clocks.add(r['test_id'])
    groups=defaultdict(lambda:defaultdict(list))
    for r in source(base/'wide_visits.csv.gz',pins):
        assert r['test_id'] in clocks
        groups[r['source_id']][r['test_id']].append(r)
    assert groups.keys()==samples.keys()
    stars=[r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in samples]
    assert len(stars)==len(groups)
    stars.sort(key=lambda r:(not bool(r['control_tic']),int(r['source_id'])))
    for job in dg.jobs(pins,stars):
        sid=job[0]['source_id']
        tests=samples[sid]
        for q in tests:
            assert len(groups[sid][q['test_id']])==int(q['selected'])
        yield job,tests,dict(groups[sid])


def run(smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    root=kl.archive('wide_bias',smoke)
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    cases=list(tasks(pins,preview))
    print('Sources',len(cases),'records',len(pins),flush=True)
    tests=[]
    visits=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(rows,records) in enumerate(pool.map(process,cases[:limit]),1):
            tests+=rows
            visits+=records
            if i<=5 or i%100==0:
                print(i,rows[0]['tic_id'],len(tests),len(visits),flush=True)
    files={}
    for label,data in [('tests',tests),('visits',visits)]:
        file=(root if smoke else CAT)/('wide_bias_'+label+'.csv.gz')
        write(file,data)
        files[file.name]=sha(file)
    stats=dict(stars=len(cases[:limit]),tests=len(tests),visits=len(visits),
               status=Counter(v['status'] for v in visits),clipped=sum(r['clipped'] for r in tests),
               sensitive=sum(r.get('sensitive',False) for r in tests),
               persistent=Counter(q['statistic']+'_'+q['sign'] for q in tests
                                  if q.get('persistent') and not q['control_tic'] and q['pass_cuts']=='True'))
    dump(root/'checks.json',dict(files=files,inputs=pins,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=6)
    run(**vars(cli.parse_args()))

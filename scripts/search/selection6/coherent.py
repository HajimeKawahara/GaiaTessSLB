"""Check weak repeated signals with orbit-specific heights and common phase shifts.

The statistic is a robust score for prioritizing stars. It is not a log Bayes
factor. Use pre-harmonic flux throughout. Include the same phase-independent
envelope for both signs, all period draws and every common shift.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes
from functools import lru_cache,partial
from pathlib import Path
import time

import numpy as np

from scripts.common.pulse_search import robust_sigma
from scripts.search.selection3_review import clean
from . import OUT,ROOT,CAT,CONTROL,load,dump,sha
from .roster import BATCHES, records
from .catalog import write

ROTATIONS=127
NAMES=('up','down')
ASTEROID=ROOT/'mceg/evidence/20261220/tic63082902/pixels/asteroid.json'


@lru_cache(maxsize=1)
def library():
    lib=ctypes.CDLL(str(OUT/'coherent.so'))
    array=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    count,number=ctypes.c_int,ctypes.c_double
    lib.light_grid.argtypes=[array,array,count,number,number,number,number,count,array]
    lib.light_grid.restype=None
    lib.phase_scores.argtypes=[array,array,count,count,array,count,count,array,count,array]
    lib.phase_scores.restype=None
    return lib


def grid(t,f,dt,w,p0):
    """Calibrate each width on its own sector, including its observed gaps."""
    half=min(.45*p0,max(.60,2.5*w))
    step=min(dt,max(dt/2,w/14))
    n=int(np.floor((t[-1]-t[0])/step))+1
    if w<2.5*dt or half<1.75*w or n<32:
        return step,None
    data=np.empty((n,2))
    library().light_grid(t,f,len(t),dt,w,half,step,n,data)
    z,wt=data.T
    ok=wt>0
    if ok.sum()<32:
        return step,None
    scale=max(robust_sigma(np.diff(f))/np.sqrt(2.),robust_sigma(z[ok]))
    if not np.isfinite(scale) or scale<=0.:
        return step,None
    z[ok]=(z[ok]-np.median(z[ok]))/scale
    z[~ok]=0.
    wt/=scale
    return step,data


def build(series,widths,p0):
    blocks=[]
    offset=0
    headers=np.zeros((len(series),len(widths),5))
    for i,(sector,t,f,dt) in enumerate(series):
        assert np.isfinite(t).all() and np.isfinite(f).all() and (np.diff(t)>=0.).all()
        for j,w in enumerate(widths):
            step,values=grid(t,f,dt,w,p0)
            if values is not None:
                headers[i,j]=[t[0],step,len(values),offset,sector]
                blocks.append(values)
                offset+=len(values)
    return headers,np.vstack(blocks) if blocks else np.empty((0,2))


def scores(headers,values,hypotheses,total,shifts):
    """Evaluate the null in exactly the same way as the unshifted data."""
    if hypotheses.shape[1:]!=(4,) or headers.shape[2:]!=(5,) or values.shape[1:]!=(2,):
        raise ValueError('Invalid surface shape')
    if (len(hypotheses)>total or total<=0 or np.any(hypotheses[:,0]<.1)
            or not np.isfinite(hypotheses).all() or np.any(hypotheses[:,2]<0)
            or np.any(hypotheses[:,2]>=headers.shape[1]) or np.any(hypotheses[:,3]<=0)
            or np.any(headers[:,:,2:4].sum(axis=2)>len(values))
            or np.any(headers[:,:,2:4]<0) or np.any((headers[:,:,2]>0)&(headers[:,:,1]<=0))
            or shifts.ndim!=1 or not np.isfinite(shifts).all()):
        raise ValueError('Invalid grid, clock or phase')
    result=np.empty((len(shifts),2,7))
    library().phase_scores(headers,values,*headers.shape[:2],hypotheses,len(hypotheses),
                           total,shifts,len(shifts),result)
    assert np.isfinite(result).all()
    return result


def retrieve(headers,values,hypothesis,shift=0.):
    """Reconstruct selected epochs independently of the ranking kernel."""
    p,c,iw,a=hypothesis
    c+=shift*p
    rows={}
    for t,step,n,offset,sector in headers[:,int(iw)]:
        if n==0:
            continue
        first=int(np.ceil((t-c)/p))
        for k in range(first,first+2+int(n*step/p)):
            tc=c+p*k
            j=int(np.floor(.5+(tc-t)/step))
            if not 0<=j<n:
                continue
            z,b=values[int(offset)+j]
            if b>0 and (k not in rows or b>1./rows[k]['error_ppm']):
                rows[k]=dict(cycle=k,sector=int(sector),tc=tc,grid=t+step*j,snr=z,
                             ppm=z/b,error_ppm=1./b)
    return list(rows.values())


def detail(result,headers,values,hypotheses,widths,indices,sign):
    score,best,index,mult,full,n,eligible=result
    if index<0:
        return dict(score=score),[]
    hypothesis=hypotheses[int(index)]
    p,c,iw,h=hypothesis
    rows=retrieve(headers,values,hypothesis)
    assert len(rows)==n
    z,err=(np.array([a[k] for a in rows]) for k in ('snr','error_ppm'))
    m=sign*mult*h/err
    individual=2.5*np.log((4.+z**2)/(4.+(z-m)**2))
    assert abs(full-individual.sum())<1.e-6
    assert abs(best-full+individual.max())<1.e-6
    for r,d in zip(rows,individual,strict=True):
        r.update(contribution=d,removed=bool(r is rows[int(np.argmax(individual))]))
    def combine(keep):
        e=np.sum(1./err[keep]**2)**-.5
        return e**2*np.sum(z[keep]/err[keep]),e
    h1,e1=combine(slice(None))
    h2,e2=combine(np.arange(len(rows))!=np.argmax(individual))
    return dict(score=score,best_trimmed=best,best_full=full,draw=int(indices[int(index)]),
                period=p,center=rows[0]['tc'],width=widths[int(iw)],predicted_ppm=h,
                factor=mult,cycles=int(n),agree=int((z*sign>0).sum()),ppm=h1,error=e1,
                other_ppm=h2,other_error=e2),rows


def frequencies(row,base):
    sid=row['source_id']
    ledger=OUT/'ledger/targets'/(sid+'.json')
    r=load(ledger)
    target=base/'targets'/ledger.name
    assert sha(target)==r['source_sha256']
    t=load(target)['match']
    assert sid==t['source_id']
    bounds=sorted([m for m in r['sectors'] if m['usable']],key=lambda v:v['first_btjd'])
    info={k:row[k] for k in ('source_id','sample','prior','new_source','no_nss_solution',
               'no_astro_two_body','control_tic','g_mag','flag_bits','period_days')}
    info.update(tic_id=t['tic_id'],sectors=len(bounds))
    # Conditions before the lower-amplitude experiment do not depend on any
    # realized photometric phases, peak strengths or other trigger selections.
    if not bounds:
        return info,'no_usable_sector',None
    path=ROOT/t['orbit_sample_path']
    assert sha(path)==r['sample_sha256']
    with np.load(path) as z:
        q=np.flatnonzero(z['usable'])
        total=len(z['usable'])
        p,c,w,a=[z[k][q] for k in ('period','t0','duration','amplitude')]
    span=max(m['last_btjd'] for m in bounds)-bounds[0]['first_btjd']
    cadence=min(m['search_bin_days'] for m in bounds)
    keep=(p>=.1)&(p*2<=span)&(w>0)&(w<.15*p)&(w<=3.)&(w>=2.2*cadence)
    if not keep.any():
        return info,'span_or_duration',None
    # Conservative maximum possible number of covered centers under any phase.
    count=np.zeros(len(q),int)
    for m in bounds:
        count+=1+np.floor((m['last_btjd']-m['first_btjd'])/p).astype(int)
    keep&=count>=3
    if not keep.any():
        return info,'sparse_sampling',None
    # For long-period systems skip draws with no three overlapping sector
    # phases. Each sector projects to a circular interval in orbital phase.
    # At least one of the left endpoints must be in the common intersection.
    if len(bounds)>=3 and len(bounds)<=20:
        pairs=np.array([[m['first_btjd'],m['last_btjd']] for m in bounds])
        slow=np.flatnonzero(keep&(p>np.max(np.diff(pairs,axis=1))))
        if len(slow):
            hits=np.zeros(len(slow),bool)
            starts=pairs[:,0]
            widths=pairs[:,1]-starts
            for start in starts:
                phase=(start-starts[:,None])%p[slow]
                hits|=np.sum(phase<=widths[:,None]+1.e-7,axis=0)>=3
            keep[slow]=hits
    if not keep.any():
        return info,'separated_phases',None
    keys,j=np.unique(np.rint(np.log(w[keep]/.1)/np.log(1.2)).astype(int),return_inverse=True)
    widths=.1*1.2**keys
    hyp=np.column_stack([p[keep],c[keep],j,1.e6*a[keep]])
    return info,'evaluated',(bounds,widths,hyp,q[keep],total)


def measure(row):
    sid=row['source_id']
    base=BATCHES[row['sample']]
    r,reason,params=frequencies(row,base)
    r.update(status=reason)
    if params is None:
        return r,[],None
    bounds,widths,hypotheses,indices,total=params
    data=[]
    for m in bounds:
        path=base/'processed'/(m['series']+'.npz')
        assert sha(path)==m['series_sha256']
        with np.load(path) as z:
            t=np.ascontiguousarray(z['time'],float)
            y=np.ascontiguousarray(z['flux'],float)*1.e6
        if r['tic_id']=='63082902' and m['sector']==46:
            mask=np.abs(t-load(ASTEROID)['center_btjd'])>.35
            t,y=t[mask],y[mask]
        if len(t)>=20:
            data.append((m['sector'],t,y,m['search_bin_days']))
    headers,values=build(data,widths,float(row['period_days']))
    rng=np.random.default_rng([20261223,int(sid),190])
    shifts=np.r_[0.,rng.random(ROTATIONS)]
    results=scores(headers,values,hypotheses,total,shifts)
    r.update(draws=total,possible=len(indices),three_visits=int(results[0,0,6]),
             shifts_with_coverage=int((results[1:,0,6]>0).sum()))
    visits=[]
    for i,name in enumerate(NAMES):
        parts,epoch=detail(results[0,i],headers,values,hypotheses,widths,indices,(-1)**i)
        parts['shift_ge']=int(np.sum(results[1:,i,0]>=parts['score']))
        r.update({name+'_'+k:v for k,v in parts.items()})
        visits.extend(dict(source_id=sid,tic_id=r['tic_id'],sign=name,**v) for v in epoch)
    return clean(r),clean(visits),results[:,:,0]


def summarize(rows,traces):
    report={}
    for category in ('non_control','new_source','no_astro_two_body','no_nss_solution'):
        use=np.array([not r['control_tic'] and (category=='non_control' or r[category]=='True')
                      for r in rows])
        section=dict(evaluated=int(use.sum()),observed=int(sum(r['three_visits']>0
                     for r,b in zip(rows,use,strict=True) if b)))
        for j,sign in enumerate(NAMES):
            real=traces[use,0,j]
            ref=traces[use,1:,j]
            counts=[]
            for bound in (0.5,1.,2.,3.,4.,6.,8.,10.,15.,20.):
                draws=(ref>=bound).sum(axis=0)
                counts.append(dict(threshold=bound,sources=int(sum(real>=bound)),
                                   expected=float(draws.mean()),sd=float(draws.std())))
            section[sign]=counts
            # Sum probabilities over stars, counting one score per star.
            null=np.sort(ref.ravel())
            for r in rows:
                if category!='non_control' and r[category]!='True':
                    continue
                rank=r[sign+'_score']
                if rank>0.:
                    prefix=sign+'_'+category+'_ge'
                    r[prefix]=(len(null)-int(np.searchsorted(null,rank)))/ROTATIONS
        report[category]=section
    return report


def checked(row,cache):
    sid=row['source_id']
    path=OUT/'ledger/targets'/(sid+'.json')
    dst=cache/path.name
    key=sha(path)
    if dst.exists() and load(dst)['signature']==key:
        return
    r,visits,trace=measure(row)
    assert key==sha(path)
    dump(dst,dict(signature=key,source=r,visits=visits,scores=None if trace is None else trace.tolist()))


def wait_for_ledgers(tasks,workers,dest,watch,smoke):
    cache=dest/'targets'
    cache.mkdir(parents=True,exist_ok=True)
    required={r['source_id']:r for r in tasks}
    seen=set()
    start=time.monotonic()
    manifest=dest/'manifest.json'
    files=[Path(__file__),Path(__file__).with_suffix('.cpp'),OUT/'coherent.so',
           OUT/'ledger/manifest.json',CAT/'targets.csv',ASTEROID]
    pins={str(path.relative_to(ROOT)):sha(path) for path in files}
    if manifest.exists():
        if smoke and load(manifest)!=pins:
            raise RuntimeError('Reset trial cache or change the preview directory')
        assert load(manifest)==pins
    else:
        dump(manifest,pins)
    with ProcessPoolExecutor(workers) as pool:
        while True:
            final=(OUT/'ledger/summary.json').exists() or smoke
            if not final and not watch:
                raise RuntimeError('Complete the flux checks first or specify --watch')
            names=sorted(p.stem for p in (OUT/'ledger/targets').glob('*.json')
                         if p.stem in required and p.stem not in seen)
            for i,_ in enumerate(pool.map(partial(checked,cache=cache),
                                (required[s] for s in names),chunksize=8),1):
                if i%1000==0:
                    print('Checked',len(seen)+i,len(tasks),round(time.monotonic()-start,1),flush=True)
            seen.update(names)
            print('Measured',len(names),'total',len(seen),'of',len(tasks),flush=True)
            if final:
                assert seen==set(required)
                return
            time.sleep(180)


def stored(tasks,dest):
    signatures={}
    for row in tasks:
        sid=row['source_id']
        path=dest/'targets'/(sid+'.json')
        obj=load(path)
        assert obj['signature']==sha(OUT/'ledger/targets'/path.name)
        assert sid==obj['source']['source_id'] and sid not in signatures
        signatures[sid]=[obj['signature'],sha(path)]
        yield obj['source'],obj['visits'],obj['scores']
    dump(dest/'signatures.json',signatures)


def run(workers,smoke,watch):
    dest=OUT/('smoke/coherent_check' if smoke else 'coherent')
    dest.mkdir(parents=True,exist_ok=True)
    roster=list(records(CAT/'targets.csv'))
    if smoke:
        available={p.stem for p in (OUT/'ledger/targets').glob('*.json')}
        roster=[r for r in roster if r['source_id'] in available]
        priority=[str(k) for k in CONTROL]+['1419782601691058304','2931724442666925696',
                   '2003342831874226304','2508353607733785088','540151652837171072']
        roster=sorted(roster,key=lambda r:(r['source_id'] not in priority,
                       int(r['source_id'])%5479))[:smoke]
    else:
        assert len(roster)==70219
    tasks=[r for r in roster if r['primary_scale']=='FLAME' and
           int(r['white_draws'])+int(r['massive_draws'])>0]
    statuses=Counter()
    selected=[]
    visits=[]
    traces=[]
    start=time.monotonic()
    wait_for_ledgers(tasks,workers,dest,watch,smoke)
    for r,blocks,trace in stored(tasks,dest):
        statuses[r['status']]+=1
        if trace is not None:
            selected.append(r)
            visits.extend(blocks)
            traces.append(trace)
    result=np.asarray(traces).reshape(-1,ROTATIONS+1,2)
    counter=summarize(selected,result)
    path=dest/'profiles.npz'
    np.savez_compressed(path,source_id=np.array([r['source_id'] for r in selected]),scores=result)
    catalog=dest if smoke else CAT
    output=catalog/'coherent.csv'
    epochs=catalog/'coherent_visits.csv.gz'
    write(output,sorted(selected,key=lambda r:-r['up_score']))
    write(epochs,visits)
    controls=[r for r in selected if r['control_tic']]
    assert len(controls)==4 or smoke
    stats=dict(preliminary=bool(smoke),roster=len(roster),tasks=len(tasks),rotations=ROTATIONS,
               counts=dict(statuses),visits=len(visits),subsets=counter,
               profile_sha256=sha(path),table_sha256=sha(output),epoch_sha256=sha(epochs))
    dump(dest/'summary.json',stats)
    print('Finished',len(tasks),len(selected),len(visits),round(time.monotonic()-start,1))
    for r in controls:
        print(r['control_tic'],r['three_visits'],r['up_score'],r.get('up_non_control_ge'),
              r['up_shift_ge'],r['down_score'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--smoke',type=int,default=0)
    run(**vars(parser.parse_args()))

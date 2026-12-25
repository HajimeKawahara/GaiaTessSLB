"""Repeat the direct long-period stack after independent sector shifts.

Each sector has its own random shift fraction, shared across the duration
grid. Shift only among finite samples of the local score, preserving each
window's sampling and every orbit draw. This is conditional on the star
and its observed variability. It is not a global false alarm probability.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import numpy as np

from scripts.common.pulse_search import BIN,bin_series,robust_sigma
from scripts.search.selection3_review import clean
from . import ROOT,OUT,CAT,sha,dump,load
from . import stack
from .catalog import write
from .census import BATCH,source
from .epoch_checks import pin
from .roster import BATCHES

LARGE=('382302753','272090787')
SEED=20261224


def jobs(pins,preview):
    targets={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if float(r['period_days'])>=50.}
    entries={r['source_id']:r for r in source(CAT/'detector_series.csv.gz',pins)}
    if preview:
        wanted={k:None for k,r in targets.items() if r['tic_id'] in LARGE}
    else:
        wanted={r['source_id']:r for r in source(CAT/'detector_search.csv.gz',pins)
                if int(r.get('stack_positive') or 0)>0 and r['source_id'] in targets}
    assert {targets[k]['tic_id'] for k in wanted}>=set(LARGE)
    raw=defaultdict(dict)
    for r in source(CAT/'detector_sectors.csv.gz',pins):
        if r['source_id'] in wanted:
            raw[r['source_id']][int(r['sector'])]=r
    extra=defaultdict(dict)
    ledger={}
    for cat,base,_ in BATCH.values():
        for r in source(cat/'field_recovery.csv',pins):
            if r['source_id'] in wanted and r['status']=='measured':
                extra[r['source_id']][int(r['sector'])]=r
        for r in source(base/'ledger/sources.csv',pins):
            if r['source_id'] in wanted:
                ledger[r['source_id']]=r
    for sid in sorted(wanted,key=lambda k:(targets[k]['tic_id'] not in LARGE,int(k))):
        row=wanted[sid]
        path=ROOT/row['fit'] if row else OUT/'smoke/detector_search/fits'/(sid+'.json.gz')
        pin(pins,path,row['fit_sha256'] if row else None)
        with gzip.open(path,'rt') as stream:
            result=json.load(stream)
        record=result['coverage']
        assert record['source_id']==sid and record['stack_positive']>0
        star=targets[sid]
        _,base,_=BATCH.get(star['sample'],BATCH['main'])
        data=BATCHES.get(star['sample'],base)
        path=base/'ledger/targets'/(sid+'.json')
        pin(pins,path,ledger[sid]['ledger_sha256'])
        index=load(path)
        match=data/'targets'/path.name
        pin(pins,match,ledger[sid]['source_sha256'])
        model=load(match)['match']
        assert model['source_id']==sid
        pin(pins,ROOT/model['orbit_sample_path'],model['sample_sha256'])
        entry=entries[sid]
        pin(pins,ROOT/entry['file'],entry['sha256'])
        prepared=set(map(int,record['tested'].split()))
        supplied={r['sector']:(r,data) for r in index['sectors'] if r['usable'] and r['sector'] not in raw[sid]}
        for s,r in extra[sid].items():
            if s not in raw[sid]:
                supplied[s]=r,base/'field_search'
        assert len(prepared)+len(supplied)==record['all_sectors']
        for s,(r,folder) in supplied.items():
            pin(pins,folder/'processed'/(r['series']+'.npz'),r['series_sha256'])
        yield model,entry,prepared,supplied,result['detail']['screen']['stack']


def restore(star,entry,prepared,supplied):
    w=float(star['duration_days'])
    step=BIN if w>=.12 else 1./144.
    with np.load(ROOT/entry['file']) as data:
        for s in sorted(prepared|set(supplied)):
            if s in supplied:
                r,folder=supplied[s]
                with np.load(folder/'processed'/(r['series']+'.npz')) as product:
                    t,y=product['time'],product['search_flux']
                dt=float(r.get('search_bin_days') or r['cadence'])
            else:
                b=data['s'+str(s)]
                t,z=bin_series(b[0],{'flux':b[1]/float(entry['nominal_eps'])},step)
                y=z['flux']
                dt=max(step,round(float(np.median(np.diff(t)))*86400)/86400)
            yield dict(sector=s,search_bin_days=dt),dict(time=t,search_flux=y)


def local(blocks,eligible,width):
    for j,(meta,data,indices) in enumerate(blocks):
        if not any(eligible[a].any() for a,_ in indices):
            continue
        t,y=data['time'],data['search_flux']
        dt=meta['search_bin_days']
        axis=np.arange(t[0]+1.,t[-1]-1.,dt)
        trial=stack.scan(t,y,axis,max(4*dt,width),dt)
        valid=np.isfinite(trial)
        if not valid.any():
            continue
        scores=np.clip(trial[valid]/max(1.,robust_sigma(trial)),-8.,8.)
        idx=np.cumsum(valid)-1
        for draws,centers in indices:
            to=np.clip(np.rint((centers-axis[0])/dt).astype(int),0,len(axis)-1)
            use=eligible[draws]&valid[to]
            if use.any():
                yield j,draws[use],idx[to[use]],scores


def maxima(part,shifts,ok,geo):
    """Reduce all phase tests in blocks. The first sample has no shifts."""
    m,n=len(shifts),len(ok)
    tally=np.zeros(n,int)
    for _,which,_,_ in part:
        tally[which]+=1
    tested=np.flatnonzero(tally>=2)
    out={key+'_'+label:np.full(m,-np.inf) for key in ('positive','negative') for label in ('geometry','all')}
    if not len(tested):
        return out
    index=np.full(n,-1,int)
    index[tested]=np.arange(len(tested))
    keep=[]
    for sector,which,loc,scores in part:
        ids=index[which]
        valid=ids>=0
        if valid.any():
            keep.append((sector,ids[valid],loc[valid],scores))
    v=tally[tested]
    valid_geo=geo[tested]
    floor=np.where(v==2,4.5,3.)
    for i in range(0,m,32):
        shift=shifts[i:i+32]
        shape=(len(shift),len(tested))
        total=np.zeros(shape)
        positive=np.zeros(shape,int)
        low=np.full(shape,np.inf)
        high=np.full(shape,-np.inf)
        for sector,which,loc,scores in keep:
            k=(shift[:,sector,None]*len(scores)).astype(int)
            val=scores[(k+loc)%len(scores)]
            total[:,which]+=val
            positive[:,which]+=(val>0)
            low[:,which]=np.minimum(low[:,which],val)
            high[:,which]=np.maximum(high[:,which],val)
        for name,value,hits,top in [('positive',total,positive,high),('negative',-total,v-positive,-low)]:
            stat=np.minimum(value/(6.*np.sqrt(v)),(value-top)/(floor*np.sqrt(v-1)))
            stat[hits<np.ceil(.6*v)]=-np.inf
            out[name+'_all'][i:i+len(shift)]=np.max(stat,axis=1)
            stat[:,~valid_geo]=-np.inf
            out[name+'_geometry'][i:i+len(shift)]=np.max(stat,axis=1)
    return out



def compare(job):
    star,entry,used,provided,reference=job
    sid,tic=star['source_id'],star['tic_id']
    base=dict(source_id=sid,tic_id=tic,direct=len(used),other=len(provided),no_nss_solution=entry['no_nss_solution'])
    with np.load(ROOT/star['orbit_sample_path']) as file:
        orbit={k:file[k] for k in ('impact','detached','t0','period')}
    curves=list(restore(star,entry,used,provided))
    blocks,counts=stack.windows(orbit,curves)
    eligible=counts>=2
    geo=(orbit['impact']<1)&orbit['detached']
    assert eligible.sum()==reference['two_windows']
    rng=np.random.default_rng([SEED,int(sid)])
    size=4095 if tic in LARGE else 511
    shifts=np.r_[np.zeros((1,len(blocks))),rng.random((size,len(blocks)))]
    best={}
    for ratio in (.65,1.,1.5):
        w=float(np.clip(float(star['duration_days'])*ratio,.06,1.5))
        part=list(local(blocks,eligible,w))
        results=maxima(part,shifts,eligible,geo)
        for k,z in results.items():
            best[k]=np.maximum(best.get(k,-np.inf),z)
    rows=[]
    for key,z in best.items():
        q=reference.get(key)
        assert bool(q)==bool(np.isfinite(z[0]))
        if not q:
            continue
        assert np.isclose(z[0],q['strength'],rtol=1.e-8,atol=1.e-8),(sid,key,z[0],q)
        random=np.maximum(z[1:],0.)
        ge=np.count_nonzero(z[1:]>=z[0]-1.e-10)
        rows.append(dict(base,subset=key,trials=size,ge=ge,tail=(ge+1)/(size+1),
                         above_threshold=np.count_nonzero(z[1:]>=1.),median=np.median(random),
                         p90=np.quantile(random,.9),p99=np.quantile(random,.99),**q))
    records=[]
    for j in range(size+1):
        row=dict(source_id=sid,tic_id=tic,trial=j)
        row.update({k:(z[j] if np.isfinite(z[j]) else None) for k,z in best.items()})
        records.append(row)
    return clean((rows,records))


def run(smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    dest=OUT/('smoke/direct_null' if smoke else 'direct_null')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(jobs(pins,preview))
    pin(pins,OUT/'local_snr.so')
    print('Targets',len(tasks),flush=True)
    if limit:
        tasks=tasks[:limit]
    rows,tests=[],[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(r,v) in enumerate(pool.map(compare,tasks),1):
            rows+=r
            tests+=v
            a=next(q for q in r if q['subset']=='positive_all')
            print(i,a['tic_id'],a['transits'],round(a['score'],3),a['ge'],a['trials'],flush=True)
    files={}
    for name,items in [('direct_null',rows),('direct_rotations',tests)]:
        p=(dest if smoke else CAT)/(name+'.csv.gz')
        write(p,items)
        files[p.name]=sha(p)
    stats=dict(stars=len(tasks),trials=len(tests)-len(tasks),narrow=Counter(r['subset'] for r in rows if r['tail']<.01),
               tests=Counter(r['subset'] for r in rows))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

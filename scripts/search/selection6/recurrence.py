"""Look for additional pulses conditioned on the observed time of a single event.

Each compatibility count uses the same orbit draw for contact, duration,
photometric scale and recurrence. An empty finite draw set is inconclusive.
The trigger's time and width define the trial windows. A trial is a check
on the parent signal, never a fresh independent discovery.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
from scripts.common.pulse_search import fit_pulse
from scripts.search.selection3_review import write_table,clean
from . import OUT,ROOT,CAT,CONTROL,load,dump,sha
from .roster import BATCHES,records
from .diagnose import sectors

DEST=OUT/'recurrence'


def compatible(z,e):
    p=z['period']
    t,w=e['center_btjd'],e['duration_days']
    amp=e.get('raw_ppm')
    snr=e.get('raw_snr')
    d=z['duration']
    dt=abs((t-z['t0']+p/2)%p-p/2)
    contact=dt<.5*(np.maximum(.02,d)+max(.02,w))
    crossing=(z['impact']<1)&z['detached']
    joint=contact&crossing
    scale=joint & (d>=w/2.2) & (d<=w/.4)
    point=z['amplitude_point']*1.e6
    raw_error=amp/snr if amp and snr else None
    if raw_error and amp>0 and e['primary_scale']=='FLAME':
        plausible=scale & (1.5*point>=amp-2*raw_error)
        fiducial=plausible & z['usable'] & (1.5e6*z['amplitude']>=amp-2*raw_error)
    else:
        plausible=fiducial=np.zeros(len(d),bool)
    core=fiducial & (dt<=.5*w)
    out=dict(geometry_contact=sum(joint),duration_contact=sum(scale),point_compatible=sum(plausible),
             compact_compatible=sum(fiducial),core_compatible=sum(core),raw_error=raw_error)
    if plausible.any():
        for k,v in [('point_ppm',point),('duration',d),('m2',z['m2']),('p',p)]:
            out[k+'_p50']=np.median(v[plausible])
    return out,plausible


def other_centers(series,c,width,periods):
    """Cache template fits at the nearest cadence to the conditional prediction."""
    grids=[]
    for meta,lc in series:
        t=lc['time']
        dt=float(meta['search_bin_days'])
        values=np.arange(t[0]+1.,t[-1]-1.,dt)
        if not len(values):
            continue
        scale=min(meta['duration_scales'],key=lambda s:abs(s['duration_days']-width))['score_scale']
        raw=lc['flux']
        evaluated={}
        first=np.ceil((values[0]-c)/periods).astype(int)
        last=np.floor((values[-1]-c)/periods).astype(int)
        count=np.maximum(0,1+last-first)
        if not count.any():
            continue
        ix=np.repeat(np.arange(len(periods)),count)
        n=first[ix]+np.arange(len(ix))-np.repeat(np.cumsum(count)-count,count)
        rest=n!=0
        ix,n=ix[rest],n[rest]
        if not len(ix):
            continue
        j=np.clip(np.rint((c+n*periods[ix]-values[0])/dt).astype(int),0,len(values)-1)
        for a in np.unique(j):
            f=fit_pulse(t,raw,values[a],width,bin_days=dt)
            if f:
                # The width-specific sector scale comes from the signed discovery scan.
                evaluated[a]=(f['amplitude_ppm'],f['error_ppm']*max(1.,scale))
        for i,cy,k in zip(ix,n,j):
            if k in evaluated:
                y,err=evaluated[k]
                grids.append((i,cy,y,err,meta['sector'],values[k]))
    if not grids:
        return []
    items=sorted(grids,key=lambda row:(row[0],row[1],row[3]))
    return [x for i,x in enumerate(items) if i==0 or x[:2]!=items[i-1][:2]]


def repeats(e,z,gate,series,rec):
    where=np.flatnonzero(gate)
    result=dict(with_other=0,detectable_other=0,weak_other=0,supported=0)
    if not len(where):
        return result,None
    c,w=e['center_btjd'],e['duration_days']
    ep=other_centers(series,c,w,z['period'][gate])
    if not ep:
        return result,None
    idx,cy,y,err,s,centers=np.array(ep).T
    take,lo,count=np.unique(idx.astype(int),return_index=True,return_counts=True)
    a=np.add.reduceat(y/err**2,lo)
    b=np.add.reduceat(err**-2,lo)
    mean,sem=a/b,1/np.sqrt(b)
    above=np.add.reduceat((y>0).astype(int),lo)
    snr=mean/sem
    delta=(mean-e['raw_ppm'])/np.hypot(sem,rec['raw_error'])
    predicted=e['raw_ppm']/sem
    consistent=(snr>=3.)&(abs(delta)<=3)&(above>=.6*count)
    result.update(with_other=len(take),detectable_other=sum(predicted>=6),
                  weak_other=sum((predicted>=6)&(snr<3)&(delta<-3)),
                  supported=sum(consistent),median_other_snr=np.median(snr),
                  min_other_snr=np.min(snr),max_other_snr=np.max(snr))
    j=np.argmax(np.where(consistent,snr,-np.inf)) if consistent.any() else np.argmax(snr)
    result.update(chosen_draw=where[take[j]],other_epochs=count[j],other_positive=above[j],
                  observed_other_snr=snr[j],other_ppm=mean[j],other_err=sem[j],
                  same_height_delta=delta[j],expected_other_snr=predicted[j],
                  prediction_period=z['period'][where[take[j]]])
    sl=slice(lo[j],lo[j]+count[j])
    extra=dict(cycle=cy[sl].astype(int).tolist(),sector=s[sl].astype(int).tolist(),
               center_btjd=centers[sl].tolist(),amplitude_ppm=y[sl].tolist(),rescaled_error_ppm=err[sl].tolist())
    return result,extra


def analyze(task):
    part,sid=task
    base=BATCHES[part]
    src=base/'screen/targets'/(sid+'.json')
    path=DEST/'targets'/src.name
    if path.exists() and load(path)['signature']==sha(src):
        return
    a=load(src)
    events=[e for e in a['events'] if e['kind']=='single']
    if not events:
        return
    target=base/'targets'/src.name
    assert a['signature']==sha(target)
    survey=load(target)
    t=survey['match']
    sample=ROOT/t['orbit_sample_path']
    assert sha(sample)==t['sample_sha256']
    with np.load(sample) as file:
        z={k:file[k] for k in ('period','t0','duration','amplitude_point','amplitude',
                                'impact','detached','usable','m2')}
    series=None
    checks=[]
    for e in events:
        stats,which=compatible(z,e)
        if which.any() and series is None:
            series=[(r['sector'],d) for r,d in sectors(survey,base)]
        rep,detail=repeats(e,z,which,series,stats)
        row=dict(source_id=sid,tic_id=e['tic_id'],event_id=e['event_id'],sample=part,
                 sector=e['sector'],**stats,**rep)
        assert row['geometry_contact']>=row['duration_contact']>=row['point_compatible']
        assert row['point_compatible']>=row['compact_compatible']>=row['core_compatible']
        assert row['point_compatible']>=row['with_other']>=row['detectable_other']>=row['weak_other']
        checks.append(dict(stats=row,other=detail))
    dump(path,clean(dict(signature=sha(src),checks=checks)))


def collect(full):
    rows=[]
    hashes={}
    for path in sorted((DEST/'targets').glob('*.json')):
        item=load(path)
        a=item['checks'][0]['stats']
        assert item['signature']==sha(BATCHES[a['sample']]/'screen/targets'/path.name)
        hashes[path.stem]=sha(path)
        rows.extend(r['stats'] for r in item['checks'])
    assert len(rows)==len({r['event_id'] for r in rows})
    if full:
        assert len(rows)==sum(load(d/'screen/summary.json')['single']['events'] for d in BATCHES.values())
    counts=dict(total=len(rows),sources=len(hashes))
    for key in ['geometry_contact','duration_contact','point_compatible','compact_compatible',
                'core_compatible','with_other','detectable_other','weak_other','supported']:
        counts[key]=sum(r[key]>0 for r in rows)
    write_table(DEST/'checks.csv',rows)
    dump(DEST/'signatures.json',hashes)
    dump(DEST/'summary.json',counts)
    print(counts,flush=True)


def run(watch,workers,smoke):
    global DEST
    if smoke:
        DEST=OUT/'smoke/recurrence'
    (DEST/'targets').mkdir(exist_ok=True,parents=True)
    files=[Path(__file__),Path(__file__).with_name('diagnose.py'),Path(__file__).with_name('orbits.py'),
           ROOT/'scripts/common/pulse_search.py',CAT/'targets.csv',
           *[d/'screen/manifest.json' for d in BATCHES.values()]]
    marker=DEST/'manifest.json'
    state={str(f.relative_to(ROOT)):sha(f) for f in files}
    if marker.exists() and not smoke:
        assert state==load(marker)
    else:
        dump(marker,state)
    seen=set()
    with ProcessPoolExecutor(workers) as pool:
        while True:
            final=all((d/'screen/summary.json').exists() for d in BATCHES.values())
            tasks=[(part,p.stem) for part,d in BATCHES.items() for p in sorted((d/'screen/targets').glob('*.json'))
                   if p.stem not in seen and (not smoke or p.stem in smoke or int(p.stem) in CONTROL)]
            for i,_ in enumerate(pool.map(analyze,tasks,chunksize=8),1):
                if i%1000==0:
                    print('Processed',i,len(tasks),flush=True)
            seen.update(s for _,s in tasks)
            print('Read',len(seen),'new',len(tasks),flush=True)
            if smoke or final:
                break
            if not watch:
                return
            time.sleep(300)
    collect(not smoke)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',nargs='+')
    run(**vars(cli.parse_args()))

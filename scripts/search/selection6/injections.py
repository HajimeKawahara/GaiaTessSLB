"""Sparse, stratified pulse injections into archived, binned TESS light curves.

This is conditional recovery of timed triggers, not the selection efficiency
of self-lensing binaries. Do not use the fractions for occurrence rates.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from . import ROOT,OUT,CAT,load,dump,sha,fast,CONTROL
from .survey import periodic
from .diagnose import sectors
from .roster import BATCHES,records
from scripts.common.pulse_search import template,fit_pulse,robust_sigma
from scripts.search.search_compact import harmonic_residual
from scripts.search.selection3_review import clean,write_table

DEST=OUT/'injections'
SEED=20261223
AMPS={'isolated':(1000,3000,5000),'periodic':(300,1000,3000)}
MAG=[12.,13.5,14.]


def selection(limit):
    """Deterministic selection without looking at data or triggers."""
    strata=defaultdict(list)
    for row in records(CAT/'targets.csv'):
        sid=row['source_id']
        if int(sid) in CONTROL:
            continue
        method='periodic' if float(row['period_days'])<50 else 'isolated'
        mag=int(np.searchsorted(MAG,float(row['g_mag']),side='right'))
        sample=('prior' if row['new_source']=='False' else
                'no_nss' if row['no_nss_solution']=='True' else 'remaining_new')
        strata[method,mag,sample].append((sid,row['sample']))
    rng=np.random.default_rng([SEED,184])
    result=[]
    for (method,mag,sample),rows in sorted(strata.items()):
        for j in rng.permutation(len(rows))[:limit]:
            sid,batch=rows[j]
            result.append(dict(source_id=sid,batch=batch,method=method,mag=mag,subset=sample))
    assert len({r['source_id'] for r in result})==len(result)
    return result


def integrate(delta,w,dt):
    """Approximate the binned central-transit profile by seven exposure samples."""
    signal=np.zeros_like(delta,dtype=float)
    for k in range(-3,4):
        signal+=template(delta+k*dt/7,0,w)
    return signal/7


def isolated(data,rng,info):
    width=.5
    for i in rng.permutation(len(data)):
        z,lc=data[i]
        meta=z['sector']
        t,y=lc['time'],lc['flux']
        dt=meta['search_bin_days']
        if np.ptp(t)<=4.5:
            continue
        for epoch in rng.uniform(t[0]+2.,t[-1]-2.,40):
            baseline=fit_pulse(t,y,epoch,width,bin_days=dt)
            if baseline:
                break
        else:
            continue
        widths=[u['duration_days'] for u in meta['duration_scales']]
        assert .5 in widths
        signal=integrate(t-epoch,width,dt)
        info.update(usable=True,width=width,center=epoch,sector=meta['sector'],cycles=1,
                    provenance=meta['provenance'],ideal_error_ppm=baseline['error_ppm'])
        for ppm in (0,*AMPS['isolated']):
            ev=z['events'] if ppm==0 else fast.search(t,y+signal*(ppm/1.e6),widths,dt)[0]
            best=max((u['score'] for u in ev if u['sign']==1 and abs(u['center_btjd']-epoch)<width/2),default=0.)
            info['score_'+str(ppm)]=best
            info['match_'+str(ppm)]=bool(best>=6)
        return


def wrap(t,p):
    return (t+p/2)%p-p/2


def recurrent(data,rng,info,solution):
    if not data or not solution:
        return
    p,dp=info['period_days'],info['sigma_period_days']
    width=info['expected_duration_days']
    if not 0<width<.20*(p-3*dp):
        info.update(reason='duration outside the BLS interval')
        return
    period=p+dp*rng.uniform(-2,2)
    times=np.concatenate([lc['time'] for r,lc in data])
    bin_days=np.array([r['sector']['search_bin_days'] for r,lc in data])
    cadence=float(np.median(bin_days))
    order=np.argsort(times)
    # Draw a random phase, conditional on at least two distinct covered pulses.
    for epoch in np.min(times)+period*rng.random(60):
        shown=set()
        signals=[]
        for (row,lc),dt in zip(data,bin_days):
            t=lc['time']
            delta=wrap(t-epoch,period)
            core=abs(delta)<.5*width
            n,c=np.unique(np.rint((t[core]-epoch)/period).astype(int),return_counts=True)
            shown.update(n[c>=max(3,.7*width/dt)])
            signals.append(integrate(delta,width,dt))
        if len(shown)>=2:
            break
    else:
        info.update(reason='fewer than two covered centers in the trial phases')
        return
    centers=epoch+period*np.array(sorted(shown))
    eff=np.sum(np.concatenate(signals)**2)
    noise=robust_sigma(np.diff(np.concatenate([v['search_flux'] for r,v in data])[order]))/np.sqrt(2)
    info.update(usable=True,center=epoch,width=width,fold_days=period,cycles=len(shown),
                ideal_error_ppm=1.e6*noise/np.sqrt(eff))
    for ppm in (0,*AMPS['periodic']):
        if ppm:
            res=[harmonic_residual(lc['time'],lc['flux']+sig*(ppm/1.e6),p)[0]
                 for (row,lc),sig in zip(data,signals)]
            peak=periodic(times[order],np.concatenate(res)[order],p,dp,width,cadence)
        else:
            peak=solution
        if not peak:
            info['match_'+str(ppm)]=False
            continue
        dc=abs(wrap(centers-peak['center_btjd'],peak['period_days']))
        aligned=np.mean(dc<width/2)
        strength=peak['formal_depth_snr']
        info['score_'+str(ppm)]=strength
        info['alignment_'+str(ppm)]=aligned
        info['match_'+str(ppm)]=bool(strength>=6 and aligned>=.8)


def inject(r):
    sid=r['source_id']
    base=BATCHES[r['batch']]
    output=DEST/'targets'/(sid+'.json')
    source=base/'targets'/output.name
    if output.exists() and load(output)['input']==sha(source):
        return
    survey=load(source)
    assert survey['complete'] and survey['source_id']==sid
    t=survey['match']
    info=dict(**r,tic_id=t['tic_id'],g_mag=t['g_mag'],period_days=float(t['period_days']),
              sigma_period_days=float(t['period_error_days']),expected_duration_days=float(t['duration_days']),
              expected_ppm=float(t['pulse_ppm']),input=sha(source),usable=False)
    rng=np.random.default_rng([int(sid),SEED,47])
    data=list(sectors(survey,base))
    assert len(data)==survey['searched_sectors']
    if r['method']=='isolated':
        isolated(data,rng,info)
    else:
        recurrent(data,rng,info,survey['periodic_result'])
    if not info['usable'] and 'reason' not in info:
        info.update(reason='no usable series or window')
    if info['usable']:
        info['preexisting']=info['match_0']
        for ppm in AMPS[r['method']]:
            info['recovered_'+str(ppm)]=info['match_'+str(ppm)] and not info['preexisting']
    dump(output,clean(info))


def collect(cohort):
    rows=[]
    for r in cohort:
        path=DEST/'targets'/(r['source_id']+'.json')
        item=load(path)
        assert item['input']==sha(BATCHES[r['batch']]/'targets'/path.name)
        assert all(item[k]==v for k,v in r.items())
        rows.append(item)
    bins=[]
    for method,amps in AMPS.items():
        for subset in ('all','no_nss','remaining_new','prior'):
            for mag in (-1,0,1,2,3):
                selected=[r for r in rows if r['method']==method and
                          (subset=='all' or r['subset']==subset) and (mag==-1 or r['mag']==mag)]
                if not selected:
                    continue
                usable=[r for r in selected if r['usable']]
                sample=[r for r in usable if not r['preexisting']]
                result=dict(method=method,subset=subset,mag=mag,selected=len(selected),
                            usable=len(usable),preexisting=len(usable)-len(sample),tested=len(sample))
                for ppm in amps:
                    result['recovered_'+str(ppm)]=sum(r['recovered_'+str(ppm)] for r in sample)
                bins.append(result)
                if subset=='all' and mag==-1:
                    print(result,flush=True)
    write_table(DEST/'injections.csv',rows)
    write_table(DEST/'recovery.csv',bins)
    dump(DEST/'summary.json',dict(total=len(rows),seed=SEED,mag_edges=MAG,ppm=AMPS,
               breakdown=[b for b in bins if b['subset']=='all' and b['mag']==-1],
               skipped=Counter(r['reason'] for r in rows if not r['usable'])))


def run(workers,limit,watch,smoke):
    global DEST
    if smoke:
        DEST=OUT/'smoke/injections'
    (DEST/'targets').mkdir(exist_ok=True,parents=True)
    cohort=selection(limit)
    if smoke:
        early=[]
        for r in cohort:
            f=BATCHES[r['batch']]/'targets'/(r['source_id']+'.json')
            if f.exists() and load(f)['complete']:
                early.append(r)
        cohort=[r for method in AMPS for r in [a for a in early if a['method']==method][:smoke]]
    inputs=[Path(__file__),CAT/'targets.csv',ROOT/'scripts/common/pulse_search.py',
            ROOT/'scripts/search/search_compact.py',OUT/'local_snr.so',
            *[Path(__file__).with_name(k+'.py') for k in ('fast','survey','diagnose','roster')],
            *[d/'run_manifest.json' for d in BATCHES.values()]]
    state=dict(files={str(p.relative_to(ROOT)):sha(p) for p in inputs},limit=limit)
    marker=DEST/'manifest.json'
    if marker.exists() and not smoke:
        assert state==load(marker)
    else:
        dump(marker,state)
    write_table(DEST/'cohort.csv',cohort)
    seen=set()
    with ProcessPoolExecutor(workers) as pool:
        while True:
            final=all(load(v/'progress.json')['stage']=='complete' for v in BATCHES.values())
            ready=[]
            for r in cohort:
                sid=r['source_id']
                file=BATCHES[r['batch']]/'targets'/(sid+'.json')
                if sid not in seen and file.exists() and load(file)['complete']:
                    ready.append(r)
            for r,_ in zip(ready,pool.map(inject,ready)):
                seen.add(r['source_id'])
                if len(seen)%100==0:
                    print('Injected',len(seen),flush=True)
            print('Ready',len(seen),'of',len(cohort),'new',len(ready),flush=True)
            if len(seen)==len(cohort):
                break
            if not watch:
                return
            assert not final
            time.sleep(360)
    collect(cohort)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--limit',type=int,default=120)
    cli.add_argument('--smoke',type=int,default=0)
    run(**vars(cli.parse_args()))

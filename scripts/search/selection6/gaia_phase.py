"""Check recurring Gaia G flux excursions at the combined TESS and Gaia clocks.

Collapse coincident transit times before counting observations. Use the
mean of clipped standardized residuals per orbital visit. Giving each
cycle one vote limits the effects of rapid scan groups. Score both the
total and the signal excluding its largest cycle. The baseline and
standardization are the same at every tested phase of the same mask.

The true time is tested as recorded. For phase comparisons integrate all
nonempty intervals between exact inclusion boundaries. In a separate
experiment apply a common phase fraction to every clock for a source
and repeat the source and population maxima. These tests check the
observed data at specified phases. The clock lists can overlap and the
measurements are contemporaneous with some astrometric and velocity
measurements. The field uncertainties, source variability and phase
exchangeability assumptions do not imply a survey false alarm rate.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from .catalog import write
from .census import source

SEED=374106
TRIALS=4095
FLOOR=-10000.
CLIP=7.
MERGE=60./86400.
CENTRAL='projection'
KINDS=('rise','dip',CENTRAL)
MASKS=('use','strict','late')
INPUTS={'gaia_light':'gaia_light','gaia_extra':'gaia_windows',
        'pulse_light':'pulse_light','coverage':'coverage_windows'}


def home(preview,name):
    return OUT/'smoke'/name if preview and name not in ('gaia_light','gaia_windows') else CAT


def inputs(pins,preview):
    # Deduplicate clocks within and across prior archives by numeric tuple.
    events=defaultdict(dict)
    links=[]
    for prefix,stage in INPUTS.items():
        root=home(preview,stage)
        clocks={q['clock']:q for q in source(root/(prefix+'_tests.csv.gz'),pins)
                if q['mask']=='strict' and q['band']=='g'}
        linked=set()
        for r in source(root/(prefix+'_links.csv.gz'),pins):
            q=clocks[r['clock']]
            linked.add(r['clock'])
            sid=q['source_id']
            assert sid==r['source_id'] and r['tic_id']==q['tic_id']
            k=tuple(map(float,(q['period_days'],q['center_btjd'],q['width_days'])))
            kind={'1':'rise','-1':'dip','':CENTRAL}[r['sign']]
            if k not in events[sid]:
                events[sid][k]=dict(source_id=sid,tic_id=q['tic_id'],
                                    phase_id=sid+'.g'+str(len(events[sid])+1),
                                    period_days=k[0],center_btjd=k[1],width_days=k[2],kinds=set())
            v=events[sid][k]
            v['kinds'].add(kind)
            links.append(dict(source_id=sid,tic_id=q['tic_id'],phase_id=v['phase_id'],kind=kind,
                           prefix=prefix,clock=q['clock'],origin=r['origin'],key=r['key']))
        assert linked==clocks.keys()
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in events}
    assert stars.keys()==events.keys()
    phot=defaultdict(list)
    seen=set()
    for prefix in ('gaia_light','extra_light','coverage_light'):
        root=home(preview,prefix)
        now=set()
        for r in source(root/(prefix+'_samples.csv.gz'),pins):
            sid=r['source_id']
            if r['band']!='g' or sid not in stars or sid in seen:
                continue
            assert stars[sid]['tic_id']==r['tic_id']
            if r['use']=='True':
                phot[sid].append((float(r['btjd']),float(r['flux']),float(r['flux_error']),
                                  r['strict']=='True',r['transit_id']))
            now.add(sid)
        seen.update(now)
    tasks=[]
    for sid,records in events.items():
        s=stars[sid]
        groups=['reference'] if s['control_tic'] else ['all']
        if s['no_nss_solution']=='True' and not s['control_tic']:
            groups.append('without_nss')
        tasks.append((sid,groups,list(records.values()),sorted(phot[sid])))
    return tasks,links


def merged(raw,mask):
    # Within one minute of the first transit in a group use one median
    # flux and uncertainty, without decreasing the single-observation error.
    cells=[]
    for r in raw:
        if mask!='use' and not r[3]:
            continue
        if mask=='late' and r[0]<0.:
            continue
        if not cells or r[0]-cells[-1][0][0]>MERGE:
            cells.append([])
        cells[-1].append(r)
    times=[]
    ids=[]
    for cluster in cells:
        a=np.array([r[:3] for r in cluster])
        times.append(np.median(a,axis=0))
        ids.append(' '.join(r[4] for r in cluster))
    t,y,e=np.array(times).reshape((-1,3)).T
    original=sum(map(len,cells))
    info=dict(mask=mask,raw_count=original,unique=len(cells),combined=original-len(cells))
    if len(y)<10 or np.median(y)<=0.:
        return info,None
    baseline=np.median(y)
    scatter=1.482602218505602*np.median(abs(y-baseline))
    floor=np.maximum(scatter,e)
    z=np.clip((y-baseline)/floor,-CLIP,CLIP)
    info.update(baseline=baseline,scatter=1.e6*scatter/baseline)
    return info,(t,1.e6*(y-baseline)/baseline,1.e6*floor/baseline,z,ids)


def levels(phase,width,shift,z):
    """Both signs per phase, averaging many samples of one conjunction."""
    diff=phase[None,:]-shift[:,None]
    cycle=np.rint(diff)
    row,col=np.nonzero(abs(diff-cycle)<.5*width)
    count=np.zeros(len(shift),int)
    out=np.full((2,len(shift)),FLOOR)
    if not len(row):
        return count,out
    n=cycle[row,col]
    start=np.flatnonzero(np.r_[True,(np.diff(row)!=0)|(np.diff(n)!=0)])
    visit=np.add.reduceat(z[col],start)/np.diff(np.r_[start,len(col)])
    index=row[start]
    count=np.bincount(index,minlength=len(shift))
    begin=np.flatnonzero(np.r_[True,np.diff(index)!=0])
    good=count[index[begin]]>1
    j=index[begin][good]
    for h,x in enumerate((visit,-visit)):
        total=np.add.reduceat(x,begin)[good]
        peak=np.maximum.reduceat(x,begin)[good]
        out[h,j]=np.minimum(total/np.sqrt(count[j]),np.sqrt(2.)*(total-peak)/np.sqrt(count[j]-1))
    return count,out


def phase_bank(phase,width,z):
    assert 0.<width<1. and np.all(np.diff(phase)>0.)
    # Between successive boundaries both window membership and the
    # partition into visits are fixed. A change of cycle number at half
    # an orbit is outside the window.
    edges=np.unique(np.r_[0.,1.,np.remainder(phase-width*.5,1.),np.remainder(phase+width*.5,1.)])
    mid=(edges[1:]+edges[:-1])*.5
    count,stat=levels(phase,width,np.r_[0.,mid],z)
    return edges,count,stat


def summarize(t,v,idx,phase,cycle,events):
    if not len(idx):
        return
    times,ppm,sigma,z,ids=t
    means=[]
    for n,sub in groupby(idx,key=lambda j:int(cycle[j])):
        group=list(sub)
        means.append(float(np.mean(ppm[group])))
        for j in group:
            events.append(dict(phase_id=v['phase_id'],source_id=v['source_id'],tic_id=v['tic_id'],
                  mask=v['mask'],transit_ids=ids[j],cycle=n,btjd=times[j],offset_days=(phase[j]-n)*v['period_days'],
                  ppm=ppm[j],error_ppm=sigma[j],clipped_z=z[j]))
    assert len(means)==v['visits']
    v.update(mean_ppm=np.mean(means),positive=sum(x>0 for x in means),min_ppm=min(means),max_ppm=max(means))


def evaluate(job):
    (sid,groups,clocks,raw),trials=job
    shifts=np.random.default_rng([SEED,int(sid)]).random(trials)
    maxima={}
    records=[]
    events=[]
    for mask in MASKS:
        info,series=merged(raw,mask)
        for event in clocks:
            kinds=event['kinds']
            for k in kinds:
                if (mask,k) not in maxima:
                    maxima[mask,k]=np.full(trials+1,FLOOR)
            q=dict(event,**info,groups=' '.join(groups),kinds=' '.join(sorted(kinds)),
                   inside=0,visits=0,usable=bool(series is not None))
            records.append(q)
            if series is None:
                continue
            times,_,_,z,_=series
            period,c,w=map(q.get,('period_days','center_btjd','width_days'))
            phase=(times-c)/period
            width=w/period
            edges,count,stat=phase_bank(phase,width,z)
            lengths=np.diff(edges)
            cycle=np.rint(phase).astype(int)
            idx=np.flatnonzero(abs(phase-cycle)<.5*width)
            q.update(inside=len(idx),visits=int(count[0]),cells=len(lengths),
                     repeat_fraction=lengths[count[1:]>=2].sum())
            assert len(set(cycle[idx]))==q['visits']
            summarize(series,q,idx,phase,cycle,events)
            cells=np.searchsorted(edges,shifts,side='right')
            for kind in sorted(kinds):
                h=1 if kind=='dip' else 0
                test=stat[h]
                score=test[0]
                old=maxima[mask,kind]
                old[0]=max(old[0],score)
                np.maximum(old[1:],test[cells],out=old[1:])
                if count[0]<2:
                    assert score==FLOOR
                    continue
                assert score>FLOOR and q['repeat_fraction']>0.
                extreme=test[1:]>=score-1.e-10
                nplus=count[1:]>=count[0]
                prefix=kind+'_'
                q[prefix+'score']=score
                q[prefix+'tail']=lengths[extreme].sum()/q['repeat_fraction']
                span=lengths[nplus].sum()
                if span:
                    q[prefix+'matched_tail']=lengths[extreme&nplus].sum()/span
    peaks=[]
    for (mask,kind),v in sorted(maxima.items()):
        subset=[q for q in records if q['mask']==mask and kind in q['kinds'].split()]
        eligible=[q for q in subset if q['visits']>=2]
        head=dict(source_id=sid,tic_id=clocks[0]['tic_id'],mask=mask,kind=kind,groups=' '.join(groups),
                  clocks=len(subset),eligible=len(eligible),trials=trials,
                  supported=np.count_nonzero(v[1:]>FLOOR))
        if eligible:
            best=max(eligible,key=lambda q:q[kind+'_score'])
            assert v[0]==best[kind+'_score']
            ge=np.count_nonzero(v[1:]>=v[0]-1.e-10)
            matched=np.count_nonzero(v[1:]>FLOOR)
            head.update(phase_id=best['phase_id'],score=v[0],visits=best['visits'],ppm=best['mean_ppm'],
                        ge=ge,tail=(1.+ge)/(trials+1.),supported_tail=(1.+ge)/(matched+1.))
        peaks.append(head)
    return records,events,peaks,maxima


def combine(peaks,maxima,trials):
    results=[]
    for (group,mask,kind),v in sorted(maxima.items()):
        pool=[q for q in peaks if q['kind']==kind and q['mask']==mask and group in q['groups'].split()]
        head=dict(group=group,mask=mask,kind=kind,stars=len(pool),tests=sum(q['clocks'] for q in pool),
                  trials=trials,supported=np.count_nonzero(v[1:]>FLOOR))
        eligible=[q for q in pool if q['eligible']]
        head.update(eligible_stars=len(eligible),eligible_tests=sum(q['eligible'] for q in eligible))
        for q in eligible:
            ge=np.count_nonzero(v[1:]>=q['score']-1.e-10)
            q[group+'_ge']=ge
            q[group+'_tail']=(ge+1.)/(trials+1.)
        if eligible:
            winner=max(eligible,key=lambda q:q['score'])
            assert winner['score']==v[0]
            head.update({k:winner[k] for k in ('source_id','tic_id','phase_id','score','visits','ppm')})
            head.update(ge=winner[group+'_ge'],tail=winner[group+'_tail'])
        results.append(head)
    return results


def run(smoke,preview,workers,trials):
    assert trials>=3 and (smoke or (trials==TRIALS and not preview))
    pins={}
    tasks,links=inputs(pins,preview)
    print('Stars',len(tasks),'links',len(links),'trials',trials,flush=True)
    folder=(OUT/'smoke' if smoke else OUT)/'gaia_phase'
    folder.mkdir(exist_ok=True,parents=True)
    maxima={}
    stars=[]
    events=[]
    clocks=[]
    with ProcessPoolExecutor(workers) as pool:
        for j,(scores,points,peaks,highs) in enumerate(pool.map(evaluate,[(r,trials) for r in tasks])):
            stars.extend(peaks)
            events.extend(points)
            clocks.extend(scores)
            for group in tasks[j][1]:
                for (mask,kind),value in highs.items():
                    key=group,mask,kind
                    if key not in maxima:
                        maxima[key]=value.copy()
                    else:
                        np.maximum(maxima[key],value,out=maxima[key])
            if j%200==199:
                print(j+1,len(clocks),len(events),flush=True)
    extreme=combine(stars,maxima,trials)
    path=folder/'maxima.npz'
    np.savez_compressed(path,**{'.'.join(k):v for k,v in sorted(maxima.items())})
    files={path.name:sha(path)}
    for label,group in [('links',links),('clocks',clocks),('stars',stars),('visits',events),('extremes',extreme)]:
        dest=(folder if smoke else CAT)/('gaia_phase_'+label+'.csv.gz')
        write(dest,clean(group))
        files[dest.name]=sha(dest)
    strict=[q for q in clocks if q['mask']=='strict']
    assert len(strict)*len(MASKS)==len(clocks)
    distinct={q['source_id']:q['combined'] for q in strict}
    stats=dict(stars=len(tasks),clocks=len(strict),links=len(links),trials=trials,tests=len(clocks),
               visits=len(events),peaks=len(stars),groups=len(extreme),
               merged=sum(distinct.values()),affected=sum(v>0 for v in distinct.values()),
               strict_repeats=sum(q['visits']>=2 for q in strict))
    dump(folder/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

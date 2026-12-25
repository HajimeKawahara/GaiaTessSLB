"""Estimate the effect of shorter-period variability on all repeat tests.

Fit only flux outside the candidate windows. Use the same times, durations,
clipping rules and (for comparisons) errors as the original local fits.
Keep measurements without a valid training span in a separate count.
Re-estimated errors and shifted masks do not enter the combined score.
Models trained on the same star are correlated with the discovery search.
"""
import argparse
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.common.pulse_search import fit_pulse
from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import CAT,OUT,ROOT,load,dump,sha
from .catalog import write
from .census import BATCH
from .epoch_checks import pin
from .overview import rows
from .roster import BATCHES,index
from .variability import predict, MODES, ASTEROID


def paths(r):
    if r['sample'] in ('faint','edge'):
        return BATCH[r['sample']][1]
    return BATCHES[r['sample']]


def series(q,s,pins):
    local=paths(q)
    target=local/'targets'/(q['source_id']+'.json')
    pin(pins,target)
    star=load(target)['match']
    assert (star['source_id'],star['tic_id'])==(q['source_id'],q['tic_id'])
    from_disk=local/'sectors'/f"{q['source_id']}_s{s:04d}.json"
    pin(pins,from_disk)
    m=load(from_disk)['sector']
    assert m['source_id']==q['source_id'] and m['sector']==s
    f=local/'processed'/(m['label']+'.npz')
    pin(pins,f)
    with np.load(f) as z:
        t,y=z['time'],z['flux']
    assert np.all(np.isfinite(t+y)) and len(t)==m['usable_30min_bins']
    return t,y,float(m['search_bin_days'])


def filter_model(t,y,dt,c,p,w,avoid=None):
    if avoid is None:
        valid=np.ones(len(t),dtype=bool)
    else:
        valid=abs(t-avoid)>.35
    trained=predict(t[valid],y[valid],dt,c,p,w)
    if trained is None:
        return
    trace,models=trained
    trace.update(excluded=int(sum(~valid)))
    return valid,trace,models


def single(data):
    q,s,visits=data
    pins={}
    t,y,dt=series(q,s,pins)
    c,p,w=map(float,(q[k] for k in ('center_btjd','period_days','fit_duration_days')))
    avoid=None
    if q['tic_id']=='63082902' and s==46:
        pin(pins,ASTEROID)
        avoid=load(ASTEROID)['center_btjd']
    model=filter_model(t,y,dt,c,p,w,avoid)
    results=[]
    for v in visits:
        center=float(v['center_btjd'])
        assert np.isclose(float(v['duration_days']),w) and abs(center-c-int(v['cycle'])*p)<1.e-6
        raw=fit_pulse(t,y,center,w,bin_days=dt)
        assert raw and all(np.isclose(raw[k],float(v[k]),rtol=1.e-6,atol=5.e-5)
                           for k in ('amplitude_ppm','error_ppm')),(q['event_id'],s,raw,v)
        obs={k:q[k] for k in ('source_id','tic_id','event_id','sample')}
        obs.update(sector=s,cycle=int(v['cycle']),center_btjd=center,width_days=w,
                   raw=raw['amplitude_ppm'],error=raw['error_ppm'],status='too short')
        if model is not None:
            valid,trace,models=model
            obs.update(first_frequency=trace['frequencies'][0],
                       per_orbit=p*trace['frequencies'][0],withheld=trace['withheld'],
                       training=trace['training'],excluded=trace['excluded'],status='measured')
            for k in MODES:
                z=fit_pulse(t[valid],y[valid]-models[k],center,w,bin_days=dt)
                if z is None:
                    obs['status']='incomplete refit'
                    break
                obs[str(k)+'_ppm']=z['amplitude_ppm']
                obs[str(k)+'_error']=z['error_ppm']
                if k==0 and avoid is None:
                    assert np.isclose(z['amplitude_ppm'],obs['raw'],rtol=1.e-6,atol=.001)
        results.append(obs)
    spec=None if model is None else trace
    return pins,results,spec


def combine(r,measurements):
    result={k:r[k] for k in ('source_id','tic_id','event_id','sample','new_source',
             'no_nss_solution','kind','priority','period_days','fit_duration_days','fit_snr')}
    use=[q for q in measurements if q['status']=='measured']
    assert len({q['cycle'] for q in measurements})==len(measurements)
    result.update(total=len(measurements),measured=len(use),sectors=len({q['sector'] for q in use}))
    if not use:
        return result
    f={q['sector']:q['first_frequency'] for q in use}
    freq=np.array(list(f.values()))
    result.update(f_min=float(freq.min()),f_max=float(freq.max()),f_median=float(np.median(freq)),
                  dominant_cycles=float(np.median(freq)*float(r['period_days'])))
    for k in ['raw',*MODES]:
        column=k if k=='raw' else str(k)+'_ppm'
        merged=summary([dict(q,amplitude_ppm=q[column],error_ppm=q['error']) for q in use])
        for key in ('ppm','err','snr','other_snr','positive','chi2dof'):
            result[str(k)+'_'+key]=merged.get(key)
    return result


def sources(batch,preview,ids,pins):
    path,output,_=BATCH[batch]
    if preview and batch=='faint':
        path=output/'smoke/catalog'
    base=path/'repeated.csv'
    tested=path/'image_visits.csv.gz'
    for file in (base,tested):
        pin(pins,file)
    events=index(base,'event_id')
    selected=defaultdict(list)
    for r in rows(tested):
        key=r['event_id']
        e=events[key]
        assert (r['width'],r['series'],r['omitted_asteroid'])==(e['preferred_width'],'raw','False')
        if ids and r['tic_id'] not in ids:
            continue
        selected[key,int(r['sector'])].append(r)
    assert {k[0] for k in selected}=={e for e,r in events.items() if not ids or r['tic_id'] in ids}
    for (key,s),group in selected.items():
        yield events[key],s,group


def run(smoke,preview,workers,ids):
    assert smoke or not (preview or ids)
    dest=OUT/('smoke/repeat_variability' if smoke else 'repeat_variability')
    dest.mkdir(exist_ok=True,parents=True)
    pins,files,fits={},{},{}
    queue=[item for batch in BATCH for item in sources(batch,preview,ids,pins)]
    events={q['event_id']:q for q,_,_ in queue}
    if ids:
        assert set(ids)=={q['tic_id'] for q in events.values()}
    groups=defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for j,(source,(inputs,obs,trace)) in enumerate(zip(queue,pool.map(single,queue,chunksize=2),strict=True),1):
            event,s,_=source
            for k,h in inputs.items():
                assert pins.setdefault(k,h)==h
            key=event['event_id']
            groups[key].extend(obs)
            fits.setdefault(key,{})[str(s)]=trace
            if not j%250:
                print('Sectors',j,len(queue),flush=True)
    stats=[]
    for k,result in groups.items():
        row=combine(events[k],sorted(result,key=lambda r:r['cycle']))
        stats.append(row)
        if row['tic_id'] in ('140165226','232617745','274625582','440909981') or row['priority']=='reference':
            print(row['tic_id'],k,row['measured'],row['total'],
                  *[round(row.get(str(n)+'_snr',0),3) for n in ['raw',*MODES]],flush=True)
    records=[q for g in groups.values() for q in g]
    table=dest if smoke else CAT
    for name,data in [('repeat_variability.csv',stats),('variability_visits.csv.gz',records)]:
        write(table/name,clean(data))
        files[name]=sha(table/name)
    dump(dest/'frequencies.json',clean(fits))
    files['frequencies.json']=sha(dest/'frequencies.json')
    info=dict(clocks=len(stats),stars=len({q['source_id'] for q in stats}),sectors=len(queue),
              visits=len(records),status=Counter(q['status'] for q in records),
              complete=sum(r['total']==r['measured'] for r in stats))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=info))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--ids',nargs='+')
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

"""Test selected direct, polarity and preliminary-RVS clocks against Gaia epochs.

Input periods and centers are frozen before the fit. Use both nodes,
the astrometric-only fit for fewer than nine valid velocities and
the separate epoch RV status check. A single epoch constrains phase
alone. The fitted companion scales depend on the primary assumptions.
For --lia use a free period near the preliminary RVS period, initializing
both node choices from that table. This can differ from the OpenOrbit
period basin. The fit conditions on a candidate solution in either case.
"""
import argparse
from collections import Counter
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import ROOT, OUT, CAT, FITS, load, dump, sha
from . import direct_inputs, epoch_checks as ep, dynamics, rv, repeat_orbits
from .alternate_checks import dump_record
from .catalog import write
from .census import BATCH,source
from .roster import BATCHES


def product(star,kind,smoke,pins):
    sid=star['source_id']
    flag=star[direct_inputs.epoch_inputs.PRODUCTS[kind][-1]].lower()=='true'
    path=direct_inputs.locate(star,kind,smoke)
    if not path:
        assert not flag,(sid,kind)
        return None
    folder,request,file=path
    meta=load(request)
    assert meta['source_id']==sid and meta['complete'] and meta['rows']
    ep.pin(pins,request)
    ep.pin(pins,file,meta['sha256'])
    for key,digest in [('original_request','original_request_sha256'),('derived_from','source_sha256')]:
        if key in meta:
            ep.pin(pins,ROOT/meta[key],meta[digest])
    return folder


def compare(star,r,al,velocity,has_rv):
    sid=r['source_id']
    c,p,w=[float(r[k]) for k in ('center_btjd','period_days','duration_days')]
    epochs=sorted(set(map(int,r['cycles'].split())))
    assert len(epochs)==int(r['n_epochs'])
    times=[c+n*p for n in epochs] or [c]
    event=dict(event_id=r['test_id'],kind='single' if len(times)==1 else 'repeat',
               period_days=p,duration_days=w,center_btjd=c)
    if has_rv:
        record=rv.check(star,event,[],times)
    else:
        record=dict(source_id=sid,starts=rv.starts(star,[]),centers=times,
                    duration=w,period=p,valid=dict(n=0))
    result,main,strict=repeat_orbits.solve(star,record,al,velocity)
    if 'fixed_clock' in result:
        # In the AL-only problem the epoch and period were constrained
        # separately. Offer the lower minimum to the wider model.
        history=[]
        for _ in range(3):
            fixed=result['fixed_clock']
            joint=dict(free=main['fits']['free'],**fixed)
            if main['ordered'] and repeat_orbits.ordered(joint):
                break
            history.append({k:h['chi2'] for k,h in joint.items()})
            seeds=[dict(p=z['p'],e=z['e'],omega=z['omega']%(2*np.pi),tp=z['tp'])
                   for z in fixed.values()]
            seeds.extend(dict(p=z['period'],e=z['eccentricity'],omega=z['omega']%(2*np.pi),tp=z['tp'])
                         for z in main['fits'].values())
            alt=dict(record,starts=record['starts']+seeds)
            test,again,_=repeat_orbits.solve(star,alt,al,velocity)
            for before,after in [(main['fits'],again['fits']),(fixed,test['fixed_clock'])]:
                for k,z in after.items():
                    if z['chi2']<before[k]['chi2']:
                        before[k]=z
                for z in before.values():
                    z['delta']=z['chi2']-main['fits']['free']['chi2']
            main['ordered']=repeat_orbits.ordered(main['fits'])
        result['al_restarts']=history
    result.update(test_id=r['test_id'],tic_id=r['tic_id'],source_id=sid,record=record)
    fields={}
    ep.orbit_check(result,fields)
    assert len(velocity[0])==fields['valid_rv'] and len(al[0])==fields['transits']
    f=main['fits']
    ordered=repeat_orbits.ordered(dict(free=f['free'],**result['fixed_clock'])) if 'fixed_clock' in result else main['ordered']
    fields.update(al_restarts=len(result.get('al_restarts',[])),nested=main['ordered'],fixed_ordered=ordered,
                  first_btjd=times[0],last_btjd=times[-1],published_rv=has_rv,
                  restarts=len(main['restarts']),within_delta=f['within']['delta'],
                  within_converged=f['within']['converged'],clean_rv=int(velocity[3].sum()),
                  rv_delta=record['valid'].get('delta_chi2'))
    if strict:
        g=strict['fits']
        fields.update(strict_delta=g['exact']['delta'],strict_within=g['within']['delta'],
                      strict_central=(g.get('edge_on') or g['central'])['delta'],strict_nested=strict['ordered'],
                      strict_converged=all(q['converged'] for q in g.values()))
    fields['timing_checked']=bool(fields['nested'] and ordered and fields['free_converged'] and
                                  fields['fixed_converged'] and fields['central_converged'])
    for k in ('fixed_delta','central_delta'):
        assert np.isfinite(fields[k])
    return result,clean(fields)


def preliminary(star,clock,event,al,velocity,has_rv):
    """Use the preliminary period basin for the LIA test, including aliases."""
    from .lia_search import elements,TCB_RATE
    p,e,omega,tp,k=elements(clock)
    dp=abs(float(clock['period_error'])*TCB_RATE)
    assert np.isclose(float(event['lia_days']),p,rtol=1.e-12)
    assert abs(float(event['period_days'])/p-1.)<=.040001
    local=dict(star,period_days=p,period_error_days=dp,eccentricity=e,
               inclination_deg=float(clock['inclination']))
    seeds=[dict(kind='RVS.'+str(j),p=p,dp=dp,e=e,omega=omega+j*np.pi,tp=tp,K=k)
           for j in (0,1)]
    with patch.object(rv,'starts',return_value=seeds):
        return compare(local,event,al,velocity,has_rv)


def run_job(task):
    meta,event,dest,preview=task
    sid=meta['source_id']
    entry=dict(event)
    clock=entry.pop('_lia',None)
    pins={}
    if meta['primary_scale']!='FLAME':
        return dict(entry,status='no primary model'),{},{}
    base=BATCHES[meta['sample']] if meta['sample'] in BATCHES else BATCH[meta['sample']][1]
    target=base/'targets'/(sid+'.json')
    ep.pin(pins,target)
    star=load(target)['match']
    assert star['source_id']==sid and (star['tic_id'] or '')==event['tic_id']==meta['tic_id']
    star=dict(star,tic_id=event['tic_id'])
    dynamics.FOLDER=product(meta,'epoch_astrometry',preview,pins)
    rv.FOLDER=product(meta,'epoch_rv',preview,pins)
    if not dynamics.FOLDER:
        return dict(entry,status='no astrometric product'),pins,{}
    al=dynamics.astrometric_epochs(sid)
    empty=tuple(np.empty(0) for _ in range(3))+(np.empty(0,bool),)
    v=rv.read_velocity(sid) if rv.FOLDER else empty
    if clock is None:
        fits,extra=compare(star,entry,al,v,rv.FOLDER is not None)
    else:
        fits,extra=preliminary(star,clock,entry,al,v,rv.FOLDER is not None)
    path=dest/'fits'/(event['test_id']+'.json.gz')
    dump_record(path,fits)
    return dict(entry,status='measured',**extra),pins,{str(path.relative_to(dest)):sha(path)}


def run(smoke,preview,workers,limit,lia=False):
    assert smoke or not (preview or limit)
    label='lia_orbits' if lia else 'direct_orbits'
    dest=(OUT/'smoke' if smoke else OUT)/label
    (dest/'fits').mkdir(exist_ok=True,parents=True)
    pins={}
    ep.pin(pins,FITS)
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins)}
    table=CAT
    tasks=[]
    if lia:
        clocks={q['source_id']:q for q in source(CAT/'lia_catalog.csv.gz',pins)}
    for r in source(table/('lia_follow.csv' if lia else 'direct_clocks.csv'),pins):
        if lia:
            assert int(r['n_epochs'])==int(r['number'])>=2
            labels=('test_id source_id tic_id sample control_tic branch clock no_nss_solution new_source '
                    'selection score n_epochs cycles period_days duration_days center_btjd lia_days openorbit_days')
            r={k:r[k] for k in labels.split()}
            r.update(kind='lia',_lia=clocks[r['source_id']])
        assert len(set(map(int,r['cycles'].split())))==int(r['n_epochs'])>0
        star=stars[r['source_id']]
        if preview and any(not direct_inputs.locate(star,k,True)
                    for k,(_,_,flag) in repeat_orbits.PRODUCTS.items() if star[flag].lower()=='true'):
            continue
        tasks.append((star,r,dest,preview))
    assert tasks
    if limit:
        tasks=tasks[:limit]
    rows=[]
    files={}
    with ProcessPoolExecutor(workers) as pool:
        for j,(q,inputs,products) in enumerate(pool.map(run_job,tasks),1):
            for k,h in inputs.items():
                assert pins.setdefault(k,h)==h
            assert not (files.keys()&products.keys())
            files.update(products)
            rows.append(q)
            if j<=10 or j%10==0 or q.get('timing_checked') and q['fixed_delta']<=9:
                print(j,q['tic_id'],q['kind'],q['status'],q.get('valid_rv'),
                      q.get('timing_checked'),round(q.get('fixed_delta',-99),3),flush=True)
    assert len(rows)==len({r['test_id'] for r in rows})
    path=(dest if smoke else CAT)/(label+'.csv')
    write(path,rows)
    files[path.name]=sha(path)
    info=dict(stars=len({r['source_id'] for r in rows}),tests=len(rows),
              status=Counter(r['status'] for r in rows),checked=sum(bool(r.get('timing_checked')) for r in rows),
              times=sum(bool(r.get('timing_checked')) and -1.e-4<=r['fixed_delta']<=9 for r in rows))
    dump(dest/'checks.json',dict(summary=info,inputs=pins,files=files))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--lia',action='store_true')
    run(**vars(cli.parse_args()))

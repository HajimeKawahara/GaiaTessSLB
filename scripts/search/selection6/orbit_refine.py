"""Inspect local minima in repeat-event epoch fits that stopped at a budget.

Rerun only the numerically flagged measurements, retaining the first fits.
The public constraints are unchanged except that the tiny tolerance for a
fixed time or inclination is replaced by the exact value. Do not adjust a
photometric epoch to improve the Gaia fits. These are local solutions.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares, minimize
from scripts.search.selection3_review import clean
from . import ROOT,OUT,CAT,load,dump,sha
from . import dynamics,solo,rv,clock_test,repeat_orbits,epoch_inputs
from .epoch_checks import pin,orbit_check
from .roster import index,BATCHES
from .catalog import write

BUDGET = 1200
SIMPLEX = 4800


def longer(fun,start,*,bounds,x_scale,max_nfev,args=()):
    """Fit the same residuals on the unfixed coordinates only."""
    lo,hi = (np.array(x,dtype=float) for x in bounds)
    live = hi-lo>2.1e-8
    assert np.any(live) and max_nfev in (400,600)
    assert np.all(lo[~live]==-hi[~live])
    def expand(x):
        v = np.zeros_like(lo)
        v[live] = x
        return v
    def residual(x):
        return fun(expand(x),*args)
    fit = least_squares(residual,np.asarray(start)[live],bounds=(lo[live],hi[live]),
                        x_scale=x_scale,max_nfev=BUDGET)
    if not fit.success and fit.status==0:
        # The photometric clock can push a spurious fit to nearly parabolic
        # motion. Rescale a simplex by the local residual derivatives, then
        # return to least squares at its best point for a slope check.
        lower,upper = lo[live],hi[live]
        steps = np.minimum(.10*(upper-lower),1./np.maximum(1.e-10,np.linalg.norm(fit.jac,axis=0)))
        steps *= np.where(upper-fit.x < fit.x-lower,-1.,1.)
        simplex = np.vstack([fit.x,fit.x+np.diag(steps)])
        assert np.all((lower<=simplex)&(simplex<=upper))
        def objective(x):
            y = residual(x)
            return y@y
        warm = minimize(objective,fit.x,method='Nelder-Mead',bounds=list(zip(lower,upper,strict=True)),
                        options=dict(initial_simplex=simplex,xatol=1.e-9,fatol=1.e-7,
                                     maxfev=SIMPLEX,adaptive=True))
        test = least_squares(residual,warm.x,bounds=(lower,upper),method='dogbox',
                             jac='3-point',x_scale=x_scale,max_nfev=BUDGET)
        if test.cost<=fit.cost:
            fit = test
    # Only the free fits use the returned covariance. These have no
    # fixed coordinates. Return the full parameter vector for evaluation.
    fit.x = expand(fit.x)
    return fit


def main_fit(result):
    return result['joint']['valid'] if 'joint' in result else result['gaia']


def seeds(fits):
    for item in fits:
        for s in main_fit(item)['fits'].values():
            if 'theta' in s:
                p,_,e,w,tp,_ = s['theta']
            else:
                p,e,w,tp = (s[q] for q in ['period','eccentricity','omega','tp'])
            yield dict(p=p,e=e,omega=w,tp=tp)


def reasons(rows):
    flags,groups = defaultdict(list),defaultdict(list)
    for k,r in rows.items():
        for q in ('free','within','fixed','central','strict'):
            if r.get(q+'_converged')=='False':
                flags[k].append(q)
        for q in ('nested','fixed_ordered','strict_nested'):
            if r.get(q)=='False':
                flags[k].append(q)
        group = tuple(r[q] for q in ('source_id','mass_scale','constraint','valid_rv'))
        groups[group].append(k)
    for ids in groups.values():
        costs = [float(rows[k]['free_chi2']) for k in ids]
        if max(costs)-min(costs)>.01:
            for k in ids:
                flags[k].append('inconsistent_free')
    return flags


def refit(task):
    event,r,flags,items = task
    key,sid = event['event_id'],event['source_id']
    old = next(q for q in items if q['event_id']==key)
    assert old['record']['event_id']==key and old['source_id']==sid
    pins = {}
    target = BATCHES[event['sample']]/'targets'/(sid+'.json')
    pin(pins,target)
    star = load(target)['match']
    assert star['source_id']==sid and star['tic_id']==event['tic_id']
    for kind,reader in [('epoch_rv',rv),('epoch_astrometry',dynamics)]:
        folder,req,raw = epoch_inputs.locate(sid,kind)
        reader.FOLDER = folder
        pin(pins,req)
        pin(pins,raw,load(req)['sha256'])
    a,v = dynamics.astrometric_epochs(sid),rv.read_velocity(sid)
    assert len(a[0])==int(r['transits']) and len(v[0])==int(r['valid_rv'])
    rec = old['record']
    # Small-eccentricity minima and the second node are especially
    # sensitive to the starting angle. Retain the original starts too.
    extra = list(seeds(items))
    record = dict(rec,starts=rec['starts']+extra)
    with patch.object(dynamics,'least_squares',longer), patch.object(solo,'least_squares',longer), \
            patch.object(clock_test,'least_squares',longer):
        result,main,strict = repeat_orbits.solve(star,record,a,v)
    result.update(record=record,source_id=sid,tic_id=event['tic_id'],event_id=key)
    row = dict(event_id=key,tic_id=event['tic_id'],source_id=sid,reasons='|'.join(flags),
               alternative_starts=len(extra),old_free=float(r['free_chi2']),
               old_within=float(r['within_delta']),old_fixed=float(r['fixed_delta']),
               old_central=float(r['central_delta']))
    orbit_check(result,row)
    f = main['fits']
    row.update(within_delta=f['within']['delta'],within_converged=f['within']['converged'],
               nested=main['ordered'],fixed_ordered=repeat_orbits.ordered(
                   dict(free=f['free'],**result['fixed_clock'])) if 'fixed_clock' in result else main['ordered'])
    row['free_change'] = row['free_chi2']-row['old_free']
    row['converged'] = all(row[q+'_converged'] for q in ('free','within','fixed','central'))
    if strict:
        row.update(strict_converged=all(q['converged'] for q in strict['fits'].values()),
                   strict_nested=strict['ordered'],strict_delta=strict['fits']['exact']['delta'])
    return clean(row),clean(result),pins


def run(smoke,preview,workers):
    assert smoke or not preview
    src = OUT/'smoke/repeat_orbits' if preview else OUT/'repeat_orbits'
    table = src if preview else CAT
    dest = OUT/('smoke/orbit_refine' if smoke else 'orbit_refine')
    dest.mkdir(exist_ok=True,parents=True)
    out = dest if smoke else CAT
    pins = {}
    p = src/'checks.json'
    pin(pins,p)
    for path in [src/'fits.json',table/'repeat_epochs.csv']:
        pin(pins,path,load(p)['files'][path.name])
    pin(pins,CAT/'repeated.csv')
    events = index(CAT/'repeated.csv','event_id')
    fits = load(src/'fits.json')
    rows = index(table/'repeat_epochs.csv','event_id')
    assert fits.keys()==rows.keys()==events.keys() and len(rows)==290
    flagged = reasons(rows)
    jobs = []
    for k,why in flagged.items():
        related = [item for item in fits.values() if item['source_id']==rows[k]['source_id']]
        jobs.append((events[k],rows[k],why,related))
    report,allfits = [],{}
    print('Flagged fits',len(flagged),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for q,f,inputs in pool.map(refit,jobs):
            for name,h in inputs.items():
                assert pins.setdefault(name,h)==h
            report.append(q)
            allfits[q['event_id']] = f
            print(q['tic_id'],q['reasons'],q['converged'],q.get('strict_converged'),
                  q['nested'],q['fixed_ordered'],*[round(q[l],4) for l in
                  ['free_change','old_fixed','fixed_delta','central_delta']],flush=True)
    assert allfits.keys()==flagged.keys()
    stats = dict(events=len(rows),retried=len(report),converged=sum(q['converged'] for q in report),
                 ordered=sum(q['nested'] and q['fixed_ordered'] for q in report),
                 remaining=Counter(n for q in report for n in ('converged','strict_converged','strict_nested',
                                   'nested','fixed_ordered') if q.get(n) is False))
    write(out/'repeat_refined.csv',report)
    dump(dest/'fits.json',allfits)
    files = {f.name:sha(f) for f in [out/'repeat_refined.csv',dest/'fits.json']}
    dump(dest/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

"""Fit the DR4 time series for each retained multi-visit search hit.

The foreground clock follows the template used in the image tests,
including epochs where the new image extraction failed. Fit the sky
photocentre independently of the RV amplitude. Report convergence, order
of nested fits and the effect of the velocity outlier mask. These are
local consistency checks conditional on the chosen basin and templates.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import numpy as np

from scripts.search.selection3_review import clean
from . import OUT, ROOT, CAT, FITS, dump, load, sha
from . import rv, dynamics, clock_test, epoch_checks as ep
from .single_extra import one_fit
from .epoch_inputs import locate, PRODUCTS, DEST
from .catalog import write
from .roster import records, index, BATCHES

PLACE = OUT/'repeat_orbits'


def ordered(fits):
    labels = [k for k in ['free','within','exact','central','edge_on'] if k in fits]
    return all(fits[a]['chi2']<=fits[b]['chi2']+1.e-4 for a,b in zip(labels,labels[1:]))


def joint_fit(star,record,al,v,strict):
    solution = dynamics.solve(star,record,al,v,strict)
    f = solution['fits']
    history = []
    # solve uses valid.free and valid.foreground for two orbital starts.
    # If the fits invert, retry near both constrained minima. Keep the
    # best local solution for each fit and expose remaining inversions.
    for _ in range(3):
        if ordered(f):
            break
        history.append({k:z['chi2'] for k,z in f.items()})
        for label in ['edge_on','exact','within']:
            seed = dict(record,valid=dict(free=f['free'],foreground=f[label]))
            other = dynamics.solve(star,seed,al,v,strict)
            for k,z in other['fits'].items():
                if z['chi2']<f[k]['chi2']:
                    f[k] = z
            for z in f.values():
                z['delta'] = z['chi2']-f['free']['chi2']
            if ordered(f):
                break
    solution.update(restarts=history,ordered=ordered(f))
    return solution


def solve(star,record,al,v):
    n,n0 = len(v[0]),int(v[3].sum())
    multiple = len(record['centers'])>=2
    if n>=9 and multiple:
        main = joint_fit(star,record,al,v,False)
        extra = dict(valid=main)
        if n0>=9:
            extra['status_zero'] = main if n0==n else joint_fit(star,record,al,v,True)
        return dict(joint=extra),main,extra.get('status_zero')
    main = one_fit(star,record,al,v)
    res = dict(gaia=main)
    if n<9 and multiple:
        exact = clock_test.astrometric(star,record,al)
        for r in exact.values():
            r['delta'] = r['chi2']-main['fits']['free']['chi2']
        res['fixed_clock'] = exact
    if n0>=9:
        res['status_zero'] = main if n0==n else one_fit(star,record,al,tuple(x[v[3]] for x in v))
    return res,main,res.get('status_zero')


def examine(job):
    r,image,visits = job
    sid,key = r['source_id'],r['event_id']
    inputs = {}
    base = BATCHES[r['sample']]
    star = load(base/'targets'/(sid+'.json'))['match']
    assert star['tic_id']==r['tic_id'] and star['source_id']==sid and star['primary_scale']=='FLAME'
    pairs = ep.lightcurves(sid,r['sample'],r['tic_id'],inputs)
    roots = {}
    for kind in PRODUCTS:
        folder,request,file = locate(sid,kind)
        roots[kind] = folder
        meta = load(request)
        ep.pin(inputs,request)
        ep.pin(inputs,file,meta['sha256'])
        if 'original_request' in meta:
            ep.pin(inputs,ROOT/meta['original_request'],meta['original_request_sha256'])
        if 'derived_from' in meta:
            ep.pin(inputs,ROOT/meta['derived_from'],meta['source_sha256'])
    dynamics.FOLDER = roots['epoch_astrometry']
    rv.FOLDER = roots['epoch_rv']
    al = dynamics.astrometric_epochs(sid)
    v = rv.read_velocity(sid)
    c,p,w = [float(r[k]) for k in ['center_btjd','period_days','fit_duration_days']]
    assert len(visits)==int(image['wanted'])>0
    assert len({int(x['cycle']) for x in visits})==len(visits)
    for x in visits:
        assert x['source_id']==sid and x['tic_id']==r['tic_id'] and x['width']==r['preferred_width']
        assert abs(float(x['center_btjd'])-c-int(x['cycle'])*p)<1.e-7
        assert abs(float(x['duration_days'])-w)<1.e-7
    centers = sorted(float(x['center_btjd']) for x in visits)
    event = dict(event_id=key,period_days=p,duration_days=w,kind=r['kind'],center_btjd=c)
    record = rv.check(star,event,[],centers)
    result,main,strict = solve(star,record,al,v)
    result.update(record=record,source_id=sid,tic_id=r['tic_id'],event_id=key)
    row = {k:image[k] for k in ['event_id','source_id','tic_id','kind','priority','no_nss_solution',
           'no_astro_two_body','new_source','period_days','center_btjd','fit_duration_days',
           'preferred_width','fit_snr','fit_cycles','wanted','measured','survey_snr','native_snr',
           'pc4_positive','pc4_ppm','pc4_err','pc4_snr','pc4_other_snr','pc4_chi2dof','pc8_snr','warnings']}
    ep.orbit_check(result,row)
    f = main['fits']
    assert len(v[0])==row['valid_rv'] and len(al[0])==row['transits']
    row.update(first_btjd=centers[0],last_btjd=centers[-1],nested=main['ordered'],
               restarts=len(main['restarts']),clean_rv=int(v[3].sum()),rv_delta=record['valid'].get('delta_chi2'),
               within_delta=f['within']['delta'],within_converged=f['within']['converged'],
               within_constraint='epoch' if 'joint' not in result else 'endpoints',
               fixed_ordered=ordered(dict(free=f['free'],**result['fixed_clock'])) if 'fixed_clock' in result
               else main['ordered'])
    if strict:
        g = strict['fits']
        row.update(strict_delta=g['exact']['delta'],strict_within_delta=g['within']['delta'],
                   strict_central_delta=(g.get('edge_on') or g['central'])['delta'],strict_nested=strict['ordered'],
                   strict_converged=all(z['converged'] for z in g.values()))
    probes = []
    ep.raw_checks(pairs,row,load(ep.ASTEROID)['center_btjd'],probes)
    return clean(dict(inputs=inputs,orbits=result,row=row,probes=probes))


def run(smoke,workers):
    dest = OUT/'smoke/repeat_orbits' if smoke else PLACE
    dest.mkdir(parents=True,exist_ok=True)
    output = dest if smoke else CAT
    inputs = {}
    files = [FITS,ep.ASTEROID,CAT/'repeated.csv',CAT/'repeat_images.csv',CAT/'image_visits.csv.gz']
    if not smoke or (DEST/'inputs.csv').is_file():
        files.extend([DEST/'inputs.csv',DEST/'inputs.json'])
        assert load(DEST/'inputs.json')['sha256']==sha(DEST/'inputs.csv')
    for f in files:
        ep.pin(inputs,f)
    visits = defaultdict(list)
    with gzip.open(CAT/'image_visits.csv.gz','rt') as stream:
        for r in csv.DictReader(stream):
            visits[r['event_id']].append(r)
    image = index(CAT/'repeat_images.csv','event_id')
    events = index(CAT/'repeated.csv','event_id')
    assert len(events)==290 and visits.keys()==events.keys()==image.keys()
    jobs = [(r,image[k],visits[k]) for k,r in events.items()
            if not smoke or all(locate(r['source_id'],z) for z in PRODUCTS)]
    print('Check',len(jobs),'of',len(events),flush=True)
    rows,probes,orbits = [],[],{}
    with ProcessPoolExecutor(workers) as pool:
        for d in pool.map(examine,jobs):
            r = d['row']
            orbits[r['event_id']] = d['orbits']
            probes.extend(d['probes'])
            rows.append(r)
            for k,v in d['inputs'].items():
                assert inputs.setdefault(k,v)==v
            print(len(rows),r['tic_id'],r['transits'],r['valid_rv'],r['nested'],r['fixed_ordered'],
                  *[round(r[k],3) if r.get(k) is not None else '-' for k in
                    ('free_b','fixed_delta','central_delta','fixed_point_ppm','gaia_snr')],flush=True)
    files = [output/'repeat_epochs.csv',output/'repeat_probes.csv.gz',dest/'fits.json']
    write(files[0],rows)
    write(files[1],probes)
    dump(files[2],orbits)
    stats = dict(events=len(rows),sources=len({r['source_id'] for r in rows}),
                 joint=sum(r['mass_scale']=='rv' for r in rows),
                 nested=sum(r['nested'] for r in rows),fixed_ordered=sum(r['fixed_ordered'] for r in rows),
                 modes=Counter(r['constraint'] for r in rows),probes=Counter(z['measurement'] for z in probes),
                 status_zero=sum(r.get('strict_delta') is not None for r in rows),
                 converged=sum(all(r[k+'_converged'] for k in ('free','fixed','within','central')) for r in rows))
    dump(dest/'checks.json',dict(inputs=inputs,summary=stats,files={f.name:sha(f) for f in files}))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

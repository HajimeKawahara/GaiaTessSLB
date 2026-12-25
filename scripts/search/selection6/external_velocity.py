"""Compare Gaia-based orbital velocities with public ground spectrograph visits.

Use only external velocities as responses. Keep conditional period and
epoch choices signed. These velocity residuals are descriptive checks.
Same-instrument pairs remove the velocity zero point, retaining sensitivity
to evolution, line blending and subsystem motion. The two components of a
pair can share velocity or timing errors with other pairs. For astrometry
alone the photocentric scale assumes a dark companion. The free clock has
an unresolved node. Its opposite sign is shown in parallel.
"""
import argparse
import gzip
from itertools import combinations
import json
import math

import numpy as np

from scripts.search.selection4_epoch import rv
from . import CAT,OUT,dump,sha
from .external_times import group
from .lead_binary import Binary
from .catalog import write
from .census import source
from .epoch_checks import pin

AU=149597870.7/86400.
LEAD='1419782601691058304'


def parameters(fit):
    if 'theta' in fit:
        p,k,e,w,tp,gamma=fit['theta']
        origin='Gaia radial velocities'
    else:
        p=fit['p'] if 'p' in fit else fit['period']
        e=fit['e'] if 'e' in fit else fit['eccentricity']
        w,tp=fit['omega'],fit['tp']
        gamma=fit.get('gamma')
        if gamma is None:
            ci=fit['ci'] if 'ci' in fit else fit['cos_i']
            k=math.tau*AU*fit['axis_mas']/fit['parallax_mas']/p*math.sqrt((1.-ci**2)/(1.-e*e))
            origin='dark photocentre'
        else:
            k=fit['K']
            origin='Gaia radial velocities'
    assert p>0. and 0.<=e<1. and math.isfinite(k)
    return dict(period=p,semi=k,e=e,omega=w,tp=tp,gamma=gamma,origin=origin,
                delta=fit['delta'],converged=fit['converged'])


def models(sources,preview,pins):
    # The free, constrained and central solutions can be local optima.
    # Identify each by its entire upstream test ID for traceability.
    for stage in ('direct_orbits','lia_orbits','rank_orbits','arc_orbits','lens_orbits',
                  'aligned_orbits','wd_clock_orbits','opportunity_orbits','wd_orbits'):
        scratch=preview and stage in ('aligned_orbits','wd_clock_orbits','opportunity_orbits','wd_orbits')
        base=OUT/'smoke'/stage if scratch else CAT
        directory=(OUT/'smoke' if scratch else OUT)/stage/'fits'
        for r in source(base/(stage+'.csv'),pins):
            sid,key=r['source_id'],r['test_id']
            if sid not in sources:
                continue
            if r['status']!='measured':
                continue
            path=directory/(key+'.json.gz')
            pin(pins,path)
            with gzip.open(path) as f:
                record=json.load(f)
            assert record['test_id']==key and record['source_id']==sid
            if 'joint' in record:
                case=record['joint']['valid']['fits']
                choices={'free':case['free'],'timed':case['exact'],'central':case['edge_on']}
            else:
                case=record['gaia']['fits']
                trial=record.get('fixed_clock',case)
                choices={'free':case['free'],'timed':trial['exact'],'central':trial['central']}
            for key2,v in choices.items():
                x=parameters(v)
                yield dict(source_id=sid,tic_id=r['tic_id'],stage=stage,test_id=key,
                           sign=r.get('sign','1' if stage=='lia_orbits' else ''),
                           branch=r.get('branch',''),
                           condition=key2,constraint=r['constraint'],timing_checked=r['timing_checked'],
                           **x),None
    # Keep the lead calculation consistent with the retarded binary state.
    for r in source(CAT/'lead_orbits.csv',pins):
        name=r['model_id']
        if name not in ['valid.free.free_i','valid.dense.free_i','valid.dense.chord','strict.free.free_i',
                        'strict.dense.chord']:
            continue
        v=Binary(*[float(r[k]) for k in 'period_days h k ci primary_mass K node primary_radius'.split()])
        x=dict(source_id=LEAD,tic_id=r['tic_id'],stage='lead_dynamics',test_id=name,sign='1',
               condition='free' if r['clock']=='free' else 'central' if r['prescription']=='chord' else 'timed',
               constraint=r['prescription'],timing_checked=True,period=v.p,e=v.e,omega=v.w,semi=v.K,
               tp=float(r['periastron_btjd']),gamma=float(r['gamma']),origin='shared velocity and position',
               delta=float(r['delta']),converged=True)
        yield x,(v,float(r['center_btjd']))


def prediction(q,retarded,t):
    if retarded:
        b,c=retarded
        return b.state(t-c+b.nearest(),b.a1)[-1]
    return rv([q['period'],q['semi'],q['e'],q['omega'],q['tp'],0.],t)


def sample(q,retarded,r):
    a,b,s,t=[float(r[k]) for k in ('earliest','latest','alternate','btjd')]
    times=np.r_[t,s,np.linspace(a,b,101)]
    values=prediction(q,retarded,times)
    assert np.all(np.isfinite(values))
    v=values[0]
    inf=dict(source_id=r['source_id'],tic_id=r['tic_id'],test_id=q['test_id'],condition=q['condition'],
             stage=q['stage'],sign=q['sign'],survey=r['survey'],visit=r['visit'],clean=r['clean']=='True',
             flags=r['flags'],btjd=t,velocity=float(r['velocity']),error=float(r['error']),
             relative=v,minimum=values.min(),maximum=values.max(),alternate=values[1])
    if q['gamma'] is not None:
        pred=q['gamma']+v
        inf.update(absolute=pred,residual=inf['velocity']-pred)
    return inf


def difference(a,b):
    assert a['survey']==b['survey'] and a['source_id']==b['source_id']
    out={k:a[k] for k in ('source_id','tic_id','test_id','stage','condition','sign','survey')}
    vel=b['velocity']-a['velocity']
    pred=b['relative']-a['relative']
    err=math.hypot(a['error'],b['error'])
    out.update(first=a['visit'],second=b['visit'],clean=a['clean'] and b['clean'],days=b['btjd']-a['btjd'],
               measured=vel,error=err,predicted=pred,minimum=b['minimum']-a['maximum'],
               maximum=b['maximum']-a['minimum'],residual=vel-pred,opposite_residual=vel+pred)
    return out


def run(smoke,preview):
    assert smoke or not preview
    pins={}
    measured=[r for r in source(CAT/'external_times.csv',pins) if r['associated']=='True']
    measured.extend(r for r in source(CAT/'external_galah.csv.gz',pins)
                    if r['associated']=='True' and r['valid_velocity']=='True')
    measured.sort(key=lambda r:(r['source_id'],float(r['btjd']),r['visit']))
    stars=group(measured,'source_id')
    spectra={q['source_id']:q for q in source(CAT/'external_lrs.csv',pins)}
    allrows=[]
    pairs=[]
    summary=[]
    for model,ref in models(stars,preview,pins):
        tests=[sample(model,ref,r) for r in stars[model['source_id']]]
        shared=[difference(a,b) for a,b in combinations(tests,2) if a['survey']==b['survey']]
        for item in shared:
            if item['survey']=='LAMOST LRS':
                v=spectra[item['source_id']]
                assert item['first']==v['first'] and item['second']==v['second']
                item.update(ccf_shift=float(v['shift']),ccf_residual=float(v['shift'])-item['predicted'])
        allrows.extend(tests)
        pairs.extend(shared)
        model.update(visits=len(tests),clean_visits=sum(q['clean'] for q in tests),
                     pairs=len(shared),clean_pairs=sum(q['clean'] for q in shared))
        summary.append(model)
    assert len(summary)==len({(q['stage'],q['test_id'],q['condition']) for q in summary})
    assert len(allrows)==len({(q['stage'],q['test_id'],q['condition'],q['visit'],q['survey']) for q in allrows})
    assert all(q['days']>=0. for q in pairs)
    stats=dict(stars=len({v['source_id'] for v in summary}),clocks=len({(q['stage'],q['test_id']) for q in summary}),
               models=len(summary),predictions=len(allrows),pairs=len(pairs),
               pair_sources=len({q['source_id'] for q in pairs}),
               observed=len({(q['source_id'],q['visit'],q['survey']) for q in allrows}))
    root=(OUT/'smoke' if smoke else OUT)/'external_velocity'
    root.mkdir(exist_ok=True,parents=True)
    files={}
    for name,table in [('external_velocity.csv',summary),('external_predictions.csv',allrows),
                       ('external_differences.csv',pairs)]:
        path=(root if smoke else CAT)/name
        write(path,table)
        files[name]=sha(path)
    dump(root/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

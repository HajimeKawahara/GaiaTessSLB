"""Predict conjunctions in selected systems from Gaia epoch data alone.

The list of stars is photometrically selected. Use the exact DR4 ids
for membership. The two orbital fits intentionally have no access to a
trial pulse ephemeris. Include both sides of each orbit in predictions.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits

from scripts.search.selection3_review import clean
from . import CAT,OUT,FITS,sha,dump
from . import direct_inputs,direct_orbits,dynamics,rv,epoch_prediction
from .census import BATCH,source
from .catalog import write
from .epoch_checks import pin
from .orbits import TCB_RATE

GROUPS={'direct':'direct_targets.csv','lia':'lia_follow.csv','repeat':'repeat_support.csv'}


def sample(pins):
    members=defaultdict(set)
    for key,file in GROUPS.items():
        for r in source(CAT/file,pins):
            members[r['source_id']].add(key)
    assert len(members)==1080
    stars={r['source_id']:dict(r,groups=' '.join(sorted(members[r['source_id']])))
           for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in members}
    assert stars.keys()==members.keys()
    cols=('source_id sample tic_id control_tic flag_bits primary_mass_msun primary_radius_rsun '
          'period_days period_error_days inclination_deg no_nss_solution new_source '
          'groups epoch_astrometry_flag epoch_rv_flag').split()
    for directory,_,_ in BATCH.values():
        for r in source(directory/'targets.csv',pins):
            sid=r['source_id']
            if sid not in stars:
                continue
            s=stars[sid]
            assert (s['primary_scale']=='FLAME' and s['period_days']==r['period_days']
                    and 'row_index' not in s)
            s['row_index']=int(r['row_index'])
    assert all('row_index' in s for s in stars.values())
    selected=sorted(stars.values(),key=lambda r:(not bool(r['control_tic']),
                    r['no_nss_solution']!='True',int(r['source_id'])))
    pin(pins,FITS)
    with fits.open(FITS) as hd:
        data=hd[1].data.view(np.recarray)
        for s in selected:
            r=data[s['row_index']]
            assert str(r['source_id'])==s['source_id']
            p=float(s['period_days'])
            assert abs(float(r['period_days'])*TCB_RATE-p)<1.e-7
            anchor=dict(p=p,dp=float(s['period_error_days']),e=float(r['eccentricity']),
                        omega=np.radians(float(r['arg_periastron_deg'])),
                        tp=rv.BT+float(r['t_periastron_days'])*TCB_RATE)
            yield {k:s[k] for k in cols},anchor,float(r['parallax_bias_mas'])


def inputs(pins,preview,tic):
    for s,anchor,bias in sample(pins):
        if tic and s['tic_id'] not in tic:
            continue
        if preview and any(s[f].lower()=='true' and not direct_inputs.locate(s,label,True)
                            for label,(_,_,f) in direct_inputs.epoch_inputs.PRODUCTS.items()
                            if label in ('epoch_astrometry','epoch_rv')):
            continue
        assert s['epoch_astrometry_flag'].lower()=='true'
        ast=direct_orbits.product(s,'epoch_astrometry',preview,pins)
        velocity=direct_orbits.product(s,'epoch_rv',preview,pins)
        yield s,anchor,bias,ast,velocity


def analyze(job):
    s,anchor,bias,ast,velocity=job
    sid=s['source_id']
    dynamics.FOLDER=ast
    rv.FOLDER=velocity
    al=dynamics.astrometric_epochs(sid)
    empty=tuple(np.empty(0) for j in range(3))+(np.empty(0,bool),)
    v=rv.read_velocity(sid) if velocity else empty
    runs={'valid':v[:3]}
    n,strict=len(v[0]),int(v[-1].sum())
    if n>=9 and strict<n:
        runs['strict']=tuple(x[v[-1]] for x in v[:3])
    info={k:s[k] for k in ('source_id','sample','tic_id','control_tic','no_nss_solution','new_source',
                             'groups','flag_bits','primary_mass_msun','primary_radius_rsun')}
    info.update(catalog_period=anchor['p'],catalog_e=anchor['e'],catalog_omega=anchor['omega'],
                catalog_tp=anchor['tp'],al_epochs=len(al[0]),valid_rv=n,clean_rv=strict)
    data=[]
    for mode,vel in runs.items():
        for sol in epoch_prediction.solve(s,anchor,al,vel,bias):
            key='.'.join([sid,mode,sol['geometry'],sol['node']])
            record=dict(info,prediction=key,velocity_mask=mode,velocities=len(vel[0]),**sol)
            width=sol.get('central_width_days')
            usable=bool(sol['converged'] and sol['ordered'] and not sol['bound'] and sol['jac_ok'] and
                        width and .005<width<.12*sol['period_days'])
            record.update(eligible=usable)
            data.append(record)
    return clean(data)


def run(smoke,preview,tic,workers,limit):
    assert smoke or not (preview or tic or limit)
    dest=(OUT/'smoke' if smoke else OUT)/'predict_epochs'
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    jobs=list(inputs(pins,preview,tic))
    print('Valid inputs',len(jobs),'pins',len(pins),flush=True)
    if not preview and not tic:
        assert len(jobs)==1080
    if limit:
        jobs=jobs[:limit]
    results=[]
    with ProcessPoolExecutor(workers) as pool:
        for j,data in enumerate(pool.map(analyze,jobs),1):
            results+=data
            if j<=6 or j%40==0:
                r=data[0]
                print(j,r['tic_id'],r['al_epochs'],r['valid_rv'],r['node'],r['period_days'],
                      r.get('expected_k'),r.get('sigma_tc'),r['delta'],flush=True)
    assert results and len(results)==len({r['prediction'] for r in results})
    path=(dest if smoke else CAT)/'gaia_predictions.csv.gz'
    write(path,results)
    first=[r for r in results if r['velocity_mask']=='valid' and r['node'] in ('node0','foreground')
           and r['geometry']=='central']
    assert len(first)==len(jobs)
    counts=dict(stars=len(jobs),predictions=len(results),joint=sum(q['velocity_fit'] for q in first),
                strict=len(results)//4-len(jobs),checked=sum(q['eligible'] for q in first),
                ordered=sum(q['ordered'] for q in first),converged=sum(q['converged'] for q in first),
                near=sum(q['eligible'] and q['delta']<=9. for q in first),
                sky=Counter(q['sample'] for q in first))
    dump(dest/'checks.json',dict(inputs=pins,summary=counts,files={path.name:sha(path)}))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))

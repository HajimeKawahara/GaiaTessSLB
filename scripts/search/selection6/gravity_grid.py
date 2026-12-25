"""Search the remaining no-NSS light curves without FLAME mass/radius pairs.

Use log g as a duration constraint and deliberately span a broad range of
trial primary masses. Include a solar filter irrespective of catalog gravity.
Do not treat the template parameters as measured stellar properties. Sample
each mass at exactly the same orbital draws. Repeat the optimization over
templates as well as times at each sector rotation. Revisit both signs with
the unrounded duration and impact. Keep the four controls separate.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
from astropy import constants as ac
from scripts.search.selection3_review import clean

from . import CAT,OUT,sha,dump,orbits
from . import draw_kernel as dk,draw_search as ds,draw_injections as di,opportunity_lens as ol
from . import dense_grid as dg,dense_search as dense,dense_review
from .catalog import write
from .census import source
from .epoch_checks import pin

G_SUN=(ac.GM_sun/ac.R_sun**2).cgs.value
TRIALS=4095
MASSES=(.5,1.,2.,4.,8.,16.,32.,64.)
CASES=('solar',)+tuple('g'+str(j) for j in range(len(MASSES)))


def sample(pins):
    stars=[q for q in source(CAT/'census.csv.gz',pins) if q['control_tic'] or
           (q['no_nss_solution']=='True' and int(q['total_sectors']) and q['primary_scale']!='FLAME')]
    assert len(stars)==len({r['source_id'] for r in stars})==27
    assert sum(bool(q['control_tic']) for q in stars)==4
    assert all(q['control_tic'] or q['primary_scale']=='solar_filter_only' for q in stars)
    return sorted(stars,key=lambda r:(not r['control_tic'],int(r['source_id'])))


def template(record,label):
    if label=='solar':
        return 1.,1.
    mass=MASSES[CASES.index(label)-1]
    gravity=10.**float(record['logg'])
    return mass,np.sqrt(mass*G_SUN/gravity)


def sample_at(record,mass,radius):
    def fixed(params,key,rng,n):
        return np.full(n,params[key],float)
    with patch.object(orbits,'gaussian_primary',fixed):
        scale=dict(mass_flame=mass,radius_flame=radius)
        return dg.resample(record,scale)


def evaluate(task):
    job,record,physical,free,trials=task
    meta,_,_,curves=ds.read(job)
    rates,summary=ol.rates_for(curves,{},job[2])
    sid=meta['source_id']
    assert len(summary)==int(job[0]['total_sectors'])
    scales=[]
    keep=[]
    tag=[]
    first=None
    for label in CASES:
        mass,radius=template(record,label)
        z,bank=sample_at(record,mass,radius)
        if first is None:
            first=z['period'].copy()
        else:
            assert np.array_equal(first,z['period'])
        n,snr=dg.visibility(bank,rates)
        ok=n>0
        repeated=n>=2
        q=dict(source_id=sid,tic_id=meta['tic_id'],control_tic=meta['control_tic'],scale=label,
               mass_grid=mass,radius_grid=radius,logg_used=np.log10(G_SUN*mass/radius**2),
               draws=len(first)//2,models=bank.all,width_ok=len(n),covered=int(sum(ok)),
               repeat=int(sum(repeated)),wd=int(sum(ok&(bank.model==0))),
               point=int(sum(ok&(bank.model==1))),visits=int(n.sum()),
               max_nominal=float(snr.max(initial=0.)),max_repeat=float(snr[repeated].max(initial=0.)))
        scales.append(q)
        if not ok.any():
            continue
        packed=dg.pack(z,bank,n,snr,ok)
        # Assign disjoint identifiers to the same draw at different
        # trial scales. Retain links to the original branch and index.
        packed.draw+=len(first)*CASES.index(label)
        keep.append(packed)
        tag.extend([label]*len(packed))
    info=dict(meta,sectors=len(summary),curves=len(rates),
              star_scale=job[0]['primary_scale'],logg_catalog=float(record['logg']),
              teff_catalog=float(record['teff']),mass_function=float(record['mass_function_msun']),
              group='control' if meta['control_tic'] else 'gravity',draws=len(first)//2,
              scales=len(scales),active=len(keep),selected=len(tag),
              repeat_selected=sum(q['repeat'] for q in scales),visits=sum(q['visits'] for q in scales),
              best=max(q['max_nominal'] for q in scales),best_repeat=max(q['max_repeat'] for q in scales))
    if not keep:
        return info,scales,[],[],{}
    packed=np.concatenate(keep)
    (status,rows,visits),shifts=dense.measure((job,packed,info,physical,free,trials))
    assert len(status)==len(summary)
    for r in rows:
        s=CASES.index(tag[r['slot']])
        basis=scales[s]
        assert r['draw']//len(first)==s
        r.update(scale=CASES[s],draw_origin=r['draw']%len(first),mass_grid=basis['mass_grid'],
                 radius_grid=basis['radius_grid'],logg_used=basis['logg_used'])
    return info,scales,rows,visits,shifts


def review(rows,controls):
    by_key={(v['source_id'],v['rule'],v['sign']):v for v in rows}
    assert len(by_key)==len(rows)
    for (sid,rule,sign),row in by_key.items():
        # Use the same numerical cuts, even for the shape-only
        # comparison. Store the stellar assumptions separately.
        def as_text(r):
            return {'z':'',**{k:'' if v is None else str(v) for k,v in r.items()}}
        row.update(**dense_review.tests(as_text(row),as_text(by_key[sid,rule,-sign])))
        if row['control_tic']:
            continue
        col=0 if sign==1 else 1
        tests=np.array([v for s,v in controls[rule].items() if not by_key[s,rule,sign]['control_tic']])
        n=int(row['trials'])
        assert tests.shape[1:]==(n+1,2)
        family=tests[:,1:,col].max(axis=0)
        both=tests[:,1:].max(axis=(0,2))
        assert np.isclose(controls[rule][sid][0,col],row['score'],atol=1.e-8)
        count=int(np.sum(family>=row['score']))
        row.update(family_stars=len(tests),family_ge=count,family_tail=(count+1.)/(n+1.),
                   either_tail=(np.sum(both>=row['score'])+1.)/(n+1.))


def run(smoke,trials,workers):
    assert trials>=3 and (smoke or trials==TRIALS)
    folder=(OUT/'smoke' if smoke else OUT)/'gravity_grid'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    stars=sample(pins)
    physical,free=[OUT/'dense_search'/k for k in ('draw_peaks.so','rank_peaks.so')]
    for library in (physical,free):
        pin(pins,library)
    fits,stellar=di.star_inputs(pins,stars)
    for r in stars:
        if not r['control_tic']:
            scale=stellar[r['source_id']]
            assert not scale['mass_flame'] and not scale['radius_flame']
    tasks=[(job,fits[job[0]['source_id']],physical,free,trials) for job in dg.jobs(pins,stars)]
    print('Inputs',len(pins),'stars',len(tasks),'trials',trials,flush=True)
    records=[]
    templates=[]
    winners=[]
    visits=[]
    controls={k:{} for k in dense.METHODS}
    with ProcessPoolExecutor(workers) as pool:
        for i,(info,scales,rows,events,scores) in enumerate(pool.map(evaluate,tasks)):
            records.append(info)
            templates+=scales
            winners+=rows
            visits+=events
            for name,v in scores.items():
                controls[name][info['source_id']]=v
            print(i+1,info['tic_id'],info['selected'],info['repeat_selected'],len(events),flush=True)
    assert len(winners)==sum(2*len(v) for v in controls.values())
    assert len(visits)==sum(r['selected'] for r in winners)
    review(winners,controls)
    dest=folder/'rotations.npz'
    np.savez_compressed(dest,**{k+'.'+s:v for k,items in controls.items() for s,v in items.items()})
    files={dest.name:sha(dest)}
    for name,items in [('stars',records),('scales',templates),('winners',winners),('visits',visits)]:
        path=(folder if smoke else CAT)/('gravity_'+name+'.csv.gz')
        write(path,clean(items))
        files[path.name]=sha(path)
    extra=[r for r in records if not r['control_tic']]
    stats=dict(stars=len(records),additional=len(extra),scales=len(templates),trials=trials,
               clocks=len(winners),visits=len(visits),sectors=sum(r['sectors'] for r in extra),
               eligible=sum(r['selected']>0 for r in extra),
               repeated=sum(r['repeat_selected']>0 for r in extra),
               **{k+'_'+str(sign):sum(bool(r[k]) for r in winners
                                       if r['sign']==sign and not r['control_tic'])
                  for k in ('review','shape_review') for sign in (-1,1)})
    dump(folder/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))

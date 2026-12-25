"""Freeze repeat tests for the single-epoch detector and polarity signals.

Use the selected epoch as the origin in every case. The OpenOrbit period,
a Gaia epoch fit forced through that one event and up to three individual
draws chosen on that event alone are separate probes. No later TESS
measurement is used to choose their periods. Keep the learned multi-epoch
clock as a labeled reference for the four known controls only.
"""
import argparse
from collections import defaultdict,Counter
import gzip
import json
import math

import numpy as np

from scripts.search.selection3_review import clean
from . import ROOT,CAT,OUT,sha,dump
from . import anchor_frames,lia_images,recurrence
from .catalog import write
from .census import source
from .epoch_checks import pin


def representatives(z,seed):
    stats,ok=recurrence.compatible(z,seed)
    p=z['period']
    w,c=seed['duration_days'],seed['center_btjd']
    d=z['duration']
    dt=np.abs((c-z['t0']+p/2)%p-p/2)
    geom=(dt<.5*(np.maximum(.02,d)+max(.02,w)))&(z['impact']<1)&z['detached']
    scale=geom&(d>=w/2.2)&(d<=w/.4)
    assert int(scale.sum())==stats['duration_contact']
    # Use a duration match even if the measured flux was
    # negative, missing or inconsistent with any dark companion.
    if ok.any():
        basis='point'
    elif scale.any():
        basis,ok='width',scale
    elif geom.any():
        basis,ok='contact',geom
    else:
        return dict(stats,draw_basis='none',kept=0),[]
    values=np.flatnonzero(ok)
    values=values[np.argsort(p[values],kind='stable')]
    stats.update(kept=len(values),draw_basis=basis,period_std=np.std(p[ok]),
                 period_low=p[values[0]],period_high=p[values[-1]])
    used=set()
    records=[]
    for tag,percent in [('p50',.5),('p10',.1),('p90',.9)]:
        idx=values[round(percent*(len(values)-1))]
        if p[idx] in used:
            continue
        used.add(p[idx])
        records.append(dict(label=tag,period_days=p[idx],draw=idx,
                    predicted_duration=d[idx],predicted_point=1.e6*z['amplitude_point'][idx],
                    predicted_compact=1.e6*z['amplitude'][idx],usable=z['usable'][idx],
                    predicted_mass=z['m2'][idx],distance=dt[idx],impact=z['impact'][idx]))
    return stats,records


def indicators(row,pins,preview):
    name=row['test_id']
    path=(OUT/'smoke' if preview else OUT)/'direct_orbits/fits'/(name+'.json.gz')
    if preview and not path.exists():
        return []
    pin(pins,path)
    with gzip.open(path,'rt') as stream:
        test=json.load(stream)
    assert test['source_id']==row['source_id'] and name==test['test_id']
    c=float(row['center_btjd'])
    assert test['record']['centers']==[c]
    m=test['gaia']
    fit=m['fits']['central']
    assert abs(fit['tc']-c)<1.e-6
    return [dict(label='central',period_days=fit['period'],joint_rv=m['used_rv'],
                 central_delta=fit['delta'],nested=m['ordered'],converged=fit['converged'],
                 predicted_mass=fit.get('dark_mass'),predicted_duration=fit.get('central_width'),
                 predicted_point=fit.get('point_ppm'),gaia_sigma=fit.get('p_error'))]


def probes(pins,preview):
    q=anchor_frames.interests(pins)
    controls={r['event_id'] for g in q.values() for r in g if r['control_tic']}
    peaks={}
    for v in source(CAT/'direct_image_visits.csv.gz',pins):
        k=v['event_id']
        if k not in controls or v['selected']!='True':
            continue
        if v['tic_id']=='63082902' and v['sector']=='46':
            continue
        if k not in peaks or float(v['pc4_snr'])>float(peaks[k]['pc4_snr']):
            peaks[k]=v
    assert peaks.keys()==controls
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in q}
    levels=levels_for_controls(pins)
    for sid,events in q.items():
        star=stars[sid]
        match=lia_images.match(star,pins)
        sample=ROOT/match['orbit_sample_path']
        pin(pins,sample,match['sample_sha256'])
        with np.load(sample,allow_pickle=False) as data:
            z={k:data[k] for k in data}
        for row in events:
            control=bool(row['control_tic'])
            if control:
                v=peaks[row['event_id']]
                origin=float(v['center_btjd'])
                sector=int(v['sector'])
                ppm=1.e6*float(v['pc4_eps'])/float(levels[sid])
                snr=float(v['pc4_snr'])
                others=[dict(label='reference',period_days=float(row['period_days']))]
            else:
                origin=float(row['center_btjd'])
                sector=int(row['single_sector'])
                ppm=float(row['pc4_ppm']) if row['pc4_ppm'] else None
                snr=float(row['pc4_snr']) if row['pc4_snr'] else None
                assert float(row['period_days'])==float(star['period_days'])
                others=indicators(row,pins,preview)
            width=float(row['duration_days'])
            params=dict(duration_days=width,center_btjd=origin,raw_ppm=ppm,raw_snr=snr,
                        primary_scale=star['primary_scale'])
            counts,draws=representatives(z,params)
            base={k:row[k] for k in ('source_id','tic_id','control_tic','branch','kind','g_mag','sample',
                                      'new_source','no_nss_solution','flag_bits','nss_class')}
            base.update(seed_id=row['test_id'],seed_sector=sector,sign=1,openorbit_days=float(star['period_days']),
                        **params,**counts)
            for detail in [dict(label='catalog',period_days=float(star['period_days'])),*others,*draws]:
                key=row['test_id']+'_anchor_'+detail['label']
                assert detail['period_days']>0
                yield clean(dict(base,test_id=key,**detail))


def levels_for_controls(pins):
    return {r['source_id']:r['nominal_eps'] for r in source(CAT/'detector_series.csv.gz',pins) if r['control_tic']}


def opportunities(r,stamps):
    p,c=float(r['period_days']),float(r['center_btjd'])
    for s,meta in sorted(stamps.items()):
        start=float(meta['first_btjd'])
        end=float(meta['last_btjd'])
        for n in range(math.ceil((start-c)/p),math.floor((end-c)/p)+1):
            yield s,n,c+n*p


def jobs(pins,preview):
    base=OUT/'smoke' if preview else None
    clocks=defaultdict(list)
    for r in source(base/'anchor_clocks/anchor_clocks.csv' if preview else CAT/'anchor_clocks.csv',pins):
        clocks[r['source_id']].append(r)
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in clocks}
    levels={r['source_id']:r for r in source(CAT/'detector_series.csv.gz',pins) if r['source_id'] in clocks}
    inventory=defaultdict(dict)
    if preview and not (base/'anchor_frames/anchor_assets.csv.gz').exists():
        for star,s,stamp in anchor_frames.inventory(pins):
            inventory[star['source_id']][s]=stamp
    else:
        path=base/'anchor_frames/anchor_assets.csv.gz' if preview else CAT/'anchor_assets.csv.gz'
        for r in source(path,pins):
            inventory[r['source_id']][int(r['sector'])]=r
    for sid,tests in clocks.items():
        frames=inventory[sid]
        if preview and not all(frames.values()):
            continue
        assert frames and all(frames.values())
        visits=defaultdict(list)
        for r in tests:
            times=list(opportunities(r,frames))
            assert (int(r['seed_sector']),0,float(r['center_btjd'])) in times, r['test_id']
            for s,n,t in times:
                visits[s].append((r,n,t))
        yield stars[sid],levels[sid],tests,dict(visits),{s:frames[s] for s in visits}


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'anchor_clocks'
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    records=list(probes(pins,preview))
    assert len(records)==len({r['test_id'] for r in records})
    base=[r for r in records if r['label']=='catalog']
    single=[r for r in base if not r['control_tic']]
    summary=dict(stars=len({r['source_id'] for r in base}),seeds=len(base),tests=len(records),
                 singles=len(single),controls=len(base)-len(single),
                 draw_basis=Counter(r['draw_basis'] for r in single),labels=Counter(r['label'] for r in records))
    assert preview or summary['labels']['central']==len(single)
    print(summary,flush=True)
    path=(dest if smoke else CAT)/'anchor_clocks.csv'
    write(path,records)
    dump(dest/'checks.json',dict(inputs=pins,summary=summary,files={path.name:sha(path)}))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

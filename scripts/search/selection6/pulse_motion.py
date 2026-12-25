"""Check known Solar System trajectories at every measured positive follow-up time.

Follow the signed reading choices of the sampled searches and all 12
visit windows of the joint orbit at TIC 274625582. Apply no ecliptic
latitude, single-event height, Gaia or local photometry cut. Reuse the
serial spacecraft-clock queries and the existing motion estimators.
Two hypotheses at the same observation remain separate time tests.
"""
import argparse
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

from . import CAT,OUT,ROOT,direct_objects as objects,direct_tracks as tracks
from . import arc_rates,differential
from .catalog import write
from .census import source

LEAD='valid.dense.chord'
VISITS=(('pulse_profiles','pulse_visits'),('wd_profiles','wd_clock_visits'))
CUBES=('opportunity_images','pulse_images','wd_images')


def clocks(pins):
    selected={}
    for name in ('pulse_panel','wd_clocks'):
        for q in source(CAT/(name+'.csv'),pins):
            if q['sign']=='1' and q['primary']=='True' and not q['control_tic']:
                assert q['test_id'] not in selected and q['no_nss_solution']=='True'
                selected[q['test_id']]=q
    r,=[r for r in source(CAT/'lead_orbits.csv',pins) if r['model_id']==LEAD]
    key=r['source_id']+'.lead.dense'
    assert r['tic_id']=='274625582'
    selected[key]=dict(r,test_id=key,kind='lead',sign='1',duration_days=r['width'])
    return selected


def windows(pins,preview=False):
    tests=clocks(pins)
    ids={r['source_id'] for r in tests.values()}
    stars={s['source_id']:s for s in source(CAT/'census.csv.gz',pins) if s['source_id'] in ids}
    assert ids==stars.keys()
    sky=SkyCoord([float(q['ra']) for q in stars.values()],[float(q['dec']) for q in stars.values()],unit='deg')
    lat=dict(zip(stars,sky.barycentrictrueecliptic.lat.deg,strict=True))
    epochs=defaultdict(list)
    for stage,name in VISITS:
        base=OUT/'smoke'/stage if preview else CAT
        for v in source(base/(name+'.csv.gz'),pins):
            key=v['test_id']
            if key not in tests or v['mode']!='projection' or v['used']!='True' or v['status']!='measured':
                continue
            q=tests[key]
            assert v['source_id']==q['source_id'] and v['sign']==q['sign']=='1'
            assert float(v['duration_days'])==float(q['duration_days'])
            epochs[key].append(v)
    lead,=[k for k,q in tests.items() if q['kind']=='lead']
    for v in source(CAT/'lead_orbit_visits.csv',pins):
        if v['model_id']==LEAD and v['status']=='measured':
            epochs[lead].append(dict(v,center_btjd=v['btjd']))
    assert len(epochs[lead])==int(tests[lead]['measured'])==12
    for key,group in epochs.items():
        q=tests[key]
        sid=q['source_id']
        s=stars[sid]
        assert s['tic_id']==q['tic_id']
        assert len({int(v['cycle']) for v in group})==len(group)
        for j,v in enumerate(sorted(group,key=lambda r:-float(r['z'])),1):
            center=float(q['center_btjd'])+float(q['period_days'])*int(v['cycle'])
            assert abs(center-float(v['center_btjd']))<1.e-8
            item={k:s[k] for k in ('source_id','tic_id','sample')}
            item.update(event_id=key,sector=v['sector'],duration_days=q['duration_days'],center_btjd=v['center_btjd'])
            # The earlier driver sorts by this temporary field. These are
            # profile scores, not PC4 box scores, so relabel them at export.
            z=float(v['z'])
            aux=dict(cycle=v['cycle'],pc4_snr=z,native_snr=z,latitude=float(lat[sid]),
                     why='lead' if key==lead else q['grid'],rank=j)
            yield item,aux


def stamps(pins,preview=False):
    found={}
    for name in CUBES:
        path=(OUT/'smoke'/name if preview else CAT)/(name+'.csv.gz')
        if preview and not path.exists():
            continue
        for q in source(path,pins):
            r=found.setdefault((q['source_id'],int(q['sector'])),q)
            assert r['raw_sha256']==q['raw_sha256'] and r['file']==q['file']
    for q in source(CAT/'arc_frames.csv.gz',pins):
        key=q['source_id'],int(q['sector'])
        if q['tic_id']=='274625582' and q['file']:
            assert found.setdefault(key,q)['raw_sha256']==q['raw_sha256']
    return found


def export(path,rows):
    for q in rows:
        q['profile_snr']=q.pop('pc4_snr')
        q['pc4_snr']=''
    write(path,rows)


def groups(stage,pins,stamps,preview):
    assert stage=='sampled'
    data=defaultdict(list)
    stream=tracks.early(stage,stamps) if preview else source(CAT/'sampled_moving_objects.csv.gz',pins)
    for q in stream:
        if str(q['window_hit'])=='True':
            data[q['event_id'],q['query_sha256']].append(q)
    tests=clocks(pins)
    for (key,_),group in data.items():
        test=tests[key]
        w,p=float(test['duration_days']),float(test['period_days'])
        for r in group:
            assert r['source_id']==test['source_id'] and float(r['duration_days'])==w
            assert r['sector']==group[0]['sector'] and r['cycle']==group[0]['cycle']
            assert abs(float(r['center_btjd'])-float(test['center_btjd'])-p*int(r['cycle']))<1.e-7
        yield group,min(.39*p,max(.75,2.5*w))


def detector(star,stamp,pins):
    try:
        return differential.detector(star,stamp,pins)
    except ValueError:
        # The trajectory code uses the complete square pixel layout.
        # Supply the exact same operator with zero weights off silicon.
        a=arc_rates.border(star,stamp,pins)
        with fits.open(ROOT/stamp['file']) as h:
            flux=h[1].data
            ok=(flux['QUALITY']==0)&np.isfinite(flux['TIME'])
            rows,cols=arc_rates.rectangle(np.isfinite(flux['FLUX'][ok]))
            a.shape=flux['FLUX'].shape[1:]
        a.center=np.asarray(a.wcs.world_to_pixel_values(float(star['ra']),float(star['dec'])))
        index=np.arange(np.prod(a.shape)).reshape(a.shape)[rows,cols].ravel()
        def padded(values):
            out=np.zeros((*values.shape[:-1],np.prod(a.shape)))
            out[...,index]=values
            return out
        profile=a.profile
        a.profile=lambda xy:padded(profile(xy))
        a.ref=padded(a.ref)
        a.pixels=padded(a.pixels)
        a.proj=padded(padded(a.proj).T).T
        return a


def run(part,fetch,download,check,smoke,preview,passes,limit):
    assert not preview or (check or smoke) and not (fetch or download)
    def select(stage,pins):
        assert stage=='sampled'
        return windows(pins,preview)
    with patch.multiple(objects,targets=select,stamps=lambda pins:stamps(pins,preview),write=export):
        if part=='objects':
            assert not download and not limit and (not preview or check)
            if check:
                cubes=objects.stamps({})
                jobs=list(windows({},preview))
                for r,aux in jobs:
                    key=r['source_id'],int(r['sector'])
                    assert key in cubes,key
                    assert (ROOT/cubes[key]['file']).is_file()
                    _,base,_=objects.BATCH.get(r['sample'],objects.BATCH['main'])
                    target=objects.BATCHES.get(r['sample'],base)/'targets'/(r['source_id']+'.json')
                    assert objects.load(target)['match']['tic_id']==r['tic_id']
                print('Covered',len(jobs),len({r['event_id'] for r,a in jobs}))
            return objects.run('sampled',fetch,smoke,check,passes)
        assert part=='tracks' and not fetch and not check
        with patch.multiple(tracks,groups=groups,differential=SimpleNamespace(detector=detector)):
            return tracks.run('sampled',download,smoke,preview,passes,limit)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=('objects','tracks'))
    for arg in ('download','fetch','preview','check','smoke'):
        cli.add_argument('--'+arg,action='store_true')
    cli.add_argument('--passes',type=int,default=6)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))

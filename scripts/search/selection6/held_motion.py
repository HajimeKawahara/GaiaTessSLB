"""Check Solar System passages on the independent localization panel.

Use the positive held-season triggers, two-visit scale comparisons and
physical three-visit scale comparisons with held S/N of at least two.
Keep every measured epoch, including weak and negative observations in
such tests. These are nominal times, with no correction for any observed
shift of an individual pulse. Reuse previous TESS-centered queries only
when their observing times match.
"""
import argparse
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch
from astropy.coordinates import SkyCoord

from . import CAT,OUT,ROOT,direct_objects as objects,direct_tracks as tracks
from .census import source
from .pulse_motion import detector,export,stamps


def clocks(pins):
    selected={}
    for name in ('opportunity_review','wd_review'):
        for q in source(CAT/(name+'.csv.gz'),pins):
            if q['sign']!='1' or q['control_tic'] or q['available']!='True':
                continue
            if q['double_scale']=='True':
                selected[q['test_id']]='two'
            elif q['scaled']=='True' and float(q['held_z'] or '-inf')>=2.:
                selected[q['test_id']]='scaled'
    returned={}
    for r in source(CAT/'held_location_clocks.csv.gz',pins):
        if r['sign']=='1' and not r['control_tic']:
            key=r['test_id']
            if 'forecast' in r['selection'].split() or key in selected:
                assert r['no_nss_solution']=='True'
                returned[key]=dict(r,cause=selected.get(key,'season'))
    assert set(selected)<=returned.keys()
    assert len(returned)==len({r['source_id'] for r in returned.values()})
    return returned


def windows(pins,preview=False):
    clocks_by_id=clocks(pins)
    ids={r['source_id'] for r in clocks_by_id.values()}
    stars={s['source_id']:s for s in source(CAT/'census.csv.gz',pins) if s['source_id'] in ids}
    epochs=defaultdict(list)
    for q in source(CAT/'held_location_epochs.csv.gz',pins):
        if q['test_id'] in clocks_by_id and q['mode']=='original':
            assert q['status']=='measured'
            epochs[q['test_id']].append(q)
    for key,r in clocks_by_id.items():
        sid=r['source_id']
        s=stars[sid]
        coord=SkyCoord(float(s['ra']),float(s['dec']),unit='deg')
        lat=float(coord.barycentrictrueecliptic.lat.deg)
        assert s['tic_id']==r['tic_id'] and int(r['measured'])==len(epochs[key])
        for j,v in enumerate(sorted(epochs[key],key=lambda v:-float(v['z'])),1):
            t=float(r['center_btjd'])+float(r['period_days'])*int(v['cycle'])
            assert abs(t-float(v['center_btjd']))<1.e-8
            item={k:s[k] for k in ('source_id','tic_id','sample')}
            item.update(event_id=key,sector=v['sector'],duration_days=r['duration_days'],center_btjd=v['center_btjd'])
            z=float(v['z'])
            yield item,dict(cycle=v['cycle'],pc4_snr=z,native_snr=z,latitude=lat,why=r['cause'],rank=j)


def groups(stage,pins,stamps,preview):
    assert stage=='held'
    data=defaultdict(list)
    stream=tracks.early(stage,stamps) if preview else source(CAT/'held_moving_objects.csv.gz',pins)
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


def run(part,fetch,download,check,smoke,preview,passes,limit):
    assert not preview or (check or smoke) and not (fetch or download)
    def select(stage,pins):
        assert stage=='held'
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
            return objects.run('held',fetch,smoke,check,passes)
        assert part=='tracks' and not fetch and not check
        with patch.multiple(tracks,groups=groups,differential=SimpleNamespace(detector=detector)):
            return tracks.run('held',download,smoke,preview,passes,limit)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=('objects','tracks'))
    for arg in ('download','fetch','preview','check','smoke'):
        cli.add_argument('--'+arg,action='store_true')
    cli.add_argument('--passes',type=int,default=6)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))

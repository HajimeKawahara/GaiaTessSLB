"""Check for moving objects during the TESS peak-pair inspections.

Use every covered projection visit on a selected positive clock, including
the low-rank direct matches and observations that were missing in the
input catalogs. Preserve the period and duration of each hypothesis.
"""
import argparse
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

from astropy.coordinates import SkyCoord

from . import CAT,OUT,ROOT,direct_objects as objects,direct_tracks as tracks
from . import pair_panel,pair_data
from .pulse_motion import export,detector
from .census import source


def clocks(pins):
    return {r['test_id']:r for r in source(CAT/'pair_panel.csv',pins)
            if r['sign']=='1' and r['primary']=='True' and r['reference']=='False'}


def windows(pins,preview=False):
    tests=clocks(pins)
    stars={r['source_id']:r for r in pair_panel.inputs(pins)[0]}
    coords=SkyCoord([float(q['ra']) for q in stars.values()],[float(q['dec']) for q in stars.values()],unit='deg')
    lat=dict(zip(stars,coords.barycentrictrueecliptic.lat.deg,strict=True))
    epochs=defaultdict(list)
    base=OUT/'smoke/pair_profiles' if preview else CAT
    for q in source(base/'pair_visits.csv.gz',pins):
        name=q['test_id']
        if name not in tests or q['mode']!='projection' or q['used']!='True' or q['status']!='measured':
            continue
        assert q['source_id']==tests[name]['source_id'] and q['sign']=='1'
        assert float(q['duration_days'])==float(tests[name]['duration_days'])
        epochs[name].append(q)
    for key,group in epochs.items():
        r=tests[key]
        sid=r['source_id']
        s=stars[sid]
        assert s['tic_id']==r['tic_id']
        assert len({int(v['cycle']) for v in group})==len(group)
        for j,v in enumerate(sorted(group,key=lambda q:-float(q['z'])),1):
            predicted=float(r['center_btjd'])+float(r['period_days'])*int(v['cycle'])
            assert abs(predicted-float(v['center_btjd']))<1.e-8
            record={k:s[k] for k in ('source_id','tic_id','sample')}
            record.update(event_id=key,sector=v['sector'],duration_days=r['duration_days'],center_btjd=v['center_btjd'])
            z=float(v['z'])
            extra=dict(cycle=v['cycle'],pc4_snr=z,native_snr=z,latitude=float(lat[sid]),why='pair',rank=j)
            yield record,extra


def stamps(pins,preview=False):
    stars,_=pair_panel.inputs(pins)
    group={r['source_id']:r['route'] for r in stars}
    stamps={}
    for label,(_,stage,_) in pair_data.PARTS.items():
        name='opportunity_images' if label=='opportunity' else stage
        root=OUT/'smoke'/name if preview and label=='pair' else CAT
        for q in source(root/(name+'.csv.gz'),pins):
            sid=q['source_id']
            if group.get(sid)!=label:
                continue
            key=sid,int(q['sector'])
            assert key not in stamps
            stamps[key]=q
    assert len(stamps)==sum(int(q['total_sectors']) for q in stars)
    return stamps


def groups(stage,pins,stamps,preview):
    assert stage=='paired'
    data=defaultdict(list)
    stream=tracks.early(stage,stamps) if preview else source(CAT/'paired_moving_objects.csv.gz',pins)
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
        assert stage=='paired'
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
            return objects.run('paired',fetch,smoke,check,passes)
        assert part=='tracks' and not fetch and not check
        with patch.multiple(tracks,groups=groups,differential=SimpleNamespace(detector=detector)):
            return tracks.run('paired',download,smoke,preview,passes,limit)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=('objects','tracks'))
    for arg in ('download','fetch','preview','check','smoke'):
        cli.add_argument('--'+arg,action='store_true')
    cli.add_argument('--passes',type=int,default=6)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))

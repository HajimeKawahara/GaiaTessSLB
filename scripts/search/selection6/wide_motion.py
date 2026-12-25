"""Identify possible moving bodies crossing positive wider TESS peaks.

For clocks surviving both image reductions, check the two strongest
projection visits at S/N >= 2 and all visits above that threshold within
30 degrees of the ecliptic. Include isolated high points even without
support from the rest of the series. Untested visits have no clearance.
"""
import argparse
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

from astropy.coordinates import SkyCoord

from . import CAT,OUT,ROOT,direct_objects as objects,direct_tracks as tracks
from . import wide_panel,wide_data
from .pulse_motion import export,detector
from .census import source


def clocks(pins):
    return {r['test_id']:r for r in source(CAT/'wide_panel.csv',pins)
            if r['sign']=='1' and r['primary']=='True' and r['reference']=='False'}


def stable(row,stem):
    def value(k):
        return float(row.get(stem+k) or '-inf')
    n=value('measured')
    return (n>=2 and value('positive')>=max(2.,.6*n) and value('z')>=3.
            and value('drop1')>=2. and value('away')>=2.)


def selected(profile,z,rank,latitude):
    result=[]
    if stable(profile,'') and stable(profile,'local_') and z>=2. and (rank<=2 or abs(latitude)<=30.):
        result.append('repeat')
    if z>=4. and (rank==1 or abs(latitude)<=30.):
        result.append('strong')
    if z>=3. and int(profile['measured'])==1:
        result.append('single')
    return ' '.join(result)


def windows(pins,preview=False):
    tests=clocks(pins)
    stars={r['source_id']:r for r in wide_panel.inputs(pins)[0]}
    coords=SkyCoord([float(q['ra']) for q in stars.values()],[float(q['dec']) for q in stars.values()],unit='deg')
    lat=dict(zip(stars,coords.barycentrictrueecliptic.lat.deg,strict=True))
    epochs=defaultdict(list)
    base=OUT/'smoke/wide_profiles' if preview else CAT
    profiles={q['test_id']:q for q in source(base/'wide_native_profiles.csv.gz',pins)
              if q['mode']=='projection' and q['test_id'] in tests}
    assert tests.keys()==profiles.keys() or preview
    for q in source(base/'wide_native_visits.csv.gz',pins):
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
        profile=profiles[key]
        assert len(group)==int(profile['measured'])
        for j,v in enumerate(sorted(group,key=lambda q:-float(q['z'])),1):
            reason=selected(profile,float(v['z']),j,lat[sid])
            if not reason:
                continue
            predicted=float(r['center_btjd'])+float(r['period_days'])*int(v['cycle'])
            assert abs(predicted-float(v['center_btjd']))<1.e-8
            record={k:s[k] for k in ('source_id','tic_id','sample')}
            record.update(event_id=key,sector=v['sector'],duration_days=r['duration_days'],center_btjd=v['center_btjd'])
            z=float(v['z'])
            extra=dict(cycle=v['cycle'],pc4_snr=z,native_snr=z,latitude=float(lat[sid]),why=reason,rank=j)
            yield record,extra


def stamps(pins,preview=False):
    stars,_=wide_panel.inputs(pins)
    group={r['source_id']:r['route'] for r in stars}
    stamps={}
    for label,(_,stage,_) in wide_data.PARTS.items():
        if label not in group.values():
            continue
        name='opportunity_images' if label=='opportunity' else stage
        root=OUT/'smoke'/name if preview and label=='wide' else CAT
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
    assert stage=='wide'
    data=defaultdict(list)
    stream=tracks.early(stage,stamps) if preview else source(CAT/'wide_moving_objects.csv.gz',pins)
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
        assert stage=='wide'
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
            return objects.run('wide',fetch,smoke,check,passes)
        assert part=='tracks' and not fetch and not check
        with patch.multiple(tracks,groups=groups,differential=SimpleNamespace(detector=detector)):
            return tracks.run('wide',download,smoke,preview,passes,limit)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=('objects','tracks'))
    for arg in ('download','fetch','preview','check','smoke'):
        cli.add_argument('--'+arg,action='store_true')
    cli.add_argument('--passes',type=int,default=6)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))

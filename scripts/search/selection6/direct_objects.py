"""Test moving objects at the promising additional detector epochs.

This ancillary check is deliberately targeted. In a 25-degree ecliptic
band check all selected cycles with PC4 S/N >= 3. Outside the band keep
the strongest high-priority epochs, isolated events, and supported
repeats, plus a long-period diagnostic. Archive queries are serial.
"""
import argparse
from collections import Counter,defaultdict
import time
from unittest.mock import patch

import requests
from astropy.coordinates import SkyCoord
from . import CAT,OUT,ROOT,dump,sha,load
from . import crossings,swept,lia_images,direct_more
from .census import source,BATCH
from .roster import BATCHES
from .epoch_checks import pin
from .catalog import write

STORE=OUT/'direct_objects'
PHASES=('initial','expanded','lia')


def targets(stage,pins):
    if stage=='lia':
        tests={q['test_id']:q for q in source(CAT/'lia_follow.csv',pins)}
        pairs=[('','lia_image_epochs.csv.gz')]
    else:
        tests={q['test_id']:q for q in source(CAT/'direct_clocks.csv',pins)}
        pairs=[('direct_','direct_image_visits.csv.gz'),('signed_','polarity_visits.csv.gz')]
        if stage=='expanded':
            pairs=[('','direct_all_epochs.csv.gz')]
    skip=set()
    if stage=='expanded':
        skip={(q['event_id'],q['sector'],q['cycle'])
              for q in source(CAT/'initial_moving_windows.csv',pins)}
    candidates=defaultdict(list)
    ids={q['source_id'] for q in tests.values()}
    positions=[q for q in source(CAT/'census.csv.gz',pins) if q['source_id'] in ids]
    coords=SkyCoord([float(q['ra']) for q in positions],[float(q['dec']) for q in positions],unit='deg')
    lat={q['source_id']:float(b) for q,b in zip(positions,coords.barycentrictrueecliptic.lat.deg,strict=True)}
    for prefix,file in pairs:
        for v in source(CAT/file,pins):
            key=prefix+v['event_id']
            if key not in tests or v['selected']!='True':
                continue
            assert v['status']=='measured'
            candidates[key].append(v)
    for key,group in candidates.items():
        q=tests[key]
        if q['control_tic'] and q['tic_id']!='63082902':
            continue
        def f(k):
            return float(q.get(k) or -1.e9)
        e=lat[q['source_id']]
        supported=(q['shoulders']!='' if stage=='lia' else
                   min(f('near_lower_snr'),f('far_lower_snr'))>=2. and f('pc4_other')>=1.5)
        priority=q.get('priority') in ('review','caution','inspect')
        single=q.get('kind') in ('single','weak')
        ranked=sorted(group,key=lambda v:-float(v['pc4_snr']))
        for j,v in enumerate(ranked):
            if (key,v['sector'],v['cycle']) in skip:
                continue
            z,n=float(v['pc4_snr']),float(v['native_snr'])
            why=[]
            if abs(e)<=25 and z>=3.:
                why.append('ecliptic')
            if j==0:
                if priority and z>=2.:
                    why.append('priority')
                if q['no_nss_solution']=='True' and z>=3.:
                    why.append('absent')
                if single and max(z,n)>=3.5:
                    why.append('isolated')
                if supported and z>=3.:
                    why.append('repeat')
                if z>=6. and len(group)<=6:
                    why.append('strong')
            if q['tic_id']=='382302753' and 'stack' in key:
                why.append('long')
            if q['tic_id']=='63082902' and v['sector']=='46' and max(z,n)>=3.:
                why.append('control')
            if not why:
                continue
            item={k:q[k] for k in ('source_id','tic_id','sample')}
            item.update(event_id=key,sector=v['sector'],duration_days=q['duration_days'],center_btjd=v['center_btjd'])
            aux=dict(cycle=v['cycle'],pc4_snr=z,native_snr=n,latitude=e,why=' '.join(why),rank=j+1)
            yield item,aux


def location(r,stamps,fetch):
    sid,s=r['source_id'],int(r['sector'])
    _,base,_=BATCH.get(r['sample'],BATCH['main'])
    target=BATCHES.get(r['sample'],base)/'targets'/(sid+'.json')
    if (sid,s) in stamps:
        raw=stamps[sid,s]
        info=STORE/'stamps'/sid/f's{s:04d}.json'
        model=dict(source_id=sid,sector=s,path=raw['file'],sha256=raw['raw_sha256'])
        if fetch and not info.exists():
            info.parent.mkdir(exist_ok=True,parents=True)
            dump(info,model)
        assert load(info)==model
    else:
        info=direct_more.locate(r,s)
        assert info is not None
    k=f"{sid}_s{s:04d}_{float(r['center_btjd']):.9f}"
    root=STORE/'queries'/k
    # Reuse exact observations from earlier tests only when the clock
    # correction and source match the query to native precision.
    oldkey=f"{r['tic_id']}_s{s:04d}_{float(r['center_btjd']):.6f}"
    earlier=[base/'extension_objects/queries',base/'repeat_objects/queries',base/'crossings/queries',
             base/'skybot',base/'weak_objects/queries']
    legacy=root
    if r['tic_id']:
        for path in earlier:
            loc=path/oldkey
            if (loc/'jpl_id.json').is_file() and (loc/'state_tess.json').is_file():
                old=load(loc/'jpl_id.json')
                utc=crossings.clock(r,info)[0].utc.jd
                if abs(utc-float((old.get('parameters') or old['params'])['obs-time']))<4.9e-9:
                    legacy=loc
                    break
    return target,info,root,legacy


def stamps(pins):
    return {(v['source_id'],int(v['sector'])):v for v in source(CAT/'detector_sectors.csv.gz',pins)}


def run(stage,fetch,smoke,check,passes):
    pins={}
    requests_all=list(targets(stage,pins))
    requests_all.sort(key=lambda pair:('long' not in pair[1]['why'],abs(pair[1]['latitude']),-pair[1]['pc4_snr']))
    print('Requested',len(requests_all),len({r['source_id'] for r,a in requests_all}),
          Counter(tag for r,a in requests_all for tag in a['why'].split()),flush=True)
    if check:
        return
    root=stage+'_objects'
    dest=(OUT/'smoke' if smoke else OUT)/root
    folder=dest if smoke else CAT
    dest.mkdir(exist_ok=True,parents=True)
    src=stamps(pins)
    def locate(r):
        return location(r,src,fetch)
    pending=requests_all
    windows,objects=[],[]
    with patch.object(crossings,'paths',locate):
        for i in range(passes if fetch else 1):
            failed=[]
            for j,(r,a) in enumerate(pending,1):
                try:
                    q,_,refs=crossings.inspect(r,fetch)
                except (requests.RequestException,ValueError) as exc:
                    if not fetch or i+1==passes:
                        raise
                    print('Retry',r['tic_id'],r['sector'],j,str(exc)[:100],flush=True)
                    failed.append((r,a))
                    continue
                for path,h in refs.items():
                    assert pins.setdefault(path,h)==h
                _,_,where,old=locate(r)
                q.update(**a,sample_test=stage)
                data=old/'jpl_id.json' if (old/'jpl_id.json').exists() else where/'jpl_id.json'
                status,found=swept.inspect(stage,q,data,pins)
                q.update(window_hits=status['window_hits'],additional_hits=status['additional_hits'])
                for v in found:
                    v.update(pc4_snr=a['pc4_snr'],why=a['why'])
                windows.append(q)
                objects+=found
                print('Checked',j,q['tic_id'],q['sector'],q['within_radius'],q['window_hits'],flush=True)
            pending=failed
            if not failed:
                break
            time.sleep(30.)
    assert len(windows)==len(requests_all)
    if fetch:
        return
    files={}
    for suffix,values in [('windows.csv',windows),('objects.csv.gz',objects)]:
        path=folder/(stage+'_moving_'+suffix)
        write(path,values)
        files[path.name]=sha(path)
    counts=dict(stars=len({r['source_id'] for r in windows}),tests=len({r['event_id'] for r in windows}),
                visits=len(windows),objects=len(objects),center=sum(r['within_radius'] for r in windows),
                hits=sum(bool(r['window_hits']) for r in windows),additional=sum(r['additional_hits'] for r in windows))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=counts))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=PHASES)
    for option in ['fetch','smoke','check']:
        cli.add_argument('--'+option,action='store_true')
    cli.add_argument('--passes',type=int,default=6)
    run(**vars(cli.parse_args()))

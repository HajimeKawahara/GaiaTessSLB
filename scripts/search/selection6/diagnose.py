"""Recheck the survey at both widths and compute additional phase-coherent stacks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time

import numpy as np
from scripts.search.selection3_review import (
    clean, local_fit, priorities, repeated_fits, timing, write_table,
)
from scripts.search.selection5_periodic import summary, orbit, assess
from scripts.common.pulse_search import fit_pulse
from . import OUT, ROOT, sha, load, dump
from .stack import pool as stack
from . import fast

# Paths are process-local. Tests use the same driver on the pilot archive.
BASE=OUT


def sectors(t,base):
    match=t['match']
    sid=t['source_id']
    n=set(t['coverage']['footprint_sectors'])
    n.update(map(int,match.get('supplied_sector_numbers','').split()))
    if len(n)!=t['requested_sectors']:  # earlier pilot records
        n={int(f.stem.split('_s')[-1]) for f in (base/'sectors').glob(sid+'_s*.json')}
    assert len(n)==t['requested_sectors']
    for s in sorted(n):
        path=base/'sectors'/f'{sid}_s{s:04d}.json'
        r=load(path)
        if r['complete']:
            m=r['sector']
            assert m['source_id']==sid and m['sector']==s
            with np.load(base/'processed'/(m['label']+'.npz')) as z:
                lc=dict(z)
            assert len(lc['time'])==m['usable_30min_bins']
            yield r, lc


def refit(series,c,w,p):
    fits,sub=repeated_fits(series,c,w,p)
    raw=[r for r in fits if r['series']=='raw']
    return raw,sub


def common_info(t,r):
    return dict(source_id=t['source_id'],tic_id=t['tic_id'],event_id=r['event_id'],
                gaia_period_days=float(t['period_days']),center_btjd=r['center_btjd'],
                duration_days=r['duration_days'],expected_duration_days=float(t['duration_days']),
                expected_amplitude_ppm=float(t['pulse_ppm']),flag_bits=int(t['flag_bits']),
                prior=t.get('prior'),nss_class=t.get('nss_class'),channel=t['channel'],
                primary_scale=t.get('primary_scale','FLAME'))


def raw_info(rows):
    s=summary(rows)
    h=[r['inside_residual_rms_over_noise'] for r in rows
       if r.get('inside_residual_rms_over_noise') is not None]
    return s,dict(amplitude_ppm=s.get('ppm'),local_snr=s.get('snr'),
                  inside_residual_rms_over_noise=float(np.median(h)) if h else None) if rows else None


def period_check(t,series,c,w,p):
    raw,sub=refit(series,c,w,p)
    s,local=raw_info(raw)
    geo=orbit(ROOT/t['orbit_sample_path'],dict(duration_days=w),
              np.unique([r['center_btjd'] for r in raw]),s)
    labels={**{'raw_'+k:v for k,v in s.items()},**geo}
    diagnosis=assess(labels)
    sap=[]
    lcs={m['sector']:(m,z) for m,z in series}
    for k in raw:
        m,lc=lcs[k['sector']]
        if m.get('flux_column')=='SAP_FLUX' or not np.isfinite(lc['sap']).any():
            continue
        fit=fit_pulse(lc['time'],lc['sap'],k['center_btjd'],w,bin_days=m['search_bin_days'])
        if fit:
            sap.append(dict(cycle=k['cycle'],sector=k['sector'],amplitude_ppm=fit['amplitude_ppm'],
                            error_ppm=fit['error_ppm']))
    return dict(raw=s,raw_fit=local,search=sub['search'],sap=summary(sap),fits=raw,orbit=geo,
                diagnostic=diagnosis,repeated=sub)


def timing_flags(z,c,w):
    check=timing(z,c,w)
    check.pop('all_orbit_timing_scope',None)
    return check


def periodic(t,series,z,e,kind):
    """Use every measurable conjunction and a common orbit at both tested widths."""
    p,c,w=e['period_days'],e['center_btjd'],e['duration_days']
    event=dict(**common_info(t,e),kind=kind,period_days=p,score=e['formal_depth_snr'],
               **timing_flags(z,c,w))
    measures=period_check(t,series,c,w,p)
    expected=event['expected_duration_days']
    pred=period_check(t,series,c,expected,p) if abs(expected-w)>1.e-10 else measures
    checks=priorities(event,measures['raw_fit'],None,measures['repeated'])
    event.update(timing_priority=checks['rv_timing_priority'],review_priority=checks['review_priority'],
                 repeat_priority=checks['repeat_priority'],scale_priority=checks['model_scale_priority'])
    for key,info in [('',measures),('pred_',pred)]:
        for label in ('cycles','positive','sectors','n3','snr','ppm','err','other_snr','chi2dof',
                      'min_sector_snr','odd_snr','even_snr','peak_snr'):
            event[key+label]=info['raw'].get(label)
        event[key+'diagnostic']=info['diagnostic']
        event[key+'sap_snr']=info['sap'].get('snr')
        event[key+'sap_ppm']=info['sap'].get('ppm')
        event[key+'removed_snr']=info['search'].get('local_formal_snr')
        for name in ('timing_joint','geometry_joint','compact_joint','point_joint_scale','point_q995_ppm'):
            event[key+name]=info['orbit'].get(name)
    event['raw_shape']=(measures['raw_fit'] or {}).get('inside_residual_rms_over_noise')
    # Distinguish the formal S5 screen from especially strong repeats outside the finite draw cloud.
    event['shared']=any(s['diagnostic']=='compatible' for s in (measures,pred))
    event['strong_repeat']=any(
        v['raw']['cycles']>=3 and v['raw'].get('snr',0)>=5 and (v['raw'].get('other_snr') or 0)>=3.
        and v['raw']['positive_fraction']>=.7 for v in (measures,pred))
    event['inspect']=bool(event['review_priority']=='high' or event['shared'] or event['strong_repeat'])
    return event,dict(key=e['event_id'],params=e,measured=measures,expected=pred)


def supplement(item):
    # Same broad envelope as selection4_supplement.selected, applied to the
    # two astrometric branches rather than an RV-selected foreground branch.
    height=item.get('geometry_amplitude_ppm_q005_q50_q995')
    duration=item.get('geometry_duration_days_q005_q50_q995')
    amp=(item.get('raw_local_fit') or {}).get('amplitude_ppm') or 0
    return bool(item['review_priority']!='high' and item['rv_timing_priority'] and
                (item['repeat_priority'] or item['photometric_priority']) and height and duration and
                0<amp<=1.5*height[2] and .5*duration[0]<=item['duration_days']<=1.4*duration[2])


def single(t,series,z,event,meta,lc):
    c,w,dt=event['center_btjd'],event['duration_days'],meta['search_bin_days']
    key=f"{event['label']}_t{c:.6f}_d{w:.6f}"
    period=float(t['period_days'])
    raw=local_fit(lc['time'],lc['flux'],c,w,dt)
    raw_fits,repeats=refit(series,c,w,period)
    info={**event,**common_info(t,dict(event,event_id=key)),**timing_flags(z,c,w)}
    checks=priorities(info,raw,None,repeats)
    supp=supplement(dict(info,**checks))
    s=summary(raw_fits)
    shape=(raw or {}).get('inside_residual_rms_over_noise')
    point=(info.get('geometry_amplitude_ppm_q005_q50_q995') or [None]*3)[2]
    local=(raw or {}).get('amplitude_ppm')
    error=(raw or {}).get('error_ppm')
    plausible=bool(point and local and error and local-2*error<=1.5*point)
    contact=info.get('geometry_contact_fraction')
    extra=bool(plausible and contact and contact>=.005 and shape is not None and shape<=2.
               and (raw or {}).get('local_snr',0)>=5)
    info.update(kind='single',review_priority=checks['review_priority'],supplement=bool(supp),
                photometric_priority=checks['photometric_priority'],timing_priority=checks['rv_timing_priority'],
                repeat_priority=checks['repeat_priority'],scale_priority=checks['model_scale_priority'],
                inspect=bool(checks['review_priority']=='high' or supp or extra),extra_priority=extra,
                raw_ppm=local,raw_snr=(raw or {}).get('local_snr'),raw_shape=shape,
                expected_ppm=info['expected_amplitude_ppm'],point_q995_ppm=point,cycles=s['cycles'],
                positive=s['positive'],other_snr=s.get('other_snr'),repeat_snr=s.get('snr'),
                search_bin_days=dt,provenance=meta['provenance'])
    return info,dict(key=key,raw=raw,repeats=raw_fits)


def analyze(sid):
    path=BASE/'targets'/(sid+'.json')
    dest=BASE/'screen/targets'/(sid+'.json')
    if dest.exists() and load(dest)['signature']==sha(path):
        return
    a=load(path)
    assert a['complete'] and a['source_id']==sid
    t=a['match']
    p=float(t['period_days'])
    peak=a['periodic_result']
    want=bool(peak and peak['formal_depth_snr']>=6)
    cover=dict(source_id=sid,tic_id=t['tic_id'],requested=a['requested_sectors'],
               searched=a['searched_sectors'],singles=a['positive_single_triggers'],periodic=int(want),
               grid_refined=bool(peak and peak.get('initial_grid_capped')),unavailable=len(a['unusable_sectors']))
    assert cover['searched']+cover['unavailable']==cover['requested']
    ev,details,stacked=[],[],{}
    if cover['searched'] and (want or p>=10):
        sample_path=ROOT/t['orbit_sample_path']
        assert t['sample_sha256']==sha(sample_path)
        with np.load(sample_path) as file:
            z=dict(file)
        data=list(sectors(a,BASE))
        series=[(r['sector'],lc) for r,lc in data]
        assert len(series)==cover['searched']
        for r,lc in data:
            for item in r['events']:
                if item['score']<6:
                    continue
                info,extra=single(t,series,z,item,r['sector'],lc)
                ev.append(info)
                if info['inspect']:
                    details.append(extra)
        assert len(ev)==cover['singles']
        if want:
            info,extra=periodic(t,series,z,dict(peak,event_id=sid+'_periodic'),'periodic')
            ev.append(info)
            details.append(extra)
        if p>=10:
            stacked=stack(z,series,float(t['duration_days']))
            eligible=[]
            for name in ['positive_geometry','positive_all']:
                fit=stacked.get(name,{})
                if fit.get('strength',0)<1 or fit['draw'] in eligible:
                    continue
                eligible.append(fit['draw'])
                obs=dict(event_id=sid+'_stack_'+name[9:],period_days=fit['period'],
                         center_btjd=fit['center'],duration_days=fit['width'],formal_depth_snr=fit['score'])
                info,extra=periodic(t,series,z,obs,'stack')
                info.update(stack_observed=fit['observed'],stack_positive=fit['positive'],
                            stack_others=fit['other_snr'],stack_transits=fit['transits'],stack_compact=fit['compact'])
                ev.append(info)
                details.append(extra)
    record=dict(signature=sha(path),coverage=cover,events=ev,detail=details,stack=stacked)
    dump(dest,clean(record))

def collect():
    dest=BASE/'screen'
    coverage=[]
    stacks=[]
    by_kind={'single':[],'periodic':[],'stack':[]}
    for path in sorted((dest/'targets').glob('*.json')):
        record=load(path)
        r=record['coverage']
        assert r['source_id']==path.stem
        coverage.append(r)
        if record['stack']:
            detail=dict(source_id=path.stem,tic_id=r['tic_id'])
            for k,v in record['stack'].items():
                if isinstance(v,dict):
                    detail.update({k+'_'+n:w for n,w in v.items()})
                else:
                    detail[k]=v
            stacks.append(detail)
        for e in record['events']:
            # Keep detailed timing distributions in the per-source record.
            by_kind[e['kind']].append({k:v for k,v in e.items() if not k.endswith(
                ('_q005_q50_q995','_timing_status','_nearest_offset_days'))})
    bkeys={r['source_id'] for r in coverage}
    if BASE==OUT:
        expected={p.stem for p in (BASE/'targets').glob('*.json') if load(p)['complete']}
        assert bkeys==expected
    stats=dict(complete_targets=len(bkeys),flags=Counter(),stacked=len(stacks),
               multiple_windows=sum(bool(r['two_windows']) for r in stacks))
    for k in ['positive_all','positive_geometry','negative_all','negative_geometry']:
        stats['flags'][k]=sum(r.get(k+'_strength',0)>=1 for r in stacks)
    write_table(dest/'coverage.csv',coverage)
    write_table(dest/'stack_scores.csv',stacks)
    for name,events in by_kind.items():
        assert len(events)==len({r['event_id'] for r in events})
        events.sort(key=lambda r:(not r['inspect'],-r['score'],r['event_id']))
        if name!='stack':
            assert len(events)==sum(r[name if name=='periodic' else 'singles'] for r in coverage)
        stats[name]=dict(events=len(events),sources=len({r['source_id'] for r in events}),
                         priority=sum(r['review_priority']=='high' for r in events),
                         inspect=sum(r['inspect'] for r in events),
                         shared=sum(r.get('shared',False) for r in events),
                         strong_repeat=sum(r.get('strong_repeat',False) for r in events))
        write_table(dest/(name+'.csv'),events)
    dump(dest/'summary.json',stats)
    print(stats,flush=True)


def run(workers,watch,smoke):
    global BASE
    if smoke:
        BASE=OUT/'smoke'
    dest=BASE/'screen'
    (dest/'targets').mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(fast.__file__),Path(__file__).with_name('stack.py'),
           ROOT/'scripts/search/selection3_review.py',ROOT/'scripts/search/selection5_periodic.py',
           ROOT/'scripts/common/pulse_search.py',OUT/'local_snr.so']
    state={str(f.relative_to(ROOT)):sha(f) for f in files}
    marker=dest/'manifest.json'
    if marker.exists():
        assert load(marker)==state
    else:
        dump(marker,state)
    done=set()
    with ProcessPoolExecutor(workers) as executor:
        while True:
            final=not watch or load(OUT/'progress.json')['stage']=='complete'
            todo=[p.stem for p in sorted((BASE/'targets').glob('*.json')) if
                  p.stem not in done and load(p)['complete']]
            for k,_ in enumerate(executor.map(analyze,todo,chunksize=4),1):
                if k%500==0:
                    print('Analyzed',k+len(done),flush=True)
            done.update(todo)
            print('Analyzed',len(done),'new',len(todo),flush=True)
            if final:
                break
            time.sleep(90)
    collect()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

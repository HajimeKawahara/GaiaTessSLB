"""Uniform Selection 3 trigger diagnostics and review priorities.

Process every recorded single score >= 6 and periodic formal SNR >= 6.
Priorities are uncalibrated review heuristics, never physical rejection rules.
RV conjunction timing is retained even when no Monte Carlo draw transits.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scripts.common.archive import ROOT
from scripts.common.pulse_search import fit_pulse, template
from scripts.search.expand_compact import read, dump

THRESHOLDS = dict(single_score=6., periodic_snr=6., local_snr=4.,
                  timing_fraction=.01, repeat_cycles=3, positive_fit_fraction=.8,
                  repeat_chi2_per_dof=3., shape_rms_sigma=3.,
                  duration_ratio_min=.4, duration_ratio_max=2.2, amplitude_ratio_max=8.)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def numeric(value):
    try:
        value=float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def above(value, threshold):
    return value is not None and value >= threshold


def ratio(numerator, denominator):
    a,b=numeric(numerator),numeric(denominator)
    return a/b if a is not None and b is not None and b>0 else None


def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def write_table(path, rows):
    # Always replace output, including an empty snapshot, to avoid stale triggers.
    rows=clean(rows)
    keys=list(dict.fromkeys(k for row in rows for k in row)) or ['source_id']
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows)


def timing(z, center, width):
    p,t0=np.asarray(z['period']),np.asarray(z['t0'])
    finite=np.isfinite(p)&(p>0)&np.isfinite(t0)
    duration=np.asarray(z['duration'])
    central=np.asarray(z.get('duration_central',duration))
    geometry=np.asarray(z['detached'],bool)&(np.asarray(z['impact'])<1)
    point=np.asarray(z.get('amplitude_point',z['amplitude']))
    masks={'all_orbit':finite, 'geometry':finite&geometry&np.isfinite(point)&(point>0),
           'compact':finite&np.asarray(z['usable'],bool)}
    delta=np.full(len(p),np.inf)
    delta[finite]=abs((center-t0[finite]+p[finite]/2)%p[finite]-p[finite]/2)
    result={'sample_draws':len(p),'finite_timing_draws':int(finite.sum()),
            'all_orbit_timing_scope':'RV conjunction phase without transit or companion-mass gating; not a transit probability.'}
    for label,good in masks.items():
        count=int(good.sum())
        result.update({label+'_draws':count,label+'_draw_fraction':count/len(p) if len(p) else None,
                       label+'_overlap':None,label+'_contact_fraction':None,
                       label+'_nearest_offset_days':None,
                       label+'_timing_status':'zero_draws_unknown' if not count else 'limited_draws' if count<30 else 'sampled'})
        if not count:continue
        durations=central[good] if label=='all_orbit' else duration[good]
        durations=np.where(np.isfinite(durations)&(durations>0),durations,width)
        contact=max(.02,width)/2+np.maximum(.02,durations)/2
        result[label+'_overlap']=float(np.mean(delta[good]<max(.02,width)))
        result[label+'_contact_fraction']=float(np.mean(delta[good]<contact))
        result[label+'_nearest_offset_days']=float(delta[good].min())
        result[label+'_duration_days_q005_q50_q995']=np.quantile(durations,[.005,.5,.995]).tolist()
        if label!='all_orbit':
            amplitude=point[good] if label=='geometry' else np.asarray(z['amplitude'])[good]
            amplitude=amplitude[np.isfinite(amplitude)]
            result[label+'_amplitude_ppm_q005_q50_q995']=(1e6*np.quantile(amplitude,[.005,.5,.995])).tolist() if len(amplitude) else None
    return result


def local_fit(time, flux, center, width, cadence):
    fit=fit_pulse(time,flux,center,width,bin_days=cadence)
    if fit is None:return None
    result={k:v for k,v in fit.items() if k not in ('baseline','half_window')}
    inside=(abs(time-center)<width/2)&np.isfinite(flux)
    if inside.any():
        x=(time[inside]-center)/fit['half_window']
        baseline=np.column_stack([np.ones(len(x)),x,x*x])@fit['baseline']
        model=baseline+fit['amplitude_ppm']*1e-6*template(time[inside],center,width)
        rms=float(np.sqrt(np.mean((flux[inside]-model)**2)))*1e6
        result['inside_residual_rms_over_noise']=ratio(rms,fit['noise_ppm'])
    else:result['inside_residual_rms_over_noise']=None
    return clean(result)


def summarize(events):
    valid=[event for event in events if numeric(event.get('amplitude_ppm')) is not None
           and numeric(event.get('error_ppm')) is not None and event['error_ppm']>0]
    if not valid:
        return dict(local_fits=0,local_unique_cycles=0,positive_local_fits=0,
                    positive_fit_fraction=None,local_mean_ppm=None,local_error_ppm=None,
                    local_formal_snr=None,constant_amplitude_chi2_per_dof=None)
    a=np.array([r['amplitude_ppm'] for r in valid]);e=np.array([r['error_ppm'] for r in valid]);w=e**-2
    mean=float(np.sum(w*a)/np.sum(w));error=float(np.sum(w)**-.5)
    return dict(local_fits=len(valid),local_unique_cycles=len({r['cycle'] for r in valid}),
        positive_local_fits=int(np.sum(a>0)),positive_fit_fraction=float(np.mean(a>0)),
        local_mean_ppm=mean,local_error_ppm=error,local_formal_snr=mean/error,
        constant_amplitude_chi2_per_dof=float(np.sum(((a-mean)/e)**2)/max(1,len(a)-1)))


def repeated_fits(series, center, width, period):
    fits=[]
    for meta,data in series:
        t=data['time'];cadence=float(meta['search_bin_days'])
        if not len(t):continue
        first=int(np.ceil((t.min()-center)/period));last=int(np.floor((t.max()-center)/period))
        for cycle in range(first,last+1):
            for label,key in [('raw','flux'),('search','search_flux')]:
                fit=local_fit(t,data.get(key,data['flux']),center+cycle*period,width,cadence)
                if fit is not None:fits.append(dict(series=label,sector=meta['sector'],cycle=cycle,**fit))
    summaries={label:summarize([r for r in fits if r['series']==label]) for label in ['raw','search']}
    return fits,summaries


def priorities(item, raw_fit, search_fit, repeated):
    expected=item['expected_amplitude_ppm']
    amplitude=raw_fit.get('amplitude_ppm') if raw_fit else item.get('amplitude_ppm')
    duration_ratio=ratio(item['duration_days'],item['expected_duration_days'])
    amplitude_ratio=ratio(amplitude,expected)
    shape=raw_fit.get('inside_residual_rms_over_noise') if raw_fit else None
    photometry=bool(raw_fit and above(raw_fit.get('local_snr'),THRESHOLDS['local_snr'])
                    and shape is not None and shape<THRESHOLDS['shape_rms_sigma'])
    raw_repeat=repeated['raw']
    repeat=bool(raw_repeat['local_unique_cycles']>=THRESHOLDS['repeat_cycles']
        and above(raw_repeat['local_formal_snr'],THRESHOLDS['local_snr'])
        and above(raw_repeat['positive_fit_fraction'],THRESHOLDS['positive_fit_fraction'])
        and raw_repeat['constant_amplitude_chi2_per_dof'] is not None
        and raw_repeat['constant_amplitude_chi2_per_dof']<THRESHOLDS['repeat_chi2_per_dof'])
    rv=above(item['all_orbit_contact_fraction'],THRESHOLDS['timing_fraction'])
    compact=(above(item['compact_contact_fraction'],THRESHOLDS['timing_fraction'])
             if item['compact_draws'] else None)
    scale=(THRESHOLDS['duration_ratio_min']<duration_ratio<THRESHOLDS['duration_ratio_max']
           and amplitude_ratio<THRESHOLDS['amplitude_ratio_max']) if duration_ratio is not None and amplitude_ratio is not None else None
    high=bool((photometry or repeat) and (rv or repeat) and scale is not False)
    return dict(raw_local_fit=raw_fit,search_local_fit=search_fit,
        raw_repeat_summary=raw_repeat,search_repeat_summary=repeated['search'],
        amplitude_to_prediction=amplitude_ratio,duration_to_prediction=duration_ratio,
        photometric_priority=photometry,repeat_priority=repeat,rv_timing_priority=rv,
        compact_timing_priority=compact,model_scale_priority=scale,
        review_priority='high' if high else 'standard',manual_review_required=True,
        disposition='unreviewed',physical_exclusion=False)


def process_target(task):
    row=task['row'];sid=row['source_id'];sample_path=Path(task['sample_path'])
    with np.load(sample_path) as f:z=dict(f)
    result=task['result_snapshot']
    sector_records=task['sector_snapshots']
    series=[]
    for sector in sector_records:
        meta=sector['sector']
        with np.load(Path(task['processed'])/(meta['label']+'.npz')) as f:data=dict(f)
        series.append((meta,data))
    match=result.get('match',{})
    common=dict(source_id=sid,tic_id=match.get('tic_id'),hypothesis=row['lens_hypothesis'],
        expected_amplitude_ppm=numeric(row.get('pulse_ppm')),
        expected_duration_days=numeric(row.get('duration_days')),
        gaia_period_days=float(row['period_days']),target_search_complete=bool(result.get('complete')),
        zero_usable_draws=not bool(np.asarray(z['usable']).any()))
    singles=[];repeat_records=[]
    for sector,(meta,data) in zip(sector_records,series):
        for event in sector['events']:
            if not above(numeric(event.get('score')),THRESHOLDS['single_score']):continue
            center,width=float(event['center_btjd']),float(event['duration_days'])
            identifier=f"{event['label']}_t{center:.6f}_d{width:.6f}"
            item={**event,**common,'tic_id':event.get('tic_id',common['tic_id']),
                  'event_id':identifier,'provenance':meta.get('provenance'),
                  'search_bin_days':meta['search_bin_days'],**timing(z,center,width)}
            raw=local_fit(data['time'],data['flux'],center,width,float(meta['search_bin_days']))
            search=local_fit(data['time'],data.get('search_flux',data['flux']),center,width,float(meta['search_bin_days']))
            fits,summaries=repeated_fits(series,center,width,common['gaia_period_days'])
            item.update(priorities(item,raw,search,summaries))
            item['repeat_ephemeris']='Event center plus nominal Gaia period; period uncertainty not marginalized.'
            singles.append(item);repeat_records.append(dict(event_id=identifier,kind='single',fits=fits))
    periodic=result.get('periodic_result')
    periodic=periodic if periodic and above(numeric(periodic.get('formal_depth_snr')),THRESHOLDS['periodic_snr']) else None
    if periodic:
        center,width,period=(float(periodic[k]) for k in ['center_btjd','duration_days','period_days'])
        fits,summaries=repeated_fits(series,center,width,period)
        periodic={**periodic,**common,'event_id':sid+'_periodic',**timing(z,center,width)}
        raw_summary=summaries['raw'];search_summary=summaries['search']
        # Per-cycle shape measurements remain in the detailed repeated-fit list.
        available=[r for r in fits if r['series']=='raw' and r.get('inside_residual_rms_over_noise') is not None]
        shape=float(np.median([r['inside_residual_rms_over_noise'] for r in available])) if available else None
        raw=dict(amplitude_ppm=raw_summary['local_mean_ppm'],local_snr=raw_summary['local_formal_snr'],inside_residual_rms_over_noise=shape) if raw_summary['local_fits'] else None
        search=dict(amplitude_ppm=search_summary['local_mean_ppm'],local_snr=search_summary['local_formal_snr']) if search_summary['local_fits'] else None
        periodic.update(priorities(periodic,raw,search,summaries))
        periodic['repeat_ephemeris']='Detected periodic-search ephemeris; trial selection and correlated errors uncalibrated.'
        repeat_records.append(dict(event_id=periodic['event_id'],kind='periodic',fits=fits))
    return clean(dict(source_id=sid,input_signature=task['signature'],singles=singles,periodic=periodic,
                      repeated_local_fits=repeat_records,scientific_vetting_complete=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,default=ROOT/'results/selection3_search_20261212')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--processed',type=Path,default=ROOT/'data/processed')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();batch=args.batch;out=args.output or batch/'screen'
    out.mkdir(parents=True,exist_ok=True);(out/'targets').mkdir(exist_ok=True)
    parents={r['source_id']:r for r in read(batch/'targets.csv')}
    if not parents:raise ValueError('The frozen target list is missing or empty')
    sectors=defaultdict(list)
    for path in sorted((batch/'sectors').glob('*.json')):sectors[path.name.split('_')[0]].append(path)
    model_hash=sha(Path(__file__));detector_hash=sha(ROOT/'scripts/common/pulse_search.py')
    tasks=[];done=[];errors=[];snapshot=[]
    for sid,row in parents.items():
        result_path=batch/'targets'/(sid+'.json')
        result_bytes=result_path.read_bytes() if result_path.exists() else None
        result=json.loads(result_bytes) if result_bytes else {}
        complete_sectors=[];sector_snapshots=[];single_count=0;inputs={}
        if result_bytes is not None:inputs[str(result_path)]=hashlib.sha256(result_bytes).hexdigest()
        for path in sectors[sid]:
            sector_bytes=path.read_bytes();sector=json.loads(sector_bytes)
            if not sector.get('complete'):continue
            complete_sectors.append(str(path));sector_snapshots.append(sector)
            inputs[str(path)]=hashlib.sha256(sector_bytes).hexdigest()
            single_count+=sum(above(numeric(e.get('score')),THRESHOLDS['single_score']) for e in sector['events'])
        periodic=result.get('periodic_result')
        has_periodic=bool(periodic and above(numeric(periodic.get('formal_depth_snr')),THRESHOLDS['periodic_snr']))
        if not single_count and not has_periodic:continue
        snapshot_item=dict(source_id=sid,input_signature=None,single_triggers=single_count,periodic_trigger=has_periodic)
        snapshot.append(snapshot_item)
        try:
            sample_path=ROOT/Path(row['orbit_sample_path']) if row.get('orbit_sample_path') else ROOT/'data/selection3_orbit_samples_20261212'/(row['orbit_key']+'.npz')
            inputs[str(sample_path)]=sha(sample_path)
            for sector in sector_snapshots:
                meta=sector['sector'];processed=args.processed/(meta['label']+'.npz')
                inputs[str(processed)]=sha(processed)
            signature=hashlib.sha256(json.dumps(dict(row=row,inputs=inputs,model_hash=model_hash,detector_hash=detector_hash),sort_keys=True).encode()).hexdigest()
            snapshot_item['input_signature']=signature
            cached=out/'targets'/(sid+'.json')
            old=json.loads(cached.read_text()) if cached.exists() else {}
            if old.get('input_signature')==signature:done.append(old)
            else:tasks.append(dict(row=row,sample_path=str(sample_path),result_snapshot=result,sector_snapshots=sector_snapshots,processed=str(args.processed),signature=signature))
        except Exception as exc:errors.append(dict(source_id=sid,error=repr(exc),stage='snapshot'))
    print('TRIGGER TARGETS',len(snapshot),'CACHED',len(done),'TO PROCESS',len(tasks),flush=True)
    def retain(result):
        dump(out/'targets'/(result['source_id']+'.json'),result);done.append(result)
    if args.workers==1:
        for task in tasks:
            try:retain(process_target(task))
            except Exception as exc:errors.append(dict(source_id=task['row']['source_id'],error=repr(exc),stage='diagnostics'))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(process_target,task):task['row']['source_id'] for task in tasks}
            for future in as_completed(futures):
                try:retain(future.result())
                except Exception as exc:errors.append(dict(source_id=futures[future],error=repr(exc),stage='diagnostics'))
                if len(done)%50==0:print('PROCESSED',len(done),'/',len(snapshot),flush=True)
    singles=[e for r in done for e in r['singles']]
    periodic=[r['periodic'] for r in done if r['periodic']]
    singles.sort(key=lambda e:(e['review_priority']!='high',-float(e['score']),int(e['source_id']),float(e['center_btjd'])))
    periodic.sort(key=lambda e:(e['review_priority']!='high',-float(e['formal_depth_snr']),int(e['source_id'])))
    write_table(out/'single_metrics.csv',singles);write_table(out/'periodic_metrics.csv',periodic)
    expected_single=sum(r['single_triggers'] for r in snapshot)
    expected_periodic=sum(r['periodic_trigger'] for r in snapshot)
    assert len({r['event_id'] for r in singles})==len(singles)
    if not errors:
        assert len(singles)==expected_single and len(periodic)==expected_periodic
    summary=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),frozen_targets=len(parents),
        trigger_targets_in_snapshot=len(snapshot),processed_trigger_targets=len(done),errors=errors,
        expected_single_triggers=expected_single,single_triggers=len(singles),
        expected_periodic_triggers=expected_periodic,periodic_triggers=len(periodic),
        single_priorities=dict(Counter(r['review_priority'] for r in singles)),
        periodic_priorities=dict(Counter(r['review_priority'] for r in periodic)),
        single_unknown_compact_geometry=sum(r['compact_draws']==0 for r in singles),
        periodic_unknown_compact_geometry=sum(r['compact_draws']==0 for r in periodic),
        capped_periodic_grids=sum(bool(r.get('period_grid_capped')) for r in periodic),
        automated_diagnostics_complete=not errors,scientific_vetting_complete=False,
        physical_exclusions=0,thresholds=THRESHOLDS,
        scope='Snapshot of all recorded triggers; priority flags do not establish physical exclusion or survey completeness.',
        raw_flux_definition='Prepared flux before orbital-harmonic removal, not native pixels or necessarily SAP.',
        repeat_error_scope='Local white-noise fit errors and fixed ephemerides; period uncertainty and correlated noise not marginalized.',
        input_sha256={str(batch/'targets.csv'):sha(batch/'targets.csv'),'review_implementation':model_hash,'pulse_search_implementation':detector_hash},
        snapshot=snapshot)
    dump(out/'summary.json',clean(summary));print(json.dumps({k:v for k,v in summary.items() if k!='snapshot'}),flush=True)
    if errors:raise SystemExit(1)


if __name__=='__main__':main()

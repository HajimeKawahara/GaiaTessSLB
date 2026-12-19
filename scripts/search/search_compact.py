"""Run a bounded, stratified pilot of the extended compact-companion search.

The blind single-event detector is reused. Short-period systems also receive
a periodic brightening search after removing the first two orbital harmonics.
All scores are exploratory and require light-curve and image vetting.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile, is_zipfile

import numpy as np
from astropy.timeseries import BoxLeastSquares
from scripts.common.archive import ROOT, RAW, http
from scripts.search.expand_compact import OUT as PARENT, SAMPLES, read, dump
from scripts.search.fetch_tess import inspect
from scripts.search.download_lcs import download
from scripts.common.pulse_search import prepare_spoc, search, fit_pulse, robust_sigma, write_csv, DURATIONS, BIN, PROCESSED

BATCH = os.environ.get('GAIA_TESS_BATCH', 'compact_pilot_20261207')
if not BATCH.replace('_', '').isalnum():
    raise ValueError('Invalid batch name')
OUT = ROOT/'results'/BATCH
os.environ['GAIA_TESS_BATCH'] = BATCH
from scripts.search.ffi_remaining import extract_cutout, NO_USABLE_CADENCES


def choose(per_class):
    OUT.mkdir(parents=True,exist_ok=True)
    selected=[];counts={}
    parent=read(PARENT/'ranked_sources.csv')
    # A broad dwarf/subgiant proxy keeps this pilot focused on luminous MS companions.
    ms_parent=[r for r in parent if r.get('primary_logg') and np.isfinite(float(r['primary_logg'])) and float(r['primary_logg'])>=3.5]
    write_csv(PARENT/'ranked_ms_sources.csv',ms_parent)
    for row in ms_parent:
        if row['previously_assessed']=='True':continue
        label=row['lens_hypothesis']
        if counts.get(label,0)>=per_class:continue
        selected.append(row);counts[label]=counts.get(label,0)+1
    previous=read(OUT/'targets.csv')
    if previous and [r['source_id'] for r in previous]!=[r['source_id'] for r in selected]:
        raise ValueError('Pilot target list is already fixed')
    write_csv(OUT/'targets.csv',selected)
    dump(OUT/'selection.json',{'per_class_limit':per_class,'targets':len(selected),'classes':counts,
         'parent_selection':str((PARENT/'selection.json').relative_to(ROOT)),
         'primary_gravity_proxy':'Gaia catalogue logg >= 3.5; broad dwarf/subgiant proxy, not an MS classification.',
         'gravity_filtered_parent_sources':len(ms_parent),
         'gravity_filtered_unassessed_parent_sources':sum(r['previously_assessed']=='False' for r in ms_parent),
         'ranking_sha256':hashlib.sha256((PARENT/'ranked_sources.csv').read_bytes()).hexdigest(),
         'scope':'First per_class previously unassessed targets of each mass hypothesis, by ranking score; not the entire expanded catalogue.'})
    print('SELECTED',len(selected),counts,flush=True)


def get_cutout(row,sector):
    path=RAW/'tesscut'/f"tic{row['tic_id']}_s{sector:04d}.zip"
    url='https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode(dict(ra=row['ra'],dec=row['dec'],x=7,y=7,units='px',sector=sector))
    if not is_zipfile(path):
        reply=http(url,path,max_time=300)
        if reply['http_status']!='200' or reply['curl_exit']!=0:raise RuntimeError(str(reply))
    if not is_zipfile(path):
        try:payload=json.loads(path.read_text())
        except (ValueError,UnicodeDecodeError):payload={}
        if ('No data found' in str(payload.get('msg','')) or
                (payload.get('results') == [] and payload.get('msg') == 'Missing sector information for input target. Cutout not performed.')):
            raise ValueError('TESScut unavailable for this target and sector: '+payload['msg'])
        raise ValueError('TESScut response is not a ZIP archive')
    with ZipFile(path) as z:
        name=next(name for name in z.namelist() if name.endswith('.fits'))
        fits_path=path.parent/Path(name).name
        if not fits_path.exists():fits_path.write_bytes(z.read(name))
    return fits_path,url


def harmonic_residual(time,flux,period):
    finite=np.isfinite(time)&np.isfinite(flux)
    phase=2*np.pi*(time-np.median(time))/period
    trend=(time-np.median(time))/max(np.ptp(time),1)
    design=np.column_stack([np.ones(len(time)),trend,np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)])
    keep=finite.copy()
    for _ in range(4):
        coef=np.linalg.lstsq(design[keep],flux[keep],rcond=None)[0]
        residual=flux-design@coef
        sigma=robust_sigma(residual[keep])
        keep=finite&(abs(residual)<3*max(sigma,1e-12))
    return residual,coef


def overlap(sample,center,duration):
    phase=(center-sample['t0']+sample['period']/2)%sample['period']-sample['period']/2
    return float(np.mean(sample['usable']&(abs(phase)<max(.02,duration))))


def periodic_search(time,flux,period,period_error,duration,cadence):
    sigma=robust_sigma(np.diff(flux))/np.sqrt(2)
    if len(time)<50 or not np.isfinite(sigma) or sigma<=0:return None
    span=np.ptp(time)
    spacing=max(duration*period/(4*max(span,period)),1e-8)
    needed=max(3,int(np.ceil(6*period_error/spacing))+1)
    count=min(501,needed)
    periods=np.unique(np.r_[period, np.linspace(max(.1,period-3*period_error),period+3*period_error,count)]) if period_error>0 else np.array([period])
    durations=np.unique(np.clip(np.array([.5,1,2])*duration,max(2*cadence,.005),min(.2*periods.min(),3.)))
    durations=durations[(durations>0)&(durations<periods.min())]
    if not len(durations):return None
    model=BoxLeastSquares(time,-flux,dy=sigma)
    power=model.power(periods,durations,objective='snr')
    k=int(np.nanargmax(power.power))
    center=float(power.transit_time[k]);width=float(power.duration[k]);best=float(power.period[k])
    phase=(time-center+best/2)%best-best/2
    inside=abs(phase)<width/2
    cycles=np.unique(np.round((time[inside]-center)/best).astype(int))
    return {'period_days':best,'center_btjd':center,'duration_days':width,'amplitude_ppm':float(power.depth[k]*1e6),
            'formal_depth_snr':float(power.depth_snr[k]),'cycles_with_in_pulse_samples':len(cycles),
            'period_grid_points':len(periods),'period_grid_capped':needed>count,
            'cadence_days':cadence,'period_search_half_width_days':3*period_error,
            'score_note':'Formal box-model SNR; correlated variability and period trials are not calibrated.'}


def orbit_sample_path(row):
    supplied=row.get('orbit_sample_path')
    return ROOT/Path(supplied) if supplied else SAMPLES/(row['orbit_key']+'.npz')


def run_target(row):
    sid=row['source_id'];sample_path=orbit_sample_path(row)
    output=OUT/'targets'/f'{sid}.json'
    if output.exists():
        cached=json.loads(output.read_text())
        if cached.get('complete'):return cached
    with np.load(sample_path) as z:sample=dict(z)
    try:
        matched,products=inspect(row,sample_path=sample_path)
        from scripts.search.expand_coverage import audit_one
        # This call uses the fresh coverage cache but has no historical sectors for new sources.
        coverage=audit_one({**matched,'searched_sector_numbers':''})
        if not coverage['complete']:raise RuntimeError(coverage['error'])
    except Exception as exc:
        result={'source_id':sid,'complete':False,'error':str(exc)};dump(output,result);return result
    by_sector={int(p['sector']):p for p in products}
    sectors=sorted(set(coverage['footprint_sectors'])|set(by_sector))
    results=[];times=[];residuals=[];cadences=[]
    period=float(row['period_days']);expected=float(row['duration_days'])
    for sector in sectors:
        label=f"tic{matched['tic_id']}_s{sector:04d}_gaia{sid}_compact"
        checkpoint=OUT/'sectors'/f'{sid}_s{sector:04d}.json'
        if checkpoint.exists():
            result=json.loads(checkpoint.read_text())
        else:result={}
        if not result.get('complete') and result.get('error')!=NO_USABLE_CADENCES:
            try:
                requested=max(1/720,min(BIN,expected/6)) if period<50 else (1/144 if expected<.12 else BIN)
                product=by_sector.get(sector)
                data=None
                if product:
                    try:
                        product=download(product);data,meta=prepare_spoc(product,requested)
                    except Exception as exc:
                        print('SUPPLIED FALLBACK',sid,sector,str(exc)[:150],flush=True)
                if data is None:
                    path,url=get_cutout(matched,sector)
                    data,meta=extract_cutout(path,float(row['ra']),float(row['dec']),requested)
                    product=dict(source_id=sid,tic_id=matched['tic_id'],sector=sector,provenance='TESScut aperture',
                                 path=str(path.relative_to(ROOT)),uri=url,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                if len(data['time'])<50:raise ValueError('Fewer than 50 usable photometric samples')
                cadence=max(requested,round(float(np.median(np.diff(data['time'])))*86400)/86400)
                data['search_flux']=data['flux'].copy()
                coefficients=None
                if period<50:
                    data['search_flux'],coefficients=harmonic_residual(data['time'],data['flux'],period)
                np.savez_compressed(PROCESSED/(label+'.npz'),**data)
                events=[];scales=[]
                # Repetition is the principal diagnostic below 10 days; avoid imposing a multi-day local pulse baseline there.
                if period>=10:
                    widths=sorted({*DURATIONS,max(4*cadence,min(.2*period,expected))})
                    events,scales=search(data['time'],data['search_flux'],durations=widths,bin_days=cadence)
                    for e in events:
                        e.update(source_id=sid,tic_id=matched['tic_id'],sector=sector,label=label,
                                 orbit_overlap_fraction=overlap(sample,e['center_btjd'],e['duration_days']))
                        sap=fit_pulse(data['time'],data['sap'],e['center_btjd'],e['duration_days'],bin_days=cadence)
                        e['sap_amplitude_ppm']=sap['amplitude_ppm'] if sap else None
                        e['sap_local_snr']=sap['local_snr'] if sap else None
                result={'complete':True,'sector':{**product,**meta,'label':label,'search_bin_days':cadence,
                         'usable_30min_bins':len(data['time']),'expected_duration_resolved':expected>=4*cadence,'start_btjd':float(data['time'].min()),'stop_btjd':float(data['time'].max()),
                         'point_to_point_ppm':robust_sigma(np.diff(data['flux']))/np.sqrt(2)*1e6,
                         'orbital_harmonic_coefficients':coefficients.tolist() if coefficients is not None else None,
                         'single_event_search_performed':period>=10,'duration_scales':scales},'events':events}
            except Exception as exc:
                result={'complete':False,'source_id':sid,'tic_id':matched['tic_id'],'sector_number':sector,'error':str(exc)}
            dump(checkpoint,result)
        results.append(result)
        if result['complete'] and period<50:
            with np.load(PROCESSED/(label+'.npz')) as d:
                times.append(d['time']);residuals.append(d['search_flux']);cadences.append(result['sector']['search_bin_days'])
    periodic=None
    if times:
        time=np.concatenate(times);flux=np.concatenate(residuals);order=np.argsort(time);time=time[order];flux=flux[order]
        periodic=periodic_search(time,flux,period,float(row['period_error_days']),expected,float(np.median(cadences)))
        if periodic:
            periodic['orbit_overlap_fraction']=overlap(sample,periodic['center_btjd'],periodic['duration_days'])
            periodic['source_id']=sid;periodic['tic_id']=matched['tic_id']
    unusable=[r for r in results if not r['complete'] and (r.get('error')==NO_USABLE_CADENCES or any(note in r.get('error','') for note in ['outside the CCD science region','TESScut unavailable for this target and sector']))]
    failures=[r for r in results if not r['complete'] and r not in unusable]
    result={'source_id':sid,'match':matched,'coverage':coverage,'complete':not failures,
            'searched_sectors':sum(r['complete'] for r in results),'requested_sectors':len(sectors),
            'positive_single_triggers':sum(e['score']>=6 for r in results if r['complete'] for e in r['events']),
            'periodic_result':periodic,'unusable_sectors':unusable,'failures':failures}
    dump(output,result)
    print('PILOT',matched['tic_id'],row['lens_hypothesis'],'searched',result['searched_sectors'],'/',len(sectors),
          'single triggers',result['positive_single_triggers'],'periodic SNR',periodic['formal_depth_snr'] if periodic else None,flush=True)
    return result


def run():
    rows=read(OUT/'targets.csv');results=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('GAIA_COMPACT_WORKERS','12'))) as pool:
        futures={pool.submit(run_target,row):row['source_id'] for row in rows}
        for future in as_completed(futures):
            try:results.append(future.result())
            except Exception as exc:results.append({'source_id':futures[future],'complete':False,'error':str(exc)})
    dump(OUT/'run_results.json',results)
    write_csv(OUT/'tess_matches.csv',[r['match'] for r in results if 'match' in r])
    write_csv(OUT/'periodic_triggers.csv',[r['periodic_result'] for r in results if r.get('periodic_result') and r['periodic_result']['formal_depth_snr']>=6])
    print('PILOT RUN COMPLETE',len(results),'targets; unresolved',sum(not r['complete'] for r in results),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['choose','run']);parser.add_argument('--per-class',type=int,default=50)
    args=parser.parse_args();choose(args.per_class) if args.stage=='choose' else run()

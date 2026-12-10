"""Fixed-ephemeris sensitivity, timing and image checks after full-parent triage."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT
from scripts.common.pulse_search import PROCESSED, fit_pulse, template, write_csv
from scripts.search.expand_compact import read, dump, sample_orbit
from scripts.followup.check_20227700 import local_fit, summarize

BATCH=ROOT/'results/compact_remaining_20261210'
OUT=BATCH/'followup007'


def photometry():
    rows=[];combined=[]
    for r in read(OUT/'photometry_targets.csv'):
        sid,tic=r['source_id'],r['tic_id'];period,center,width=[float(r[k]) for k in ['period_days','center_btjd','duration_days']]
        predicted=float(r['expected_duration_days']);durations=list(dict.fromkeys([width,predicted]))
        events=json.loads((BATCH/'screen007/targets'/f'{sid}.json').read_text())['local_cycle_fits']
        series={};records=[]
        for event in events:
            sector=event['sector']
            if sector not in series:
                meta=json.loads((BATCH/'sectors'/f'{sid}_s{sector:04d}.json').read_text())['sector']
                with np.load(PROCESSED/(meta['label']+'.npz')) as z: data=dict(z)
                series[sector]=(data,meta)
            data,meta=series[sector];t=data['time'];c=center+event['cycle']*period
            for column in ['flux','sap']:
                if column not in data or not np.isfinite(data[column]).any():continue
                for duration in durations:
                    if fit_pulse(t,data[column],c,duration,bin_days=meta['search_bin_days']) is None:continue
                    for order in [2,4]:
                        f=local_fit(t,data[column],c,duration,order,max(1.5,2.5*duration))
                        if f is None:continue
                        records.append(dict(tic_id=tic,source_id=sid,sector=sector,cycle=event['cycle'],
                            center_btjd=c,column=column,duration_days=duration,baseline_order=order,
                            **{k:v for k,v in f.items() if not isinstance(v,np.ndarray)}))
        rows.extend(records)
        for column in ['flux','sap']:
            for duration in durations:
                for order in [2,4]:
                    chosen=[r for r in records if r['column']==column and r['duration_days']==duration and r['baseline_order']==order]
                    if not chosen:continue
                    for error in ['formal_error_ppm','hac_6h_error_ppm']:
                        combined.append(dict(tic_id=tic,source_id=sid,column=column,duration_days=duration,
                            baseline_order=order,error_model=error,**summarize(chosen,error)))
        print('PHOTOMETRY',tic,'events',len(events),'fits',len(records),flush=True)
        # Show weak structure without allowing isolated deep outliers to set display limits.
        full=[]
        for path in (BATCH/'sectors').glob(sid+'_*.json'):
            item=json.loads(path.read_text())
            if not item.get('complete'):continue
            with np.load(PROCESSED/(item['sector']['label']+'.npz')) as z:
                full.append((z['time'],z['flux'],z['search_flux']))
        t,y,h=[np.concatenate([a[k] for a in full]) for k in range(3)]
        phase=(t-center+period/2)%period-period/2
        fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
        for ax,values,title in zip(axes[:2],[y,h],['Prepared flux before harmonic removal','Harmonic residual']):
            near=np.abs(phase)<3*width;v=values[near]*1e6
            ax.plot(phase[near],v,'.',ms=1,alpha=.25)
            edges=np.linspace(-3*width,3*width,61)
            med=[np.median(values[(phase>=a)&(phase<b)])*1e6 if np.any((phase>=a)&(phase<b)) else np.nan for a,b in zip(edges[:-1],edges[1:])]
            ax.plot((edges[1:]+edges[:-1])/2,med,'C3.-')
            lo,hi=np.percentile(v,[1,99]);pad=.1*(hi-lo);ax.set(ylim=(lo-pad,hi+pad),xlabel='Offset (days)',ylabel='Flux (ppm)',title=title)
            ax.axvspan(-width/2,width/2,alpha=.08,color='C3')
        axes[2].errorbar([e['center_btjd'] for e in events],[e['amplitude_ppm'] for e in events],yerr=[e['error_ppm'] for e in events],fmt='.')
        axes[2].axhline(0,color='0.5');axes[2].set(xlabel='BTJD',ylabel='Local amplitude (ppm)',title='Original strict local fits; formal errors')
        fig.suptitle(f'TIC {tic}; display limits only, no additional data clipping')
        fig.savefig(OUT/'plots'/f'phase_zoom_tic{tic}.png',dpi=120);plt.close(fig)
    write_csv(OUT/'local_fits.csv',rows);write_csv(OUT/'combined_fits.csv',combined)


def timing_checks():
    params=json.loads((OUT/'gaia_parameters.json').read_text());rows=[]
    for r in read(OUT/'timing_targets.csv'):
        sid=r['source_id'];z,valid=sample_orbit(params[sid],'NS_BH',n=65536)
        center,width=float(r['center_btjd']),float(r['duration_days'])
        delta=(z['t0']-center+z['period']/2)%z['period']-z['period']/2
        good=z['detached']&(z['impact']<1)&(z['amplitude']>0)
        rows.append(dict(source_id=sid,tic_id=r['tic_id'],valid_draw_fraction=valid,usable_any_mass_draws=int(good.sum()),
            signed_offset_days_q025_q50_q975=np.quantile(delta[good],[.025,.5,.975]).tolist() if good.any() else [],
            absolute_offset_days_min_q025_q50_q975=np.quantile(abs(delta[good]),[0,.025,.5,.975]).tolist() if good.any() else [],
            overlap_fraction=float(np.mean(abs(delta[good])<max(.25,width))) if good.any() else None,
            contact_fraction=float(np.mean(abs(delta[good])<(width+z['duration'][good])/2)) if good.any() else None))
    dump(OUT/'gaia_timing.json',rows);print('TIMING',len(rows),flush=True)


def pixels():
    from scripts.pixels import pixel_vet as pv
    pv.PIX=OUT/'pixels';pv.PIX.mkdir(exist_ok=True)
    pv.TARGETS.update(json.loads((OUT/'pixel_targets.json').read_text()))
    events=read(OUT/'pixel_events.csv');results=[];errors=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={pool.submit(pv.inspect,e):e for e in events}
        for future in as_completed(pending):
            e=pending[future]
            try:
                r=future.result()
                with np.load(pv.PIX/(e['event_id']+'.npz')) as z:
                    f=fit_pulse(z['time'],z['aperture']*1e-6,float(e['center_btjd']),float(e['duration_days']))
                r['strict_aperture_fit']={k:v for k,v in f.items() if k not in ['baseline','half_window']} if f else None
                r['cutout_sha256']=hashlib.sha256((ROOT/r['cutout_path']).read_bytes()).hexdigest()
                results.append(r);print('PIXEL',e['tic_id'],r['strict_aperture_fit'],flush=True)
            except Exception as exc:
                errors.append(dict(event_id=e['event_id'],error=repr(exc)));print('PIXEL ERROR',errors[-1],flush=True)
    for r in results:pv.plot(r)
    dump(OUT/'pixel_results.json',results);dump(OUT/'pixel_errors.json',errors)


def singles():
    records=[]
    for e in read(OUT/'single_sensitivity_input.csv'):
        with np.load(PROCESSED/(e['label']+'.npz')) as z: data=dict(z)
        center,duration=float(e['center_btjd']),float(e['duration_days'])
        for column in ['flux','sap']:
            if column not in data or not np.isfinite(data[column]).any():continue
            for order in [2,4]:
                f=local_fit(data['time'],data[column],center,duration,order,max(1.5,2.5*duration))
                if f is None:continue
                error=max(f['formal_error_ppm'],f['hac_6h_error_ppm'])
                records.append(dict(event_id=e['event_id'],tic_id=e['tic_id'],source_id=e['source_id'],sector=e['sector'],
                    center_btjd=center,duration_days=duration,column=column,baseline_order=order,
                    conservative_error_ppm=error,conditional_snr=f['amplitude_ppm']/error,
                    **{k:v for k,v in f.items() if not isinstance(v,np.ndarray)}))
    write_csv(OUT/'single_sensitivity.csv',records)
    print('SINGLE SENSITIVITY',len(records),'fits',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['photometry','timing','pixels','singles']);args=parser.parse_args()
    OUT.mkdir(exist_ok=True);(OUT/'plots').mkdir(exist_ok=True)
    {'photometry':photometry,'timing':timing_checks,'pixels':pixels,'singles':singles}[args.stage]()

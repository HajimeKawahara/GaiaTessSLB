"""Recheck frozen pending search triggers with existing fits and pixel tools.

Run: python -m scripts.followup.check_pending_20261210 [--pixels]
All amplitudes are conditional on the selected ephemeris; no discovery claim.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scripts.common.archive import ROOT
from scripts.common.pulse_search import prepare_spoc, write_csv, fit_pulse
from scripts.followup.check_20227700 import local_fit, summarize
from scripts.search.expand_compact import sample_orbit

OUT=ROOT/'results/compact_remaining_20261210/followup_pending005'


def main():
    (OUT/'plots').mkdir(exist_ok=True)
    snapshots=json.loads((OUT/'periodic_input.json').read_text())
    params=json.loads((OUT/'gaia_parameters.json').read_text())
    rows=[];totals=[];timing=[];manifest=[]
    for item in snapshots:
        review=item['review'];sid=review['source_id'];tic=review['tic_id']
        p,c,d=[float(review[k]) for k in ['period_days','center_btjd','duration_days']]
        prediction=float(item['parent']['duration_days']);durations=list(dict.fromkeys([d,prediction]));series={}
        for checkpoint in sorted((OUT/'sector_checkpoints').glob(sid+'_*.json')):
            checkpoint_item=json.loads(checkpoint.read_text())
            if not checkpoint_item.get('complete'):continue
            sector=checkpoint_item['sector'];path=ROOT/sector['path']
            if not path.exists():
                from scripts.search.download_lcs import download
                download(sector)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest==sector['sha256']
            data,meta=prepare_spoc(sector,bin_days=sector['search_bin_days'])
            series[sector['sector']]=(data,meta)
            manifest.append(dict(path=sector['path'],sha256=digest,checkpoint=str(checkpoint.relative_to(ROOT)),
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),uri=sector['uri']))
        events=item['local_fits'];records=[]
        for start in range(0,len(events),3):
            page=events[start:start+3]
            fig,axes=plt.subplots(len(page),2,figsize=(12,3.2*len(page)),squeeze=False,layout='constrained')
            for axrow,event in zip(axes,page):
                data,meta=series[event['sector']];t=data['time'];center=event['center_btjd']
                for ax,column in zip(axrow,['flux','sap']):
                    if column not in data or not np.isfinite(data[column]).any():
                        ax.text(.5,.5,'No separate SAP product',transform=ax.transAxes,ha='center');continue
                    y=data[column]
                    for duration in durations:
                        for order in [2,4]:
                            window=max(1.5,2.5*duration)
                            f=local_fit(t,y,center,duration,order,window)
                            if f is None:continue
                            r={k:v for k,v in f.items() if not isinstance(v,np.ndarray)}
                            r.update(tic_id=tic,source_id=sid,sector=event['sector'],cycle=event['cycle'],column=column,
                                     duration_days=duration,baseline_order=order,half_window_days=window)
                            records.append(r)
                            if order==2 and duration==d:
                                ax.plot(f['time']-center,(f['flux']-f['baseline'])*1e6,'.',ms=2)
                                ax.plot(f['time']-center,f['model']*1e6,'C3-')
                                low,high=np.percentile((f['flux']-f['baseline'])*1e6,[1,99]);pad=(high-low)*.1
                                ax.set(ylim=(low-pad,high+pad),title=f'S{event["sector"]} {column}: {f["amplitude_ppm"]:.0f} +/- {f["formal_error_ppm"]:.0f} ppm (formal)',xlabel='Offset (days)',ylabel='Quadratic residual (ppm)')
            fig.suptitle(f'TIC {tic}; selected ephemeris; display clipping only')
            fig.savefig(OUT/'plots'/f'local_tic{tic}_{start//3+1:02d}.png',dpi=130);plt.close(fig)
        assert len({(r['sector'],r['cycle'],r['column'],r['duration_days'],r['baseline_order']) for r in records})==len(records)
        rows.extend(records)
        for column in ['flux','sap']:
            for duration in durations:
                for order in [2,4]:
                    chosen=[r for r in records if r['column']==column and r['duration_days']==duration and r['baseline_order']==order]
                    if not chosen:continue
                    totals.append(dict(tic_id=tic,column=column,duration_days=duration,baseline_order=order,
                                       error_model='formal white noise',**summarize(chosen,'formal_error_ppm')))
        z,fraction=sample_orbit(params[sid],'NS_BH',n=65536)
        delta=(z['t0']-c+.5*z['period'])%z['period']-.5*z['period']
        masks={'original_NS_mass_hypothesis':z['usable'],'transiting_detached_any_mass':z['detached']&(z['impact']<1)&(z['amplitude']>0)}
        result=dict(tic_id=tic,source_id=sid,draws_requested=65536,valid_draw_fraction=fraction,
                    solution_type=params[sid]['solution_type'],selected_center_btjd=c,selected_duration_days=d,masks={})
        for name,m in masks.items():
            result['masks'][name]=dict(draws=int(m.sum()),
                signed_offset_days=np.percentile(delta[m],[2.5,16,50,84,97.5]).tolist() if m.any() else [],
                absolute_offset_days=np.percentile(abs(delta[m]),[0,2.5,50,97.5,100]).tolist() if m.any() else [],
                conditional_timing_overlap=float(np.mean(abs(delta[m])<max(.25,d))) if m.any() else None)
        timing.append(result)
    write_csv(OUT/'local_fits.csv',rows);write_csv(OUT/'combined_fits.csv',totals)
    write_csv(OUT/'input_manifest.csv',manifest)
    (OUT/'gaia_timing_resampled.json').write_text(json.dumps(timing,indent=2)+'\n')
    print(json.dumps(totals,indent=2))


def pixel_checks():
    from scripts.pixels import pixel_vet as pv
    pv.PIX=OUT/'pixels';pv.PIX.mkdir(exist_ok=True)
    # Freeze target positions for the four single-event controls as well.
    targets=json.loads((OUT/'pixel_targets.json').read_text());pv.TARGETS.update(targets)
    events=json.loads((OUT/'pixel_events.json').read_text());results=[]
    for event in events:
        r=pv.inspect(event);r['kind']=event['kind'];pv.plot(r)
        with np.load(pv.PIX/(event['event_id']+'.npz')) as z:
            fitted=fit_pulse(z['time'],z['aperture']*1e-6,float(event['center_btjd']),float(event['duration_days']))
        r['strict_aperture_fit']={k:v for k,v in fitted.items() if k not in ['baseline','half_window']} if fitted else None
        r['cutout_sha256']=hashlib.sha256((ROOT/r['cutout_path']).read_bytes()).hexdigest()
        results.append(r)
    write_csv(OUT/'pixel_summary.csv',results)
    (OUT/'pixel_results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    import sys
    main()
    if '--pixels' in sys.argv:pixel_checks()

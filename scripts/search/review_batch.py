"""Create compact review sheets for every new score >= 6 trigger."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.pulse_search import PROCESSED,fit_pulse,template,write_csv,BIN
from scripts.search.finish_sample import OUT


def event_id(e):return f"{e['label']}_t{float(e['center_btjd']):.6f}_d{float(e['duration_days']):.6f}"


def main():
    parser=argparse.ArgumentParser();parser.add_argument('round');parser.add_argument('--pending-only',action='store_true');args=parser.parse_args()
    decisions=OUT/'vetting_decisions.csv'
    reviewed={r['event_id'] for r in csv.DictReader(decisions.open())} if decisions.exists() else set()
    if args.pending_only:
        events=[r for r in csv.DictReader((OUT/f'review_round{args.round}.csv').open()) if r['event_id'] not in reviewed]
        for e in events:
            for key in ['center_btjd','duration_days','score','amplitude_ppm','search_bin_days','orbit_overlap_given_usable_geometry']:e[key]=float(e[key])
    else:
        targets={r['source_id']:r for r in csv.DictReader((OUT/'targets.csv').open())}
        events=[];metadata={}
        for path in (OUT/'sectors').glob('*.json'):
            result=json.loads(path.read_text())
            if not result.get('complete'):continue
            meta=result['sector'];metadata[meta['label']]=meta
            for e in result['events']:
                if e['score']<6 or event_id(e) in reviewed:continue
                r={**e,'event_id':event_id(e)};target=targets[e['source_id']]
                r.update(expected_amplitude_ppm=target['pulse_ppm'],expected_duration_days=target['duration_days'],
                    orbit_overlap_given_usable_geometry=e['orbit_overlap_fraction']/float(target['transit_positive_fraction']),
                    search_bin_days=meta.get('search_bin_days',BIN),provenance=meta['provenance'])
                events.append(r)
        events.sort(key=lambda e:(int(e['tic_id']),int(e['sector']),e['center_btjd']))
        for i,e in enumerate(events):e['review_index']=i
        write_csv(OUT/f'review_round{args.round}.csv',events)
    for start in range(0,len(events),5):
        group=events[start:start+5]
        fig,axes=plt.subplots(len(group),3,figsize=(15,2.5*len(group)),squeeze=False,layout='constrained')
        for j,e in enumerate(group):
            with np.load(PROCESSED/f"{e['label']}.npz") as d:time=d['time'];flux=d['search_flux'] if 'search_flux' in d else d['flux']
            center=e['center_btjd'];duration=e['duration_days'];fit=fit_pulse(time,flux,center,duration,bin_days=float(e['search_bin_days']))
            axes[j,0].plot(time,flux*1e3,'.',ms=1.5,color='0.25');axes[j,0].axvline(center,color='C3',lw=.7)
            axes[j,0].set(title=f"[{e['review_index']}] TIC {e['tic_id']} / S{e['sector']} / {e['provenance']}",ylabel='Relative flux (ppt)',xlabel='BTJD')
            w=fit['half_window'];mask=abs(time-center)<w;t=time[mask]-center;y=flux[mask]
            B=np.column_stack([np.ones(len(t)),t/w,(t/w)**2]);base=B@fit['baseline']
            axes[j,1].plot(t,y*1e6,'.',ms=2);axes[j,1].plot(t,base*1e6,color='C1',lw=1)
            axes[j,1].set(title=f"t={center:.4f}; score={e['score']:.1f}; D={duration:.3f} d",ylabel='Flux / baseline (ppm)',xlabel='Offset (days)')
            axes[j,2].plot(t,(y-base)*1e6,'.',ms=2)
            grid=np.linspace(-w,w,700)
            axes[j,2].plot(grid,e['amplitude_ppm']*template(grid,0,duration),color='C3',lw=1)
            axes[j,2].set(title=f"A={e['amplitude_ppm']:.0f}, model~{float(e['expected_amplitude_ppm']):.0f} ppm; phase={e['orbit_overlap_given_usable_geometry']:.3f}",ylabel='Residual (ppm)',xlabel='Offset (days)')
        prefix='review_pending_round' if args.pending_only else 'review_round'
        path=OUT/'plots'/f'{prefix}{args.round}_{start//5+1:03d}.png';fig.savefig(path,dpi=110);plt.close(fig)
    print('New triggers',len(events),'targets',len(set(e['source_id'] for e in events)),'review sheets',(len(events)+4)//5)
    for e in events:print(e['review_index'],e['tic_id'],e['sector'],round(e['center_btjd'],4),round(e['score'],1),round(e['amplitude_ppm']),round(e['orbit_overlap_given_usable_geometry'],3))

if __name__=='__main__':main()

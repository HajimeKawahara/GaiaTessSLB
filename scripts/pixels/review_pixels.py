"""Summarize pixel checks and orbital timing for manually selected triggers."""
import argparse
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT
from scripts.search.finish_sample import OUT
from scripts.common.pulse_search import template,write_csv


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--round",type=int)
    round_number=parser.parse_args().round
    suffix=f"_round{round_number}" if round_number is not None else ""
    events=[]
    for event in csv.DictReader((OUT/'vetting_decisions.csv').open()):
        if round_number is not None and int(event['review_round'])!=round_number:continue
        path=OUT/'pixels'/(event['event_id']+'.json')
        if not path.exists():continue
        pixel=json.loads(path.read_text())
        if not pixel.get('complete'):continue
        with np.load(ROOT/'data/orbit_samples'/(event['source_id']+'.npz')) as sample:
            good=sample['usable'];p=sample['period'][good]
            phase=abs((float(event['center_btjd'])-sample['t0'][good]+p/2)%p-p/2)
            event.update(usable_orbit_draws=int(good.sum()),phase_distance_p01_days=float(np.quantile(phase,.01)),
                phase_distance_median_days=float(np.median(phase)),phase_distance_min_days=float(phase.min()))
        with np.load(OUT/'pixels'/(event['event_id']+'.npz')) as z:
            yy,xx=np.indices(z['early'].shape);locations=[]
            for name in ['early','late']:
                w=np.maximum(np.nan_to_num(z[name]),0);w[w<np.max(w)*.25]=0
                locations.append([float((w*xx).sum()/w.sum()),float((w*yy).sum()/w.sum())])
            event['early_late_positive_centroid_shift_pixels']=float(np.linalg.norm(np.array(locations[1])-locations[0]))
        event.update({k:pixel[k] for k in ['difference_offset_pixels','positive_difference_in_target_aperture','independent_aperture_amplitude_ppm']})
        events.append(event)
    write_csv(OUT/f'isolated_signal_diagnostics{suffix}.csv',events)
    for first in range(0,len(events),5):
        part=events[first:first+5]
        fig,axes=plt.subplots(len(part),3,figsize=(13,2.8*len(part)),squeeze=False,layout='constrained')
        for e,axs in zip(part,axes):
            with np.load(OUT/'pixels'/(e['event_id']+'.npz')) as z:d=dict(z)
            for ax,name in zip(axs[:2],['median_image','delta']):
                a=d[name]
                if name=='median_image':ax.imshow(np.log10(np.maximum(a-np.nanmin(a)+1,1)),origin='lower',cmap='viridis')
                else:
                    limit=max(1,np.nanpercentile(abs(a),98));ax.imshow(a,origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit)
                ax.plot(*d['target'],'wx',ms=8,mew=2)
            axs[0].set_title(f"R{e['review_round']}/{e['review_index']}: TIC {e['tic_id']}, S{e['sector']}",fontsize=9)
            axs[1].set_title(f"Difference; offset={e['difference_offset_pixels']}",fontsize=8)
            dt=d['time']-d['center'];axs[2].plot(dt,d['aperture'],'.',ms=2)
            axs[2].plot(dt,d['amplitude']*template(dt,0,float(d['duration'])),color='C3')
            axs[2].set(xlabel='Offset (days)',ylabel='Independent aperture (ppm)')
            axs[2].set_title(f"BTJD {float(e['center_btjd']):.4f}; phase distance p01={e['phase_distance_p01_days']:.2f} d",fontsize=8)
        fig.savefig(OUT/'plots'/f'pixel_review{suffix}_{first//5+1:02d}.png',dpi=120);plt.close(fig)
    print('Reviewed-image diagnostics:',len(events))

if __name__=='__main__':main()

"""Plot repeated-brightening triggers and their cycle contributions for review."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.search.search_compact import OUT
from scripts.common.pulse_search import PROCESSED, write_csv
from scripts.search.expand_compact import SAMPLES


def main():
    targets={r['source_id']:r for r in csv.DictReader((OUT/'targets.csv').open())}
    rows=[]
    for result in sorted((OUT/'targets').glob('*.json')):
        target=json.loads(result.read_text());fit=target.get('periodic_result')
        if not fit or fit['formal_depth_snr']<6:continue
        sid=target['source_id'];row=targets[sid]
        series=[]
        for file in (OUT/'sectors').glob(sid+'_*.json'):
            item=json.loads(file.read_text())
            if not item.get('complete'):continue
            with np.load(PROCESSED/(item['sector']['label']+'.npz')) as data:
                series.append((data['time'],data['flux'],data['search_flux'],np.full(len(data['time']),int(item['sector']['sector']))))
        if not series:continue
        time,raw,flux,sector=[np.concatenate([x[k] for x in series]) for k in range(4)]
        p=fit['period_days'];center=fit['center_btjd'];d=fit['duration_days']
        phase=(time-center+p/2)%p-p/2
        cycle=np.round((time-center)/p).astype(int)
        cycle_rows=[]
        for c in np.unique(cycle[abs(phase)<d/2]):
            window=(cycle==c)&(abs(phase)<2*d)
            inside=window&(abs(phase)<d/2);outside=window&(abs(phase)>d)
            if inside.sum()<2 or outside.sum()<4:continue
            amplitude=float(np.mean(flux[inside])-np.median(flux[outside]))*1e6
            cycle_rows.append({'source_id':sid,'cycle':int(c),'center_btjd':center+c*p,
                               'in_points':int(inside.sum()),'baseline_points':int(outside.sum()),'amplitude_ppm':amplitude})
        fig,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
        fig.suptitle(f"TIC {fit['tic_id']} / {row['lens_hypothesis']} / P={p:.7f} d / formal SNR={fit['formal_depth_snr']:.1f} (uncalibrated)")
        for ax,y,title in [(axes[0,0],raw,'Raw phase fold'),(axes[0,1],flux,'Harmonic residual fold')]:
            stride=max(1,len(time)//20000);ax.plot(phase[::stride]/p,y[::stride]*1e3,'.',ms=1,alpha=.35)
            ax.set(xlabel='Orbital phase relative to fitted brightening',ylabel='Flux (ppt)',title=title)
        close=abs(phase)<3*d
        axes[0,2].scatter(phase[close],flux[close]*1e6,c=sector[close],s=2,cmap='viridis',alpha=.35)
        bins=np.linspace(-3*d,3*d,61)
        middle=(bins[1:]+bins[:-1])/2
        med=[np.median(flux[(phase>=a)&(phase<b)])*1e6 if np.any((phase>=a)&(phase<b)) else np.nan for a,b in zip(bins[:-1],bins[1:])]
        axes[0,2].plot(middle,med,'o-',ms=3,color='C3')
        axes[0,2].axvspan(-d/2,d/2,color='C3',alpha=.08)
        axes[0,2].set(xlabel='Offset (days)',ylabel='Residual (ppm)',title='Event fold; median bins')
        if cycle_rows:
            axes[1,0].plot([c['center_btjd'] for c in cycle_rows],[c['amplitude_ppm'] for c in cycle_rows],'.')
            axes[1,0].axhline(0,color='0.5',lw=.8)
        axes[1,0].set(xlabel='BTJD',ylabel='Per-cycle excess (ppm)',title='Independent cycles with local baseline')
        with np.load(SAMPLES/(row['orbit_key']+'.npz')) as z:
            good=z['usable'];epoch=z['t0']+np.round((center-z['t0'])/z['period'])*z['period'];pred=(epoch-center+p/2)%p-p/2
            axes[1,1].hist(pred[good]/p,bins=50,color='C0')
        axes[1,1].axvline(0,color='C3');axes[1,1].set(xlabel='Predicted conjunction phase',ylabel='Usable covariance draws',title='Gaia foreground timing')
        stride=max(1,len(time)//20000)
        axes[1,2].plot(time[::stride],flux[::stride]*1e3,'.',ms=1)
        axes[1,2].set(xlabel='BTJD',ylabel='Residual (ppt)',title='Full searched time series')
        path=OUT/'plots'/f'periodic_tic{fit["tic_id"]}_{sid}.png'
        fig.savefig(path,dpi=115);plt.close(fig)
        write_csv(OUT/'targets'/f'{sid}_cycle_amplitudes.csv',cycle_rows)
        rows.append({**fit,'lens_hypothesis':row['lens_hypothesis'],'gaia_period_days':row['period_days'],
                     'conditional_orbit_overlap':fit['orbit_overlap_fraction']/float(row['transit_positive_fraction']),
                     'cycles_with_local_baseline':len(cycle_rows),'plot':str(path.relative_to(OUT))})
    write_csv(OUT/'periodic_review.csv',rows)
    print('Periodic review plots:',len(rows))


if __name__=='__main__':main()

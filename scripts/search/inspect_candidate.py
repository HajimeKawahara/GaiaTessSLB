"""Native-cadence and ephemeris diagnostics for the four coherent pulses."""
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT
from scripts.search.finish_sample import OUT
from scripts.common.pulse_search import prepare_spoc,fit_pulse,write_csv

SID='5213080743808714112'

def main():
    events=[r for r in csv.DictReader((OUT/'review_round1.csv').open()) if int(r['review_index']) in [32,34,36,46]]
    centers=np.array([float(r['center_btjd']) for r in events]);epochs=np.rint((centers-centers[0])/79.6).astype(int)
    period,epoch=np.polyfit(epochs,centers,1)
    output=OUT/'candidate_272090787';output.mkdir(exist_ok=True)
    fig,axes=plt.subplots(4,2,figsize=(12,11),layout='constrained');profiles=[]
    for e,axs,n in zip(events,axes,epochs):
        row=json.loads((OUT/'sectors'/f'{SID}_s{int(e["sector"]):04d}.json').read_text())['sector']
        data,meta=prepare_spoc(row,bin_days=1/1440)
        center=float(e['center_btjd']);sel=abs(data['time']-center)<1.2
        t=data['time'][sel];x=t-center
        for name,color in [('flux','C0'),('sap','C1')]:
            if name not in data:continue
            y=data[name][sel];valid=np.isfinite(y);off=valid&(abs(x)>.3)
            if off.sum()<20:continue
            b=np.polyval(np.polyfit(x[off],y[off],2),x);z=(y-b)*1e6
            for ax,width in zip(axs,[1.2,.35]):
                ax.plot(x,z,'.',ms=1.6,alpha=.45,color=color,label=name)
                ax.set(xlim=(-width,width),xlabel='Time from trigger (days)',ylabel='Flux residual (ppm)')
            if name=='flux':
                profiles.extend(dict(sector=e['sector'],cycle=int(n),btjd=float(tt),phase_days=float(tt-epoch-n*period),residual_ppm=float(yy)) for tt,yy in zip(t[valid],z[valid]))
        axs[0].set_title(f'TIC 272090787 / sector {e["sector"]} / cycle {n}');axs[0].legend()
        axs[1].set_title(f'BTJD {center:.6f}; {meta["flux_column"]}')
    fig.savefig(output/'native_pulses.png',dpi=120);plt.close(fig)
    write_csv(output/'native_profiles.csv',profiles)
    forced=[];forced_profiles=[]
    for path in sorted((OUT/'sectors').glob(SID+'_s*.json')):
        item=json.loads(path.read_text())
        if not item.get('complete'):continue
        row=item['sector'];data,_=prepare_spoc(row,bin_days=1/144)
        t=data['time']
        for n in range(int(np.floor((t.min()-epoch)/period)),int(np.ceil((t.max()-epoch)/period))+1):
            c=epoch+n*period
            if c<t.min() or c>t.max():continue
            f=fit_pulse(t,data['flux'],c,.2296896746,bin_days=1/144)
            forced.append({**dict(sector=row['sector'],provenance=row['provenance'],cycle=n,center_btjd=c,fit_available=f is not None),**(f or {})})
            if f:
                sel=abs(t-c)<.7;x=t[sel]-c;w=f['half_window']
                baseline=np.column_stack([np.ones(len(x)),x/w,(x/w)**2])@f['baseline']
                forced_profiles.extend(dict(sector=row['sector'],cycle=n,phase_days=float(xx),residual_ppm=float(yy)) for xx,yy in zip(x,(data['flux'][sel]-baseline)*1e6))
    write_csv(output/'forced_pulses.csv',forced)
    write_csv(output/'forced_profiles.csv',forced_profiles)
    available=[r for r in forced if r['fit_available']]
    fig,axes=plt.subplots((len(available)+1)//2,2,figsize=(11,2.1*((len(available)+1)//2)),squeeze=False,layout='constrained')
    for r,ax in zip(available,axes.flat):
        points=[p for p in forced_profiles if p['sector']==r['sector'] and p['cycle']==r['cycle']]
        ax.plot([p['phase_days'] for p in points],[p['residual_ppm'] for p in points],'.',ms=3)
        ax.axhline(0,color='0.6',lw=.6);ax.set(xlim=(-.6,.6),ylim=(-1500,3000),xlabel='Offset from predicted pulse (days)',ylabel='Residual (ppm)',title=f"S{r['sector']}, cycle {r['cycle']}: {r['amplitude_ppm']:.0f} ppm, local S/N {r['local_snr']:.1f}")
    for ax in list(axes.flat)[len(available):]:ax.set_visible(False)
    fig.suptitle('TIC 272090787: forced checks at the ephemeris from four blind triggers')
    fig.savefig(output/'all_predicted_pulses.png',dpi=130);plt.close(fig)
    x=np.array([p['phase_days'] for p in forced_profiles]);y=np.array([p['residual_ppm'] for p in forced_profiles])
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.plot(x,y,'.',ms=2,alpha=.2,label='10-minute points')
    bins=np.arange(-.6,.601,.02);xc=[];ym=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=(x>=lo)&(x<hi)
        if m.sum():xc.append((lo+hi)/2);ym.append(np.median(y[m]))
    ax.plot(xc,ym,'o-',ms=3,label='0.02-day bin medians');ax.axhline(0,color='0.6',lw=.6)
    ax.set(xlim=(-.6,.6),ylim=(-1500,3000),xlabel='Phase offset (days)',ylabel='Flux residual (ppm)',title=f'TIC 272090787: P = {period:.6f} days');ax.legend()
    fig.savefig(output/'folded_pulse.png',dpi=150);plt.close(fig)
    result=dict(source_id=SID,tic_id='272090787',trigger_based_period_days=float(period),trigger_based_epoch_btjd=float(epoch),cycles=epochs.tolist(),trigger_residual_minutes=((centers-epoch-epochs*period)*1440).tolist(),note='Linear ephemeris from search-grid centers, not a physical fit or calibrated period uncertainty. Candidate requires independent vetting; no WD mass is inferred from this diagnostic.')
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result));print('Covered predicted pulses:',len(forced))

if __name__=='__main__':main()

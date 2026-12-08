"""Targeted secondary-occultation checks for TIC 272090787.

Photometric period/epoch are fixed to the four blind primary pulses. Positive
fitted depth means dimming. Formal errors and off-phase empirical scatter are
separate diagnostics, not a calibrated global false-alarm probability.
"""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT
from scripts.common.pulse_search import prepare_spoc,robust_sigma,write_csv

BASE=ROOT/'results/full_sample'
OUT=BASE/'candidate_272090787/secondary'
SID='5213080743808714112'
BIN=1/144
DURATION=.2296896746


def box(time,center,duration,exposure):
    return np.clip(np.minimum(time+exposure/2,center+duration/2)-np.maximum(time-exposure/2,center-duration/2),0,exposure)/exposure


def fit(time,flux,center,duration,exposure,window=1.5,order=2,coverage=True):
    m=(abs(time-center)<window)&np.isfinite(flux)
    t=time[m];y=flux[m]*1e6;x=(t-center)/window
    h=box(t,center,duration,exposure);inside=h>0
    if len(t)<30 or (h>.5).sum()<4:return None
    if coverage:
        if t.min()>center-duration/2-.5 or t.max()<center+duration/2+.5:return None
        if (h>.5).sum()<.7*duration/exposure:return None
        near=t[abs(t-center)<duration/2+exposure]
        if len(near)<4 or np.diff(near).max()>max(.04,2.5*exposure):return None
    B=np.column_stack([x**n for n in range(order+1)])
    keep=np.ones(len(t),bool)
    for _ in range(4):
        X=np.column_stack([B,-h]);coef=np.linalg.lstsq(X[keep],y[keep],rcond=None)[0]
        residual=y-X@coef;sigma=robust_sigma(residual[keep&~inside])
        new=inside|(abs(residual)<5*sigma)
        if np.array_equal(new,keep):break
        if (new&~inside).sum()<20:return None
        keep=new
    X=np.column_stack([B,-h]);coef=np.linalg.lstsq(X[keep],y[keep],rcond=None)[0]
    residual=y-X@coef;sigma=robust_sigma(residual[keep&~inside])
    if not np.isfinite(sigma) or sigma<=0:return None
    covariance=np.linalg.inv(X[keep].T@X[keep])*sigma**2
    error=float(np.sqrt(covariance[-1,-1]))
    return dict(depth_ppm=float(coef[-1]),error_ppm=error,formal_snr=float(coef[-1]/error),inside_bins=int((h>.5).sum()),
                baseline=coef[:-1].tolist(),half_window=window,noise_ppm=sigma,time=t,residual_ppm=y-B@coef[:-1])


def compact(f):return {k:v for k,v in f.items() if k not in ['time','residual_ppm','baseline']}


def combine(rows):
    if not rows:return dict(depth_ppm=None,error_ppm=None,formal_snr=None,epochs=0)
    w=np.array([1/r['error_ppm']**2 for r in rows]);d=np.array([r['depth_ppm'] for r in rows]);depth=float(w@d/w.sum());error=float(1/np.sqrt(w.sum()))
    return dict(depth_ppm=depth,error_ppm=error,formal_snr=depth/error,epochs=len({r['cycle'] for r in rows}),
                sectors=' '.join(str(r['sector']) for r in rows),chi2=float(np.sum(w*(d-depth)**2)),dof=len(rows)-1,
                max_epoch_weight_fraction=float(w.max()/w.sum()))


def load():
    s=json.loads((BASE/'candidate_272090787/summary.json').read_text());p=s['trigger_based_period_days'];ep=s['trigger_based_epoch_btjd'];data=[]
    for path in sorted((BASE/'sectors').glob(SID+'_s*.json')):
        item=json.loads(path.read_text());r=item['sector'];d,m=prepare_spoc(r,bin_days=BIN)
        n=int(round((np.median(d['time'])-ep)/p-.5));center=ep+(n+.5)*p
        if min(abs(d['time']-center))<13:
            data.append(dict(sector=int(r['sector']),provenance=r['provenance'],cycle=n,center=center,data=d,
                             exposure=max(BIN,float(m['cadence_days'])),crowdsap=m.get('crowdsap')))
    return p,ep,data


def evaluate(data,offset,duration=DURATION,column='flux',only_spoc=False,window=1.5,order=2):
    rows=[]
    for r in data:
        if only_spoc and r['provenance'] not in ['SPOC','TESS-SPOC']:continue
        d=r['data'];y=d.get(column)
        if y is None or not np.isfinite(y).any():continue
        f=fit(d['time'],y,r['center']+offset,duration,r['exposure'],window,order)
        if f:rows.append(dict(sector=r['sector'],cycle=r['cycle'],provenance=r['provenance'],center_btjd=r['center']+offset,
                              duration_days=duration,column=column,**compact(f)))
    return rows


def orbit_prior(p):
    with np.load(ROOT/'data/orbit_samples'/f'{SID}.npz') as z:
        a=z['branch']==0;b=z['branch']==1
        assert np.allclose(z['period'][a],z['period'][b])
        q=((z['t0'][b]-z['t0'][a])%z['period'][a])/z['period'][a]
        good=z['usable'][a]|z['usable'][b]
        offsets=np.r_[q[good]-.5,.5-q[good]]*p
    row=next(r for r in csv.DictReader((ROOT/'data/raw/full_main_assembled.csv').open()) if r['source_id']==SID)
    e=float(row['eccentricity']);omega=np.deg2rad(float(row['arg_periastron']))
    f=np.pi/2+np.array([0,np.pi])-omega
    E=2*np.arctan2(np.sqrt(1-e)*np.sin(f/2),np.sqrt(1+e)*np.cos(f/2));M=E-e*np.sin(E)
    q0=((M[1]-M[0])%(2*np.pi))/(2*np.pi)
    return dict(nominal_phases=[float(q0),float(1-q0)],offset_quantiles_days={str(q):float(np.quantile(offsets,q)) for q in [.0015,.025,.16,.5,.84,.975,.9985]},
                note='Equal conjunction branches; relative separation from finite Gaia Gaussian covariance samples, anchored to the observed photometric primary ephemeris. No joint refit of Gaia and TESS.')


def profiles(data,offset):
    rows=[];available=[]
    for r in data:
        d=r['data'];c=r['center']+offset
        f=fit(d['time'],d['flux'],c,DURATION,r['exposure'])
        if not f:continue
        available.append((r,f));x=f['time']-c
        for t,y in zip(x,f['residual_ppm']):rows.append(dict(sector=r['sector'],cycle=r['cycle'],provenance=r['provenance'],phase_days=float(t),residual_ppm=float(y),weight=1/f['noise_ppm']**2))
    fig,axes=plt.subplots(len(available),2,figsize=(11,2.2*len(available)),squeeze=False,layout='constrained')
    for (r,f),axs in zip(available,axes):
        for name,color in [('flux','C0'),('sap','C1')]:
            d=r['data'];g=fit(d['time'],d.get(name,np.full(len(d['time']),np.nan)),r['center']+offset,DURATION,r['exposure'])
            if not g:continue
            for ax,width in zip(axs,[1.5,.5]):ax.plot(g['time']-r['center']-offset,g['residual_ppm'],'.',ms=2.5,alpha=.55,color=color,label=name);ax.set(xlim=(-width,width))
        for ax in axs:
            xx=np.linspace(-1.5,1.5,1200);ax.plot(xx,-f['depth_ppm']*box(xx,0,DURATION,r['exposure']),color='C3',lw=1)
            ax.axhline(0,color='.6',lw=.6);ax.set(xlabel='Time from predicted occultation (days)',ylabel='Residual (ppm)')
        axs[0].set_title(f"S{r['sector']} / {r['provenance']} / cycle {r['cycle']}: {f['depth_ppm']:.0f} +/- {f['error_ppm']:.0f} ppm");axs[0].legend(fontsize=8)
    fig.suptitle(f'TIC 272090787: opposite conjunction, offset {offset:+.4f} days from phase 0.5')
    fig.savefig(OUT/'secondary_epochs.png',dpi=130);plt.close(fig)
    write_csv(OUT/'secondary_profiles.csv',rows)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,selection,title in [(axes[0],rows,'All supplied products'),(axes[1],[r for r in rows if r['provenance'] in ['SPOC','TESS-SPOC']],'SPOC / TESS-SPOC only')]:
        x=np.array([r['phase_days'] for r in selection]);y=np.array([r['residual_ppm'] for r in selection]);w=np.array([r['weight'] for r in selection])
        ax.plot(x,y,'.',ms=2,alpha=.1)
        for lo in np.arange(-.6,.6,.04):
            m=(x>=lo)&(x<lo+.04)
            if m.any():ax.errorbar(lo+.02,np.sum(w[m]*y[m])/w[m].sum(),yerr=1/np.sqrt(w[m].sum()),fmt='o',ms=4,color='C3')
        ax.axhline(0,color='.4',lw=.6);ax.axvspan(-DURATION/2,DURATION/2,color='.5',alpha=.12)
        ax.set(xlim=(-.6,.6),ylim=(-1500,1500),xlabel='Time from predicted occultation (days)',ylabel='Residual (ppm)',title=title)
    fig.savefig(OUT/'secondary_folded.png',dpi=160);plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    p,ep,data=load();prior=orbit_prior(p);scan=[]
    for duration in [.12,DURATION,.35,.5]:
        for offset in np.arange(-2.,2.00001,1/144):
            for kind,col,subset in [('all','flux',False),('spoc','flux',True),('sap','sap',True)]:
                z=combine(evaluate(data,float(offset),duration,col,subset))
                scan.append(dict(kind=kind,offset_days=float(offset),phase=.5+float(offset)/p,duration_days=duration,**z))
        print('SCANNED duration',duration,flush=True)
    write_csv(OUT/'secondary_scan.csv',scan)
    best={kind:max([r for r in scan if r['kind']==kind and r['epochs']>=4 and r['duration_days']==DURATION],key=lambda r:r['formal_snr']) for kind in ['all','spoc','sap']}
    offset=best['spoc']['offset_days']
    evaluations=[]
    for label,delta in [('half_period',0.),('best_spoc_offset',offset)]+[(f'gaia_branch_{i}',(q-.5)*p) for i,q in enumerate(prior['nominal_phases'])]:
        for kind,col,subset in [('all','flux',False),('spoc','flux',True),('sap','sap',True)]:
            rows=evaluate(data,delta,DURATION,col,subset)
            evaluations.append(dict(label=label,kind=kind,offset_days=delta,**combine(rows)))
            if label=='best_spoc_offset' and kind=='all':write_csv(OUT/'secondary_epoch_fits.csv',rows)
    controls=[]
    for delta in np.r_[np.arange(-10.,-2.9,.1),np.arange(3.,10.01,.1)]:
        for kind,col,subset in [('all','flux',False),('spoc','flux',True),('sap','sap',True)]:
            controls.append(dict(kind=kind,offset_days=float(delta),**combine(evaluate(data,float(delta),DURATION,col,subset))))
    write_csv(OUT/'secondary_controls.csv',controls)
    calibration={kind:dict(valid_controls=sum(r['kind']==kind and r['epochs']>=4 for r in controls),
        robust_snr_scale=max(1.,robust_sigma([r['formal_snr'] for r in controls if r['kind']==kind and r['epochs']>=4])),
        note='Off-phase scatter at +/-3 to 10 days; not a global false-alarm calculation.') for kind in best}
    checks=[]
    for window in [1.,1.5,2.5]:
        for order in [1,2]:checks.append(dict(window_days=window,baseline_order=order,**combine(evaluate(data,offset,DURATION,'flux',True,window,order))))
    spoc=evaluate(data,offset,DURATION,'flux',True)
    jackknife=[dict(omitted_sector=r['sector'],**combine([x for x in spoc if x['sector']!=r['sector']])) for r in spoc]
    profiles(data,offset)
    fig,axes=plt.subplots(2,1,figsize=(10,7),layout='constrained')
    for kind,color in [('all','C0'),('spoc','C1'),('sap','C2')]:
        rows=[r for r in scan if r['kind']==kind and r['duration_days']==DURATION and r['epochs']>=4]
        axes[0].plot([r['offset_days'] for r in rows],[r['depth_ppm'] for r in rows],color=color,label=kind)
        axes[1].plot([r['offset_days'] for r in rows],[r['formal_snr']/calibration[kind]['robust_snr_scale'] for r in rows],color=color,label=kind)
    for ax in axes:
        ax.axvspan(prior['offset_quantiles_days']['0.025'],prior['offset_quantiles_days']['0.975'],alpha=.1,color='.5',label='Gaia relative phase 95% draws')
        ax.axvline(0,color='.4',lw=.6);ax.axhline(0,color='.4',lw=.6);ax.set(xlabel='Offset from phase 0.5 (days)');ax.legend(fontsize=8)
    axes[0].set(ylabel='Occultation depth (ppm)',title='TIC 272090787: fixed 5.5-hour occultation scan')
    axes[1].set(ylabel='S/N divided by off-phase scatter')
    fig.savefig(OUT/'secondary_scan.png',dpi=150);plt.close(fig)
    result=dict(period_days=p,primary_epoch_btjd=ep,nominal_duration_days=DURATION,gaia_relative_phase=prior,
                best_fixed_duration=best,selected_offset_days=offset,evaluations=evaluations,off_phase_calibration=calibration,
                baseline_checks=checks,leave_one_epoch_out=jackknife,
                limitations=['Fixed photometric ephemeris; period uncertainty not propagated.','Phase and duration trials are exploratory.','Formal white-noise errors; empirical off-phase scatter does not calibrate global significance.','Upstream pipeline attenuation and unresolved blends are not calibrated.'])
    (OUT/'secondary_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

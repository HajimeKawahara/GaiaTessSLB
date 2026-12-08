"""Inspect ambiguous isolated triggers at native cadence and other nominal cycles."""
import csv, json
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT
from scripts.common.pulse_search import PROCESSED,fit_pulse,write_csv
OUT=ROOT/'results/compact_pilot_20261207'
targets={r['source_id']:r for r in csv.DictReader((OUT/'targets.csv').open())}
for ev in csv.DictReader((OUT/'vetting_decisions.csv').open()):
    if ev['review_round']!='2' or int(ev['review_index']) not in [46,48,49]:continue
    key=ev['event_id'];meta=json.loads((OUT/'pixels'/(key+'.json')).read_text())
    center=float(ev['center_btjd']);duration=float(ev['duration_days']);period=float(targets[ev['source_id']]['period_days'])
    x0,y0=meta['target_pixel']
    with fits.open(ROOT/meta['cutout_path']) as h:
        d=h[1].data;good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&(abs(d['TIME']-center)<1.5)
        t=d['TIME'][good].astype(float);pixels=d['FLUX'][good].astype(float)
    yy,xx=np.indices(pixels.shape[1:]);r=np.hypot(xx-x0,yy-y0)
    finite=np.all(np.isfinite(pixels),axis=0);outer=(r>3)&finite;ap=(r<1.6)&finite
    bg=np.median(pixels[:,outer],axis=1);y=pixels-bg[:,None,None]
    B=np.column_stack([np.ones(len(t)),t-center,(t-center)**2]);outside=abs(t-center)>.8*duration
    coef=np.linalg.lstsq(B[outside],y[outside][:,finite],rcond=None)[0]
    residual=np.full_like(y,np.nan);residual[:,finite]=y[:,finite]-B@coef
    norm=np.median(y[:,ap].sum(axis=1));aperture=residual[:,ap].sum(axis=1)/norm*1e6
    bins=np.linspace(-duration,duration,7);imgs=[]
    for a,b in zip(bins[:-1],bins[1:]):
        sel=(t-center>=a)&(t-center<b);imgs.append(np.nanmean(residual[sel],axis=0) if sel.any() else np.full((9,9),np.nan))
    lim=max(1,np.nanpercentile(np.abs(imgs),97))
    repeats=[]
    for file in sorted((OUT/'sectors').glob(ev['source_id']+'_*.json')):
        s=json.loads(file.read_text())
        if not s.get('complete'):continue
        sec=s['sector']
        with np.load(PROCESSED/(sec['label']+'.npz')) as z:
            times=z['time'];flux=z['flux']
            for cycle in range(int(np.ceil((times.min()-center)/period)),int(np.floor((times.max()-center)/period))+1):
                c=center+cycle*period;fit=fit_pulse(times,flux,c,duration,bin_days=sec['search_bin_days'])
                if fit:repeats.append({'cycle':cycle,'sector':sec['sector'],**{k:v for k,v in fit.items() if k not in ['baseline','half_window']}})
    write_csv(OUT/'pixels'/(key+'_nominal_repeats.csv'),repeats)
    fig=plt.figure(figsize=(13,7),layout='constrained');gs=fig.add_gridspec(2,6,height_ratios=[1,1.2])
    for j,img in enumerate(imgs):
        ax=fig.add_subplot(gs[0,j]);ax.imshow(img,origin='lower',cmap='RdBu_r',vmin=-lim,vmax=lim);ax.plot(x0,y0,'wx',ms=7)
        ax.set(title=f'{bins[j]:+.3f} to {bins[j+1]:+.3f} d',xticks=[0,4,8],yticks=[0,4,8])
    ax=fig.add_subplot(gs[1,:3]);ax.plot(t-center,aperture,'.-',ms=3,lw=.5);ax.axhline(0,color='0.5',lw=.8)
    ax.set(xlim=(-duration*2,duration*2),xlabel='Offset (days)',ylabel='Native independent aperture (ppm)')
    ax=fig.add_subplot(gs[1,3:]);ax.errorbar([r['center_btjd'] for r in repeats],[r['amplitude_ppm'] for r in repeats],yerr=[r['error_ppm'] for r in repeats],fmt='o',ms=4)
    ax.axhline(0,color='0.5',lw=.8);ax.set(xlabel='BTJD',ylabel='Pulse amplitude (ppm)',title=f'Nominal P = {period:.3f} d; all covered cycles')
    fig.suptitle(f"TIC {ev['tic_id']} / S{ev['sector']} / t={center:.6f}: fixed-position images and repeat test")
    fig.savefig(OUT/'pixels'/(key+'_native.png'),dpi=125);plt.close(fig)
    print(key,'repeat fits',len(repeats),flush=True)

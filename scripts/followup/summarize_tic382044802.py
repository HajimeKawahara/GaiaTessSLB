"""Summarize the retained periodic signal without fitting a physical binary model."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import shift
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT
from scripts.common.pulse_search import PROCESSED, fit_pulse, template, write_csv

OUT=ROOT/'results/compact_pilot_20261207'
DEST=OUT/'tic382044802'
SID='4763604543604790272'
result=json.loads((OUT/'targets'/f'{SID}.json').read_text())
fit=result['periodic_result']; rows=list(csv.DictReader((DEST/'all_predicted_pulses.csv').open()))
images=json.loads((DEST/'pixel_checks.json').read_text())
assert not images['failures']
period=fit['period_days']; epoch=fit['center_btjd']; duration=fit['duration_days']


def stats(values,errors):
    a=np.array(values,float);err=np.array(errors,float)
    good=np.isfinite(a)&np.isfinite(err)&(err>0); a=a[good];err=err[good]
    weights=1/err**2; mean=np.average(a,weights=weights)
    return {'n':len(a),'positive_amplitudes':int(np.sum(a>0)),
            'weighted_mean_ppm':float(mean),'formal_error_ppm':float(1/np.sqrt(weights.sum())),
            'unweighted_mean_ppm':float(a.mean()),'cycle_scatter_sem_ppm':float(np.std(a,ddof=1)/np.sqrt(len(a))),
            'median_ppm':float(np.median(a)), 'reduced_chi2_constant':float(np.sum(((a-mean)/err)**2)/(len(a)-1))}


statistics={key:stats([r[col] for r in rows],[r[err] for r in rows])
    for key,col,err in [('pdcsap','amplitude_ppm','error_ppm'),('sap','sap_amplitude_ppm','sap_error_ppm')]}
folds={k:[[],[]] for k in ['flux','sap']}
for row in rows:
    with np.load(PROCESSED/(row['label']+'.npz')) as z:
        t=z['time']; center=float(row['center_btjd'])
        for key in folds:
            local=fit_pulse(t,z[key],center,duration,bin_days=np.median(np.diff(t)))
            if not local:continue
            close=abs(t-center)<local['half_window']; x=(t[close]-center)/local['half_window']
            base=np.column_stack([np.ones(len(x)),x,x*x])@local['baseline']
            folds[key][0].extend(t[close]-center);folds[key][1].extend((z[key][close]-base)*1e6)

fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for ax,key,title in [(axes[0,0],'flux','PDCSAP: local baselines, all covered epochs'),(axes[0,1],'sap','SAP: local baselines, all covered epochs')]:
    dt,y=map(np.asarray,folds[key]); close=abs(dt)<.65
    ax.plot(dt[close],y[close],'.',ms=1,alpha=.13,color='0.4')
    bins=np.linspace(-.65,.65,66); mid=(bins[1:]+bins[:-1])/2
    values=[]; errors=[]
    for a,b in zip(bins[:-1],bins[1:]):
        v=y[(dt>=a)&(dt<b)]
        values.append(np.mean(v) if len(v) else np.nan)
        errors.append(np.std(v,ddof=1)/np.sqrt(len(v)) if len(v)>1 else np.nan)
    ax.errorbar(mid,values,yerr=errors,fmt='o',ms=3,color='C0' if key=='flux' else 'C1')
    ax.axhline(0,color='0.4',lw=.8);ax.axvspan(-duration/2,duration/2,alpha=.07,color='C3')
    ax.set(xlabel='Time from fitted pulse (days)',ylabel='Relative flux (ppm)',title=title,ylim=(-500,900))
    write_csv(DEST/f'{key}_fold.csv',[{'offset_days':float(t),'mean_ppm':float(v),'formal_sem_ppm':float(e)} for t,v,e in zip(mid,values,errors)])

times=np.array([float(r['center_btjd']) for r in rows]);amp=np.array([float(r['amplitude_ppm']) for r in rows]);err=np.array([float(r['error_ppm']) for r in rows])
axes[0,2].errorbar(times,amp,yerr=err,fmt='o',ms=3,lw=.7)
axes[0,2].axhline(0,color='0.4',lw=.8)
axes[0,2].set(xlabel='BTJD',ylabel='Local template peak (ppm)',title=f'{len(rows)} epochs selected by coverage, not amplitude')

aligned=[]
for item in images['checks']:
    with np.load(OUT/'pixels'/(item['event_id']+'.npz')) as z:
        x0,y0=z['target']; delta=z['delta']/item['median_target_aperture_electrons_per_sec']*1e6
        aligned.append(shift(delta,[4-y0,4-x0],order=1,mode='constant',cval=np.nan,prefilter=False))
count=np.sum(np.isfinite(aligned),axis=0)
stack=np.divide(np.nansum(aligned,axis=0),count,out=np.full((9,9),np.nan),where=count>0)
# Equal-epoch average: a qualitative localization diagnostic, not a PRF fit.
np.savez_compressed(DEST/'aligned_pixel_stack.npz',delta_ppm=stack,aligned_delta_ppm=aligned,target=np.array([4.,4.]))
limit=np.nanpercentile(abs(stack),98)
im=axes[1,0].imshow(stack,origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit)
axes[1,0].plot(4,4,'kx',ms=9);axes[1,0].set(title='8-epoch mean difference image',xlabel='Aligned detector x (pixels)',ylabel='Aligned detector y (pixels)')
fig.colorbar(im,ax=axes[1,0],shrink=.75,label='ppm per pixel / target aperture flux')
alltime=[];allflux=[]
for item in images['checks']:
    with np.load(OUT/'pixels'/(item['event_id']+'.npz')) as z:
        alltime.extend(z['time']-z['center']);allflux.extend(z['aperture'])
dt=np.asarray(alltime);y=np.asarray(allflux)
ax=axes[1,1];ax.plot(dt,y,'.',ms=1,alpha=.2,color='0.4')
bins=np.linspace(-.65,.65,40); mid=(bins[1:]+bins[:-1])/2
vals=[np.mean(y[(dt>=a)&(dt<b)]) if np.any((dt>=a)&(dt<b)) else np.nan for a,b in zip(bins[:-1],bins[1:])]
ax.plot(mid,vals,'o-',ms=3);ax.axhline(0,color='0.4',lw=.8)
ax.set(xlabel='Time from fitted pulse (days)',ylabel='Independent aperture (ppm)',title='8 time-spaced image epochs',xlim=(-.65,.65),ylim=(-700,1100))
axes[1,2].axis('off')
axes[1,2].text(0,1, f"TIC 382044802\nGaia {SID}\n\nP = {period:.8f} d (search grid)\nBox excess = {fit['amplitude_ppm']:.0f} ppm\nTemplate width = {duration*24:.2f} h\n\nNominal dark-photocentre mass: 1.08 solar masses\nNominal RV companion mass: 1.03 solar masses\n\nRetained self-lensing candidate; unconfirmed.\nMass overlaps WD; NS label is a selection hypothesis.\nImage stack is qualitative, not a precision centroid.\nFormal photometric errors exclude correlated noise.",va='top',fontsize=10)
fig.suptitle('TIC 382044802: repeated brightening and independent image checks',fontsize=14)
fig.savefig(DEST/'candidate_diagnostics.png',dpi=150);fig.savefig(DEST/'candidate_diagnostics.pdf');plt.close(fig)
summary={'source_id':SID,'tic_id':'382044802','status':'retained periodic self-lensing candidate; not confirmed',
         'period_days_search_grid':period,'center_btjd':epoch,'duration_days_search_template':duration,
         'box_amplitude_ppm':fit['amplitude_ppm'],'formal_bls_snr_uncalibrated':fit['formal_depth_snr'],
         'searched_sectors':result['searched_sectors'],
         'covered_predicted_epochs':len(rows),'photometry':statistics,'time_spaced_image_epochs':len(images['checks']),
         'independent_image_amplitudes_ppm':[r['independent_aperture_amplitude_ppm'] for r in images['checks']],
         'nominal_astrometric_dark_mass_msun':1.0779499490426279,'nominal_rv_companion_mass_msun':1.0278039177194818,
         'classification_caveat':'The NS-mass selection uses draws truncated below 1.2 solar masses; its conditional median is not an unconstrained mass measurement. Heavy WD remains plausible.',
         'image_caveat':'8 equal-time-spaced epochs selected without amplitude cuts. Some individual images contain dipoles and have no significant positive centroid; the stack is qualitative and unresolved blends remain possible.',
         'limitations':'Search ephemeris and templates, not a physical joint fit. Formal errors omit correlated noise and search trials. Novelty has not been established.'}
(DEST/'candidate_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))

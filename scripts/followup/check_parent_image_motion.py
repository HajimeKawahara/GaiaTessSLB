"""Time-resolved image checks for possible moving contaminants.

Fit a translated empirical stellar profile plus a plane to difference images.
The fitted positions and white-noise errors are descriptive, not calibrated
astrometry or an identification of the contaminating Solar-system object.
"""
import json
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import shift
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT
from scripts.search.expand_compact import dump

OUT=ROOT/'results/compact_remaining_20261210/followup007'


def check(r,folder,span=.6,bins=None):
    center,duration=r['center_btjd'],r['duration_days'];window=max(1.5,2.5*duration)
    x0,y0=r['target_pixel']
    with fits.open(ROOT/r['cutout_path']) as h:
        data=h[1].data
        use=(data['QUALITY']==0)&np.isfinite(data['TIME'])&(abs(data['TIME']-center)<window)
        t=data['TIME'][use].astype(float);p=data['FLUX'][use].astype(float)
        med=np.nanmedian(data['FLUX'][data['QUALITY']==0],axis=0)
    yy,xx=np.indices(med.shape);radius=np.hypot(xx-x0,yy-y0)
    finite=np.all(np.isfinite(p),axis=0)
    plane=np.array([np.ones_like(xx),xx-x0,yy-y0]).reshape(3,-1).T
    outer=(radius>3)&finite
    bg=np.linalg.lstsq(plane[outer.ravel()],med[outer],rcond=None)[0]
    profile=np.where(radius<3,np.maximum(med-(plane@bg).reshape(med.shape),0),0)
    profile/=profile.sum()
    dt=(t-center)/window;design=np.array([np.ones(len(t)),dt,dt**2]).T
    outside=abs(t-center)>.8*duration
    coef=np.linalg.lstsq(design[outside],p[outside][:,finite],rcond=None)[0]
    resid=np.full_like(p,np.nan);resid[:,finite]=p[:,finite]-design@coef
    noise=np.nanstd(resid[outside],axis=0,ddof=3)
    noise=np.maximum(noise,np.nanmedian(noise[finite])*.1)
    rows=[];images=[]
    bins=bins or (4 if np.sum(abs(t-center)<span*duration)>=12 else 2)
    edges=np.linspace(-span,span,bins+1)
    for low,high in zip(edges[:-1],edges[1:]):
        take=(t-center>=low*duration)&(t-center<high*duration)
        if take.sum()<2:continue
        image=np.nanmean(resid[take],axis=0);error=noise/np.sqrt(take.sum());mask=finite&(radius<3.8)
        def model(a):
            return a[0]*shift(profile,(a[2],a[1]),order=3,mode='constant',cval=0,prefilter=True)+(plane@a[3:]).reshape(med.shape)
        def fun(a):return ((image-model(a))/error)[mask]
        starts=[(0,0),(.8,.8),(-.8,.8),(.8,-.8),(-.8,-.8)]
        trials=[least_squares(fun,[max(1,float(np.maximum(image[mask],0).sum())),sx,sy,0,0,0],
            bounds=([0,-2.8,-2.8,-np.inf,-np.inf,-np.inf],[np.inf,2.8,2.8,np.inf,np.inf,np.inf])) for sx,sy in starts]
        fit=min(trials,key=lambda f:np.sum(f.fun**2));a=fit.x
        covariance=np.linalg.pinv(fit.jac.T@fit.jac);errors=np.sqrt(np.diag(covariance))
        rows.append(dict(offset_days=float(np.mean(t[take]-center)),cadences=int(take.sum()),
            x=float(x0+a[1]),y=float(y0+a[2]),x_formal_error=float(errors[1]),y_formal_error=float(errors[2]),
            positive_flux=float(a[0]),chi2_per_dof=float(np.sum(fit.fun**2)/max(1,mask.sum()-6))))
        images.append(image)
    if len(images)<2:
        raise ValueError(f'Fewer than two usable temporal bins: {r["event_id"]}')
    fig,axes=plt.subplots(1,len(images)+1,figsize=(3.4*(len(images)+1),3.7),layout='constrained')
    limit=np.nanpercentile(abs(np.array(images)),98)
    for ax,img,row in zip(axes,images,rows):
        ax.imshow(img,origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.plot(x0,y0,'wx',ms=10,mew=2);ax.plot(row['x'],row['y'],'ko',mfc='none')
        ax.set_title(f"{24*row['offset_days']:+.2f} h; n={row['cadences']}")
    ax=axes[-1];ax.plot(x0,y0,'k+',ms=12,label='Target')
    for i,row in enumerate(rows):
        ax.errorbar(row['x'],row['y'],xerr=row['x_formal_error'],yerr=row['y_formal_error'],fmt='o',label=f"Bin {i+1}")
    ax.set(xlabel='Column (pixels)',ylabel='Row (pixels)',title='Translated-profile fits');ax.legend(fontsize=8)
    fig.suptitle(f"TIC {r['tic_id']} / S{r['sector']}: white crosses mark the fixed target position")
    folder.mkdir(exist_ok=True);fig.savefig(folder/(r['event_id']+'.png'),dpi=120);plt.close(fig)
    result=dict(event_id=r['event_id'],tic_id=r['tic_id'],target_pixel=r['target_pixel'],bins=rows,
        method='Per-pixel quadratic baseline outside 0.8 event durations; time-binned mean difference images; translated empirical target profile and spatial plane.',
        temporal_bins=bins,span_in_durations=span,
        limitations='Descriptive positions. Profile approximation and correlated image noise are not calibrated; no object identity is inferred.')
    dump(folder/(r['event_id']+'.json'),result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    for batch in ['extended','short_events']:
        for r in json.loads((OUT/batch/'pixel_results.json').read_text()):
            if r['tic_id'] in ['439460126','87480384','95861317','408386986','415641248','137806784']:
                check(r,OUT/'motion')
                if r['tic_id']=='415641248':check(r,OUT/'motion_wide',span=1.2,bins=8)

"""Independent image diagnostics for the exploratory secondary signal."""
import os
os.environ['GAIA_TESS_BATCH']='full_sample'
import json
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scripts.pixels.pixel_vet as pixels
from scripts.followup.inspect_secondary import OUT,ROOT,load,evaluate,fit,box,DURATION
from scripts.common.pulse_search import bin_series,write_csv

pixels.PIX=OUT/'pixels'
pixels.PIX.mkdir(exist_ok=True)


def check(r):
    e=dict(source_id='5213080743808714112',tic_id='272090787',sector=r['sector'],
           center_btjd=r['center_btjd'],duration_days=DURATION,
           event_id=f"secondary_s{r['sector']:04d}_t{r['center_btjd']:.6f}")
    return pixels.inspect(e)


def diagnose(r):
    with np.load(pixels.PIX/(r['event_id']+'.npz')) as z:a=dict(z)
    with fits.open(ROOT/r['cutout_path']) as h:
        d=h[1].data;m=(d['QUALITY']==0)&np.isfinite(d['TIME'])&(abs(d['TIME']-r['center_btjd'])<1.5)
        t=d['TIME'][m].astype(float);cube=d['FLUX'][m].astype(float)
        exposure=float(np.median(np.diff(d['TIME'][np.isfinite(d['TIME'])])))
    yy,xx=np.indices(cube.shape[1:]);radius=np.hypot(xx-a['target'][0],yy-a['target'][1]);valid=np.all(np.isfinite(cube),axis=0)
    background=np.median(cube[:,(radius>3)&valid],axis=1);cube-=background[:,None,None]
    c=r['center_btjd'];b=max(exposure,1/144);depths=[]
    for size in [1.1,1.6,2.2]:
        ap=cube[:,(radius<size)&valid].sum(axis=1);bt,bd=bin_series(t,{'flux':ap/np.median(ap)-1},b)
        f=fit(bt,bd['flux'],c,DURATION,b)
        if f:depths.append(dict(sector=r['sector'],aperture_radius_pixels=size,depth_ppm=f['depth_ppm'],error_ppm=f['error_ppm'],formal_snr=f['formal_snr']))
    B=np.column_stack([np.ones(len(t)),(t-c)/1.5,((t-c)/1.5)**2]);X=np.column_stack([B,-box(t,c,DURATION,exposure)])
    Y=cube[:,valid];coef=np.linalg.lstsq(X,Y,rcond=None)[0];residual=Y-X@coef
    sigma=np.sqrt(np.var(residual,axis=0,ddof=4)*np.linalg.inv(X.T@X)[-1,-1])
    depth=np.full(cube.shape[1:],np.nan);err=depth.copy();depth[valid]=coef[-1];err[valid]=sigma
    centroid=pixels.centroid(depth,err)
    offset=float(np.hypot(*(np.array(centroid)-a['target']))) if centroid else None
    result=dict(sector=r['sector'],center_btjd=c,event_id=r['event_id'],fading_centroid_pixel=centroid,
                fading_offset_pixels=offset,aperture_fits=depths,
                note='Formal errors only; a thresholded fading centroid is not a PRF localization. Opposite-sign lobes can indicate image motion.')
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,name,array in zip(axs.flat[:4],['Median image','Box-fit difference (negative = fading)','First-half difference','Second-half difference'],[a['median_image'],-depth,a['early'],a['late']]):
        if name=='Median image':im=ax.imshow(np.log10(np.maximum(array-np.nanmin(array)+1,1)),origin='lower')
        else:
            scale=max(1,np.nanpercentile(abs(array),98));im=ax.imshow(array,origin='lower',cmap='RdBu_r',vmin=-scale,vmax=scale)
        ax.plot(*a['target'],'wx',ms=9,mew=2)
        if name.startswith('Box') and centroid:ax.plot(*centroid,'o',mfc='none',mec='k',ms=9)
        ax.set_title(name,fontsize=10);fig.colorbar(im,ax=ax,shrink=.7)
    for size in [1.1,1.6,2.2]:
        ap=cube[:,(radius<size)&valid].sum(axis=1);bt,bd=bin_series(t,{'flux':ap/np.median(ap)-1},max(b,1/48))
        f=fit(bt,bd['flux'],c,DURATION,max(b,1/48))
        if f:axs[1,1].plot(f['time']-c,f['residual_ppm'],'.-',ms=3,lw=.6,label=f"r={size}: {f['depth_ppm']:.0f} ppm")
    axs[1,1].axvspan(-DURATION/2,DURATION/2,color='.5',alpha=.15);axs[1,1].set(xlabel='Offset (days)',ylabel='Independent aperture (ppm)',xlim=(-.6,.6));axs[1,1].legend(fontsize=8)
    axs[1,2].plot(t-c,background,'.',ms=2);axs[1,2].axvspan(-DURATION/2,DURATION/2,color='.5',alpha=.15)
    axs[1,2].set(xlabel='Offset (days)',ylabel='Outer-pixel background (e-/s)')
    fig.suptitle(f"TIC 272090787 / S{r['sector']}: secondary image check; fading offset {offset}",fontsize=11)
    fig.savefig(pixels.PIX/(r['event_id']+'.png'),dpi=130);plt.close(fig)
    (pixels.PIX/(r['event_id']+'_secondary.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    s=json.loads((OUT/'secondary_summary.json').read_text());p,ep,data=load()
    rows=evaluate(data,s['selected_offset_days']);results=[];errors=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(check,r):r for r in rows}
        for job in as_completed(jobs):
            try:
                r=job.result();results.append(r);print('IMAGE',r['sector'],r['independent_aperture_amplitude_ppm'],flush=True)
            except Exception as exc:errors.append(dict(sector=jobs[job]['sector'],error=str(exc)));print('ERROR',errors[-1],flush=True)
    diagnostics=[diagnose(r) for r in sorted(results,key=lambda r:r['sector'])]
    (OUT/'secondary_image_checks.json').write_text(json.dumps(dict(results=diagnostics,errors=errors),indent=2)+'\n')
    write_csv(OUT/'secondary_image_depths.csv',[d for r in diagnostics for d in r['aperture_fits']])
    print('COMPLETE',len(diagnostics),'ERRORS',len(errors),flush=True)

if __name__=='__main__':main()

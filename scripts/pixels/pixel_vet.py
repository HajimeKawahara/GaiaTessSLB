"""Localize isolated positive triggers with independent TESS image cutouts."""
import csv
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile,is_zipfile,BadZipFile
from collections import defaultdict
from threading import Lock
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT,RAW,http
from scripts.common.pulse_search import template,robust_sigma,bin_series,BIN,write_csv
from scripts.search.finish_sample import OUT,dump

PIX=OUT/'pixels';PIX.mkdir(exist_ok=True)
CUTOUT_LOCKS=defaultdict(Lock)
TARGETS={r['source_id']:r for r in csv.DictReader((OUT/'tess_matches.csv').open())} if (OUT/'tess_matches.csv').exists() else {}
# A target can have a completed sector while its all-sector search is still running.
for target in csv.DictReader((OUT/'targets.csv').open()) if (OUT/'targets.csv').exists() else []:
    TARGETS.setdefault(target['source_id'],target)
for checkpoint in (OUT/'queries').glob('*.json'):
    item=json.loads(checkpoint.read_text())
    if item.get('complete'):TARGETS[item['source_id']]=item['match']


def centroid(delta,sigma):
    yy,xx=np.indices(delta.shape)
    w=np.where((delta>3*sigma)&np.isfinite(delta),delta,0.)
    if w.sum()<=0:return None
    return [float((w*xx).sum()/w.sum()),float((w*yy).sum()/w.sum())]


def inspect(e):
    key=e['event_id'];cache=PIX/(key+'.json')
    allowed_bits=int(e.get('pixel_allowed_quality_bits') or 0)
    if allowed_bits not in (0,2048):raise ValueError('Unsupported image quality exception')
    if cache.exists():
        cached=json.loads(cache.read_text())
        # Metadata can be tracked while large TESS cutouts are omitted from a clone.
        if (cached.get('complete') and cached.get('allowed_quality_bits',0)==allowed_bits
                and cached.get('cutout_path') and (ROOT/cached['cutout_path']).is_file()
                and (PIX/(key+'.npz')).is_file()):
            return cached
    row=TARGETS[e['source_id']];ra=float(row['ra']);dec=float(row['dec']);sector=int(e['sector'])
    zpath=RAW/'tesscut'/f"vet_tic{e['tic_id']}_s{sector:04d}_9x9.zip"
    url='https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode({'ra':ra,'dec':dec,'x':9,'y':9,'units':'px','sector':sector})
    # Events from the same sector share one archive and extracted FITS file.
    with CUTOUT_LOCKS[str(zpath)]:
        for attempt in range(2):
            if not zpath.exists() or not is_zipfile(zpath):
                response=http(url,zpath,max_time=300)
                if response['http_status']!='200' or response['curl_exit']!=0:raise RuntimeError(str(response))
            try:
                with ZipFile(zpath) as z:
                    name=next(n for n in z.namelist() if n.endswith('.fits'))
                    path=zpath.parent/Path(name).name
                    if not path.exists():path.write_bytes(z.read(name))
                break
            except BadZipFile:
                zpath.unlink(missing_ok=True)
                if attempt:raise
    center=float(e['center_btjd']);duration=float(e['duration_days']);window=max(1.5,2.5*duration)
    with fits.open(path) as h:
        d=h[1].data
        quality=(d['QUALITY'].astype(np.int64)&~allowed_bits)==0
        mask=quality&np.isfinite(d['TIME'])&(abs(d['TIME']-center)<window)
        t=d['TIME'][mask].astype(float);pixels=d['FLUX'][mask].astype(float)
        x0,y0=WCS(h[2].header).world_to_pixel_values(ra,dec)
        median_image=np.nanmedian(d['FLUX'][quality],axis=0)
    if len(t)<20:raise ValueError('Insufficient image cadences around event')
    yy,xx=np.indices(pixels.shape[1:]);radius=np.hypot(xx-x0,yy-y0)
    finite=np.all(np.isfinite(pixels),axis=0)
    outer=(radius>3)&finite;aperture=(radius<1.6)&finite
    if outer.sum()<6 or aperture.sum()<3:raise ValueError('Insufficient valid target/background pixels')
    background=np.median(pixels[:,outer],axis=1)
    corrected=pixels-background[:,None,None]
    shape=template(t,center,duration)
    X=np.column_stack([np.ones(len(t)),(t-center)/window,((t-center)/window)**2,shape])
    Y=corrected[:,finite];coef=np.linalg.lstsq(X,Y,rcond=None)[0]
    residual=Y-X@coef
    variance=np.var(residual,axis=0,ddof=4)*np.linalg.inv(X.T@X)[-1,-1]
    delta=np.full(median_image.shape,np.nan);sigma=delta.copy()
    delta[finite]=coef[-1];sigma[finite]=np.sqrt(variance)
    location=centroid(delta,sigma)
    inside=shape>0;outside=abs(t-center)>duration*.7
    B=X[:,:3];basecoef=np.linalg.lstsq(B[outside],Y[outside],rcond=None)[0]
    diff=Y-B@basecoef
    halves=[]
    for which in [inside&(t<center),inside&(t>=center)]:
        img=np.full(median_image.shape,np.nan)
        if which.sum()>=2:img[finite]=np.mean(diff[which],axis=0)
        halves.append(img)
    rawap=corrected[:,aperture].sum(axis=1)
    ap_base=np.linalg.lstsq(B[outside],rawap[outside],rcond=None)[0]
    norm=float(np.median(B@ap_base))
    residual_ap=(rawap-B@ap_base)/norm*1e6
    btime,bdata=bin_series(t,{'aperture':residual_ap,'background':background},BIN)
    amplitude_ap=float(np.linalg.lstsq(X,rawap,rcond=None)[0][-1]/norm*1e6)
    offset=float(np.hypot(location[0]-x0,location[1]-y0)) if location else None
    positive=np.maximum(np.nan_to_num(delta),0.)
    target_fraction=float(positive[aperture].sum()/positive.sum()) if positive.sum()>0 else None
    result={'complete':True,'event_id':key,'tic_id':e['tic_id'],'source_id':e['source_id'],'sector':sector,
        'center_btjd':center,'duration_days':duration,'allowed_quality_bits':allowed_bits,'cutout_path':str(path.relative_to(ROOT)),
        'url':url,'target_pixel':[float(x0),float(y0)],'difference_centroid_pixel':location,
        'difference_offset_pixels':offset,'positive_difference_in_target_aperture':target_fraction,
        'independent_aperture_amplitude_ppm':amplitude_ap,'in_event_image_cadences':int(inside.sum()),
        'median_target_aperture_electrons_per_sec':norm}
    # Separate figures are safe to generate sequentially after threaded downloads.
    np.savez_compressed(PIX/(key+'.npz'),median_image=median_image,delta=delta,sigma=sigma,
        early=halves[0],late=halves[1],time=btime,aperture=bdata['aperture'],background=bdata['background'],
        target=np.array([x0,y0]),center=center,duration=duration,amplitude=amplitude_ap)
    dump(cache,result);return result


def plot(r):
    key=r['event_id']
    with np.load(PIX/(key+'.npz')) as z:data=dict(z)
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,name in zip(axes.flat[:4],['median_image','delta','early','late']):
        array=data[name]
        if name=='median_image':
            display=np.log10(np.maximum(array-np.nanmin(array)+1,1));im=ax.imshow(display,origin='lower',cmap='viridis')
        else:
            limit=max(1.,np.nanpercentile(abs(array),98));im=ax.imshow(array,origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.plot(*data['target'],'wx',mew=2,ms=8);ax.set_title(name.replace('_',' '));fig.colorbar(im,ax=ax,shrink=.7)
    dt=data['time']-data['center'];ax=axes[1,1]
    ax.plot(dt,data['aperture'],'.',ms=3);ax.plot(dt,data['amplitude']*template(dt,0,float(data['duration'])),color='C3')
    ax.set(xlabel='Offset (days)',ylabel='Independent aperture (ppm)')
    axes[1,2].plot(dt,data['background'],'.',ms=3)
    axes[1,2].set(xlabel='Offset (days)',ylabel='Outer-pixel background (e-/s)')
    fig.suptitle(f"TIC {r['tic_id']} / S{r['sector']} / t={r['center_btjd']:.4f}; difference offset={r['difference_offset_pixels']}; target fraction={r['positive_difference_in_target_aperture']:.2f}",fontsize=10)
    fig.savefig(PIX/(key+'.png'),dpi=120);plt.close(fig)


def main():
    events=[r for r in csv.DictReader((OUT/'vetting_decisions.csv').open()) if r['vetting']=='pixel review required' or r.get('pixel_diagnostic')]
    results=[];errors=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(inspect,e):e for e in events}
        for future in as_completed(jobs):
            try:
                r=future.result();results.append(r)
                print('PIXEL',r['tic_id'],r['sector'],'offset',r['difference_offset_pixels'],'aperture ppm',r['independent_aperture_amplitude_ppm'],flush=True)
            except Exception as exc:errors.append({'event_id':jobs[future]['event_id'],'error':str(exc)});print('PIXEL ERROR',errors[-1],flush=True)
    for r in results:plot(r)
    write_csv(OUT/'pixel_summary.csv',results);dump(OUT/'pixel_errors.json',errors)
    print('PIXEL COMPLETE',len(results),'errors',len(errors),flush=True)

if __name__=='__main__':main()

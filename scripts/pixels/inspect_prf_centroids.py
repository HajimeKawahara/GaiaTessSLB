"""Kawahara et al. (2018), Appendix A.1, adapted to TESS difference images.

Fit the public TESS PRF to in-minus-out images (sign reversed for occultations)
and the event-masked sector mean. Calibrate offsets with 67 same-sector mock
signals in real pixels. This is a localization diagnostic, not a detection FAP.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urljoin
import numpy as np
from scipy.optimize import minimize
from astropy.io import fits
from astropy.wcs import WCS
from PRF import TESS_PRF
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT,RAW,http
from scripts.common.pulse_search import template,write_csv
from scripts.followup.inspect_secondary import box,DURATION

BASE=ROOT/'results/full_sample/candidate_272090787'
OUT=BASE/'prf_centroids'
NMOCK=67
PRFROOT=RAW/'prf'/'start_s0004'
PAPER='https://arxiv.org/abs/1801.07874'


def dump(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def events():
    rows=[]
    for r in csv.DictReader((BASE/'forced_pixel_summary.csv').open()):
        rows.append(dict(kind='primary',sector=int(r['sector']),center=float(r['center_btjd']),
                         path=r['cutout_path'],blind=int(r['sector']) in [6,27,39,97]))
    for r in json.loads((BASE/'secondary/secondary_image_checks.json').read_text())['results']:
        record=json.loads((BASE/'secondary/pixels'/(r['event_id']+'.json')).read_text())
        rows.append(dict(kind='secondary',sector=int(r['sector']),center=r['center_btjd'],
                         path=record['cutout_path'],blind=False))
    return rows


def fetch_prf(camera,ccd,column,row):
    sub=f'cam{camera}_ccd{ccd}'
    url='https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/start_s0004/'+sub+'/'
    index=RAW/'prf'/f'start_s0004_{sub}.html'
    if not index.exists():
        status=http(url,index)
        if status['http_status']!='200' or status['curl_exit']:raise RuntimeError(status)
    files=re.findall(r'href="([^"/]+-row\d{4}-col\d{4}\.fits)"',index.read_text())
    files=[f for f in files if '-phot-' not in f]  # Exclude unrelated diagnostic images in the archive.
    positions=np.array([[int(f[-9:-5]),int(f[-17:-13])] for f in files])
    if len(positions)<4:raise ValueError('No usable PRF index: '+str(index))
    chosen=[]
    for sx,sy in [(-1,-1),(-1,1),(1,-1),(1,1)]:
        mask=((positions[:,0]-column)*sx>=0)&((positions[:,1]-row)*sy>=0)
        inds=np.where(mask)[0]
        if not len(inds):raise ValueError('Detector position outside PRF grid')
        k=inds[np.argmin(np.linalg.norm(positions[inds]-[column,row],axis=1))]
        f=files[k];path=PRFROOT/sub/f
        try:
            with fits.open(path,memmap=False) as h:valid=h[0].data.shape==(117,117) and np.isfinite(h[0].data).all()
        except (OSError,TypeError,ValueError):valid=False
        if not valid:
            temporary=path.with_suffix('.fits.part')
            status=http(urljoin(url,f),temporary)
            if status['http_status']!='200' or status['curl_exit']:raise RuntimeError(status)
            with fits.open(temporary,memmap=False) as h:assert h[0].data.shape==(117,117) and np.isfinite(h[0].data).all()
            temporary.replace(path)
        chosen.append(dict(path=str(path.relative_to(ROOT)),url=urljoin(url,f),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return chosen


class Fitter:
    """Profile over positive source flux and a planar background at each position."""
    def __init__(self,prf,noise,shape=(9,9)):
        self.prf=prf;self.shape=shape;self.noise=noise.ravel()
        yy,xx=np.indices(shape);self.B=np.column_stack([np.ones(xx.size),(xx.ravel()-4)/4,(yy.ravel()-4)/4])
        self.Q=np.linalg.qr(self.B/self.noise[:,None],mode='reduced')[0]
        self.grid=np.array([(x,y) for y in np.arange(0,8.01,.5) for x in np.arange(0,8.01,.5)])
        self.G=np.array([self.project(self.prf.locate(*xy,shape).ravel()/self.noise) for xy in self.grid])
        self.Gnorm=np.sum(self.G*self.G,axis=1)

    def project(self,y):return y-self.Q@(self.Q.T@y)

    def fit(self,image,start=None):
        y=image.ravel()/self.noise;yp=self.project(y)
        def residual(xy,full=False):
            p=self.prf.locate(*xy,self.shape).ravel();q=self.project(p/self.noise)
            amp=max(0.,float(q@yp/(q@q)))
            r=yp-amp*q
            if full:
                bg=np.linalg.lstsq(self.B/self.noise[:,None],y-amp*p/self.noise,rcond=None)[0]
                return amp,(amp*p+self.B@bg).reshape(self.shape),bg,float(r@r),float(1/np.sqrt(q@q))
            return float(r@r)
        scores=np.maximum(0,self.G@yp)**2/self.Gnorm
        best=self.grid[int(np.argmax(scores))]
        starts=[best] if start is None else [start,best]
        solutions=[minimize(residual,s,method='L-BFGS-B',bounds=[(-.45,8.45)]*2,
                            options={'maxiter':80,'ftol':1e-11,'gtol':1e-5}) for s in starts]
        opt=min(solutions,key=lambda z:z.fun)
        if not opt.success:
            fallback=minimize(residual,opt.x,method='Powell',bounds=[(-.45,8.45)]*2,
                              options={'maxiter':150,'ftol':1e-10,'xtol':1e-6})
            if fallback.success and fallback.fun<=opt.fun+1e-6:opt=fallback
            if not opt.success:
                fallback=minimize(residual,opt.x,method='Nelder-Mead',bounds=[(-.45,8.45)]*2,
                                  options={'maxiter':600,'xatol':1e-7,'fatol':1e-8})
                if fallback.success and fallback.fun<=opt.fun+1e-5:opt=fallback
        amp,model,bg,chi2,amp_err=residual(opt.x,True)
        return dict(xy=opt.x,amplitude=amp,model=model,background=bg,chi2=chi2,
                    base_amplitude_error=amp_err,boundary=bool(np.any(opt.x<-.35)|np.any(opt.x>8.35)),success=bool(opt.success))


def windows(time,center,duration,cadence):
    dt=time-center
    masks=[abs(dt)<duration/2,(dt>=-1.5*duration)&(dt<=-duration/2),(dt>=duration/2)&(dt<=1.5*duration)]
    for m in masks:
        if m.sum()<max(4,.8*duration/cadence):return None
        if np.diff(time[m]).max()>max(1.8*cadence,.03):return None
    return masks


def difference(cube,masks):
    a,b,c=masks
    return cube[a].mean(axis=0)-.5*(cube[b].mean(axis=0)+cube[c].mean(axis=0))


def sky_matrix(wcs,xy):
    origin=wcs.pixel_to_world(*xy)
    return np.array([[a.arcsec,b.arcsec] for a,b in [origin.spherical_offsets_to(wcs.pixel_to_world(xy[0]+1,xy[1])),
                                                   origin.spherical_offsets_to(wcs.pixel_to_world(xy[0],xy[1]+1))]]).T


def run_event(e):
    key=f"{e['kind']}_s{e['sector']:04d}";cache=OUT/(key+'.json')
    if cache.exists():return json.loads(cache.read_text())
    with fits.open(ROOT/e['path']) as h:
        d=h[1].data;header=h[1].header;wcs=WCS(h[2].header)
        good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&np.all(np.isfinite(d['FLUX']),axis=(1,2))
        t=d['TIME'][good].astype(float);cube=d['FLUX'][good].astype(float);err=d['FLUX_ERR'][good].astype(float)
        cadence=float(header['TIMEDEL']);camera=int(header['CAMERA']);ccd=int(header['CCD'])
        xy=np.array(wcs.world_to_pixel_values(115.74719130977996,-77.18863482450332))
        col=header['1CRV4P']+xy[0];row=header['2CRV4P']+xy[1]
    refs=fetch_prf(camera,ccd,col,row)
    prf=TESS_PRF(camera,ccd,e['sector'],col,row,localdatadir=str(PRFROOT))
    yy,xx=np.indices((9,9));outer=np.hypot(xx-xy[0],yy-xy[1])>3.5
    cube-=np.median(cube[:,outer],axis=1)[:,None,None]
    noise=np.nanmedian(err,axis=0)
    assert np.isfinite(noise).all() and (noise>0).all()
    fitter=Fitter(prf,noise)
    masked=abs(t-e['center'])>DURATION
    reference=cube[masked].mean(axis=0);ref=fitter.fit(reference,xy);J=sky_matrix(wcs,ref['xy'])
    masks=windows(t,e['center'],DURATION,cadence)
    if masks is None:raise ValueError('Incomplete in-event or adjacent baseline coverage: '+key)
    sign=1 if e['kind']=='primary' else -1
    diff=sign*difference(cube,masks);observed=fitter.fit(diff,ref['xy'])
    delta=observed['xy']-ref['xy'];observed_sky=J@delta
    noise_factor=float(np.sqrt(1/masks[0].sum()+.25/masks[1].sum()+.25/masks[2].sum()))
    rng=np.random.default_rng(272090787+e['sector']+1000*(sign<0))
    valid=np.array([float(ti) for ti in t[::max(1,int(.05/cadence))] if abs(ti-e['center'])>3*DURATION and windows(t,float(ti),DURATION,cadence) is not None])
    mock_times=rng.choice(valid,size=NMOCK,replace=False)
    source=prf.locate(*ref['xy'],(9,9));mock_amp_ppm=1000. if sign>0 else 325.
    mocks=[]
    for center in mock_times:
        m=windows(t,center,DURATION,cadence)
        shape=template(t,center,DURATION) if sign>0 else box(t,center,DURATION,cadence)
        signal=shape[m[0]].mean()-.5*(shape[m[1]].mean()+shape[m[2]].mean())
        injected=sign*difference(cube,m)+mock_amp_ppm*1e-6*ref['amplitude']*signal*source
        f=fitter.fit(injected,ref['xy']);offset=f['xy']-ref['xy'];sky=J@offset
        mocks.append(dict(center_btjd=float(center),dx_pixel=float(offset[0]),dy_pixel=float(offset[1]),
                          east_arcsec=float(sky[0]),north_arcsec=float(sky[1]),amplitude=float(f['amplitude']),
                          boundary=f['boundary'],success=f['success']))
    offsets=np.array([[r['east_arcsec'],r['north_arcsec']] for r in mocks]);mid=np.median(offsets,axis=0)
    radius=np.linalg.norm(offsets-mid,axis=1);r_obs=float(np.linalg.norm(observed_sky-mid))
    radial_tail=(1+np.sum(radius>=r_obs))/(NMOCK+1)
    result=dict(**e,event_id=key,method_reference=PAPER,camera=camera,ccd=ccd,cadence_days=cadence,
                duration_days=DURATION,window_counts=[int(m.sum()) for m in masks],catalogue_pixel=xy.tolist(),reference_pixel=ref['xy'].tolist(),
                reference_minus_catalogue_pixel=(ref['xy']-xy).tolist(),reference_flux=ref['amplitude'],
                difference_pixel=observed['xy'].tolist(),offset_pixel=delta.tolist(),offset_radius_pixel=float(np.linalg.norm(delta)),
                offset_arcsec=observed_sky.tolist(),difference_flux=observed['amplitude'],
                difference_fraction_ppm=observed['amplitude']/ref['amplitude']*1e6,
                fixed_position=None,formal_amplitude_snr=observed['amplitude']/observed['base_amplitude_error']/noise_factor,
                difference_reduced_chi2=observed['chi2']/noise_factor**2/(81-6),
                fit_boundary=observed['boundary'],fit_success=observed['success'],mock_amplitude_ppm=mock_amp_ppm,
                mock_count=NMOCK,mock_median_offset_arcsec=mid.tolist(),mock_offset_std_arcsec=np.std(offsets,axis=0,ddof=1).tolist(),
                mock_radial_95_arcsec=float(np.quantile(radius,.95)),observed_radius_from_mock_median_arcsec=r_obs,
                empirical_radial_tail_fraction=float(radial_tail),mock_boundary_fraction=float(np.mean([r['boundary'] for r in mocks])),
                prf_files=refs,mocks=mocks,
                limitations=['Same-sector mock times may overlap; empirical ranks are localization diagnostics, not calibrated p-values.',
                             'Injected signals use the fitted TESS point-source PRF and do not calibrate PRF model error or unresolved blends.',
                             'A single positive PRF plus a background plane cannot represent an image-motion dipole.',
                             'Source positions are restricted to the 9x9 cutout; boundary fits are not trustworthy localizations.'])
    # Fractional response in each pixel and temporal centroids provide diagnostics.
    frac=np.divide(diff,reference,out=np.full((9,9),np.nan),where=reference>max(10.,reference.max()*.02))*1e6
    np.savez_compressed(OUT/(key+'.npz'),reference=reference,difference=diff,model=observed['model'],
                        residual=diff-observed['model'],fractional_ppm=frac,noise=noise*noise_factor,
                        reference_pixel=ref['xy'],difference_pixel=observed['xy'],catalogue_pixel=xy,
                        mock_offsets=offsets,sky_matrix=J)
    dump(cache,result);plot_event(result)
    print(key,'offset',np.round(observed_sky,2),'rank',round(radial_tail,3),'mock95',round(result['mock_radial_95_arcsec'],2),flush=True)
    return result


def plot_event(r):
    with np.load(OUT/(r['event_id']+'.npz')) as z:a=dict(z)
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    lim=max(1.,np.nanpercentile(abs(a['difference']),98))
    for ax,name in zip(axes.flat[:4],['reference','difference','model','residual']):
        array=a[name]
        if name=='reference':im=ax.imshow(np.log10(np.maximum(array+1,1)),origin='lower',cmap='viridis')
        else:im=ax.imshow(array,origin='lower',cmap='RdBu_r',vmin=-lim,vmax=lim)
        ax.plot(*a['reference_pixel'],'+',color='lime',ms=10,mew=2)
        ax.plot(*a['difference_pixel'],'x',color='k',ms=8,mew=2)
        ax.set_title(name.replace('_',' '));fig.colorbar(im,ax=ax,shrink=.75)
    ax=axes[1,1];scale=np.nanpercentile(abs(a['fractional_ppm']),90)
    im=ax.imshow(a['fractional_ppm'],origin='lower',cmap='RdBu_r',vmin=-scale,vmax=scale)
    ax.set_title('Per-pixel signed fractional change (ppm)');fig.colorbar(im,ax=ax,shrink=.75)
    ax=axes[1,2];m=a['mock_offsets'];ax.scatter(m[:,0],m[:,1],s=13,alpha=.45,label='67 same-sector mocks')
    ax.scatter(*r['offset_arcsec'],s=90,marker='^',color='C3',label='Observed event')
    ax.axhline(0,color='.6',lw=.6);ax.axvline(0,color='.6',lw=.6)
    ax.set(xlabel='East offset (arcsec)',ylabel='North offset (arcsec)');ax.legend(fontsize=8);ax.set_aspect('equal',adjustable='datalim')
    fig.suptitle(f"TIC 272090787 / {r['kind']} / S{r['sector']}: PRF difference centroid\nOffset {r['offset_radius_pixel']:.2f} pixels; empirical radial tail {r['empirical_radial_tail_fraction']:.3f}; model reduced chi2 {r['difference_reduced_chi2']:.1f}",fontsize=11)
    fig.savefig(OUT/(r['event_id']+'.png'),dpi=135);plt.close(fig)


def summarize(rows):
    groups={'blind_primary':[r for r in rows if r['kind']=='primary' and r['blind']],
            'all_primary':[r for r in rows if r['kind']=='primary'],
            'spoc_secondary':[r for r in rows if r['kind']=='secondary' and r['sector'] in [11,34,37,66]],
            'all_secondary':[r for r in rows if r['kind']=='secondary']}
    rng=np.random.default_rng(272090787);combined={}
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for ax,kind in zip(axes,['primary','secondary']):
        subset=[r for r in rows if r['kind']==kind]
        colors=plt.cm.tab10(np.linspace(0,1,len(subset)))
        for r,color in zip(subset,colors):
            m=np.array([[m['east_arcsec'],m['north_arcsec']] for m in r['mocks']])
            ax.scatter(m[:,0],m[:,1],s=10,color=color,alpha=.18)
            ax.scatter(*r['offset_arcsec'],marker='^',s=75,color=color,edgecolor='k',lw=.4,label=f"S{r['sector']}")
        ax.axhline(0,color='.4',lw=.7);ax.axvline(0,color='.4',lw=.7)
        ax.set(xlabel='East offset (arcsec)',ylabel='North offset (arcsec)',title=kind.capitalize())
        ax.set_aspect('equal',adjustable='datalim');ax.legend(fontsize=8,ncols=2)
    for name,group in groups.items():
        if not group:continue
        observed=np.mean([r['offset_arcsec'] for r in group],axis=0)
        simulations=np.zeros((5000,2))
        for r in group:
            m=np.array([[m['east_arcsec'],m['north_arcsec']] for m in r['mocks']]);simulations+=m[rng.integers(len(m),size=5000)]/len(group)
        center=np.median(simulations,axis=0);rad=np.linalg.norm(simulations-center,axis=1)
        combined[name]=dict(sectors=[r['sector'] for r in group],mean_offset_arcsec=observed.tolist(),
                            mock_mean_median_arcsec=center.tolist(),mock_mean_std_arcsec=np.std(simulations,axis=0).tolist(),
                            mock_mean_radius95_arcsec=float(np.quantile(rad,.95)),
                            empirical_radial_tail_fraction=float((1+(rad>=np.linalg.norm(observed-center)).sum())/5001),
                            note='Unweighted mean, as a descriptive comparison; bootstrap draws do not create new independent trials.')
    fig.suptitle('TIC 272090787: observed difference centroids (triangles) and injected signals (dots)')
    fig.savefig(OUT/'centroid_offsets.png',dpi=160);plt.close(fig)
    fields=['event_id','kind','sector','blind','center','offset_radius_pixel','difference_fraction_ppm','formal_amplitude_snr','difference_reduced_chi2','empirical_radial_tail_fraction','mock_radial_95_arcsec','fit_boundary','mock_boundary_fraction']
    write_csv(OUT/'centroid_summary.csv',[{k:r[k] for k in fields}|dict(east_arcsec=r['offset_arcsec'][0],north_arcsec=r['offset_arcsec'][1]) for r in rows])
    dump(OUT/'summary.json',dict(method_reference=PAPER,events=len(rows),mocks_per_event=NMOCK,groups=combined,
                                note='Empirical ranks quantify localization consistency only. They are not false-alarm probabilities for an astrophysical pulse/eclipsing companion.'))
    print(json.dumps(combined,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--sector',type=int);args=parser.parse_args()
    OUT.mkdir(exist_ok=True);rows=[]
    for e in events():
        if args.sector is None or e['sector']==args.sector:rows.append(run_event(e))
    if args.sector is None:summarize(rows)

if __name__=='__main__':main()

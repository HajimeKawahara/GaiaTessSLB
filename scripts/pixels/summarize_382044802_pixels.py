"""Combine the retained sector difference images in sky coordinates.

Profile a common pulse fraction and per-sector background planes. All sectors
are kept; no S/N or observed-centroid cut is used. Localization uncertainty is
compared with 67 sector-matched injection trials, not a Gaussian detection FAP.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from astropy.coordinates import SkyCoord
from astropy import units as u
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT, RAW
from scripts.common.pulse_search import write_csv
from scripts.pixels.inspect_382044802_pixels import OUT, BASE, get_prf, INJECTION_PPM, NMOCK, RA, DEC, dump


class JointImages:
    def __init__(self,records,motion=False):
        self.records=records;self.arrays=[];self.prfs=[];self.qr=[];self.invj=[]
        yy,xx=np.indices((9,9));plane=np.column_stack([np.ones(81),(xx.ravel()-4)/4,(yy.ravel()-4)/4])
        for r in records:
            with np.load(OUT/f"s{r['sector']:04d}.npz") as z:a=dict(z)
            prf,_,_=get_prf(r['camera'],r['ccd'],r['sector'],r['detector_column'],r['detector_row'])
            B=plane
            if motion:
                dy,dx=np.gradient(a['reference']);B=np.column_stack([plane,dx.ravel(),dy.ravel()])
            Q=np.linalg.qr(B/a['noise'].ravel()[:,None],mode='reduced')[0]
            self.arrays.append(a);self.prfs.append(prf);self.qr.append(Q);self.invj.append(np.linalg.inv(a['sky_matrix']))
        self.grid=np.array([(x,y) for y in [-42.,-21.,0.,21.,42.] for x in [-42.,-21.,0.,21.,42.]])
        self.G=np.array([self.templates(xy) for xy in self.grid])

    def project(self,j,y):
        Q=self.qr[j];return y-Q@(Q.T@y)

    def templates(self,sky):
        result=[]
        for j,(r,a,prf,J) in enumerate(zip(self.records,self.arrays,self.prfs,self.invj)):
            xy=np.array(r['reference_pixel'])+J@sky
            p=r['reference_amplitude']*prf.locate(*xy,(9,9)).ravel()/a['noise'].ravel()
            result.append(self.project(j,p))
        return np.array(result)

    def data(self,trial=None):
        images=[a['difference'] if trial is None else a['mock_images'][trial] for a in self.arrays]
        response=np.array([r['template_response'] if trial is None else a['mock_responses'][trial] for r,a in zip(self.records,self.arrays)])
        y=np.array([self.project(j,image.ravel()/a['noise'].ravel()) for j,(image,a) in enumerate(zip(images,self.arrays))])
        return y,response

    def fixed(self,sky,y,response):
        p=self.templates(np.asarray(sky))*response[:,None]
        norm=np.sum(p*p);dot=np.sum(p*y);amp=max(0.,float(dot/norm))
        return dict(peak_fraction_ppm=amp*1e6,formal_amplitude_error_ppm=float(1/np.sqrt(norm)*1e6),
                    chi2=float(np.sum((y-amp*p)**2)))

    def fit(self,trial=None,custom=None):
        y,response=self.data(trial) if custom is None else custom
        G=self.G*response[None,:,None];dots=np.einsum('gij,ij->g',G,y)
        scores=np.maximum(dots,0)**2/np.sum(G*G,axis=(1,2));start=self.grid[np.argmax(scores)]
        def loss(sky):return self.fixed(sky,y,response)['chi2']
        fits=[minimize(loss,x,method='L-BFGS-B',bounds=[(-42.,42.)]*2,
                       options={'eps':1e-3,'ftol':1e-12,'gtol':1e-6,'maxiter':100}) for x in [start,np.zeros(2)]]
        best=min(fits,key=lambda r:r.fun)
        if not best.success:
            other=minimize(loss,best.x,method='Powell',bounds=[(-42.,42.)]*2,
                           options={'xtol':1e-6,'ftol':1e-12,'maxiter':150})
            if other.fun<=best.fun+1e-6:best=other
        return dict(offset_arcsec=best.x.tolist(),fit_success=bool(best.success),
                    fit_boundary=bool(np.any(abs(best.x)>41.9)),**self.fixed(best.x,y,response))


def evaluate_group(name,records):
    model=JointImages(records);observed=model.fit();trials=[]
    for trial in range(NMOCK):
        trials.append(model.fit(trial))
        if (trial+1)%20==0:print('JOINT',name,'mock',trial+1,flush=True)
    offsets=np.array([r['offset_arcsec'] for r in trials]);mid=np.median(offsets,axis=0)
    radius=np.linalg.norm(offsets-mid,axis=1);observed_radius=np.linalg.norm(np.array(observed['offset_arcsec'])-mid)
    y,response=model.data();on_target=model.fixed([0,0],y,response)
    result=dict(sectors=[r['sector'] for r in records],event_count=sum(r['event_count'] for r in records),
                observed=observed,fixed_reference_centroid=on_target,mock_count=NMOCK,injection_peak_ppm=INJECTION_PPM,
                mock_median_offset_arcsec=mid.tolist(),mock_offset_covariance_arcsec2=np.cov(offsets.T).tolist(),
                mock_radius95_arcsec=float(np.quantile(radius,.95)),
                observed_radius_from_mock_median_arcsec=float(observed_radius),
                empirical_radial_tail_fraction=float((1+np.sum(radius>=observed_radius))/(NMOCK+1)),
                mock_boundary_fraction=float(np.mean([r['fit_boundary'] for r in trials])),
                mock_failed_fraction=float(np.mean([not r['fit_success'] for r in trials])),mocks=trials)
    np.savez_compressed(OUT/f'joint_{name}_mocks.npz',offsets_arcsec=offsets,
                        peak_fraction_ppm=np.array([r['peak_fraction_ppm'] for r in trials]))
    # Check the sky-coordinate mapping with a noiseless displaced source across
    # independently rotated detector images (different PRFs in different sectors).
    displaced=np.array([12.,-8.]);truth=model.templates(displaced)*response[:,None]*INJECTION_PPM*1e-6
    recovered=model.fit(custom=(truth,response));error=np.linalg.norm(np.array(recovered['offset_arcsec'])-displaced)
    assert error<.02,(name,error)
    result['coordinate_injection_check']=dict(injected_arcsec=displaced.tolist(),recovered_arcsec=recovered['offset_arcsec'],error_arcsec=float(error))
    if name=='all':
        motion=JointImages(records,motion=True);my,mr=motion.data()
        result['fixed_target_with_motion_templates']=motion.fixed([0,0],my,mr)
        result['motion_template_scope']='Two reference-image gradients per sector, plus planar backgrounds. Fixed source position only; this is a sensitivity check, not a second localization or detection significance.'
    print('JOINT RESULT',name,'offset',observed['offset_arcsec'],'mock95',result['mock_radius95_arcsec'],'tail',result['empirical_radial_tail_fraction'],flush=True)
    return result


def plots(records,groups,neighbors):
    fig,axes=plt.subplots(2,2,figsize=(12,10),layout='constrained')
    ax=axes[0,0]
    for r in records:
        m=np.array([[v['east_arcsec'],v['north_arcsec']] for v in r['mocks']]);err=np.std(m,axis=0,ddof=1)
        ax.errorbar(*r['offset_arcsec'],xerr=err[0],yerr=err[1],fmt='o',ms=3,alpha=.55)
        ax.annotate(str(r['sector']),r['offset_arcsec'],fontsize=7)
    ax.axhline(0,color='.6',lw=.5);ax.axvline(0,color='.6',lw=.5)
    ax.set(xlabel='East offset (arcsec)',ylabel='North offset (arcsec)',title='Sector PRF offsets; mock scatter (1 SD)')
    ax=axes[0,1]
    for name,color in [('all','C0'),('early','C1'),('late','C2')]:
        g=groups[name];xy=np.array([r['offset_arcsec'] for r in g['mocks']]);ax.scatter(xy[:,0],xy[:,1],s=12,alpha=.22,color=color)
        ax.scatter(*g['observed']['offset_arcsec'],marker='^',s=75,color=color,label=f'{name}: observed')
    ax.plot(0,0,'k+',ms=12);ax.legend(fontsize=8);ax.set_aspect('equal',adjustable='datalim')
    ax.set(xlabel='East offset (arcsec)',ylabel='North offset (arcsec)',title='Common sky position: data and injections')
    ax=axes[1,0];sectors=np.array([r['sector'] for r in records]);peak=np.array([r['peak_fraction_ppm'] for r in records])
    ax.plot(sectors,peak,'o',ms=4);ax.axhline(INJECTION_PPM,color='C1',label='PDCSAP injection amplitude');ax.legend(fontsize=8)
    ax.set(xlabel='TESS sector',ylabel='PRF pulse peak (ppm)',title='All image stacks; no S/N or offset cut')
    ax=axes[1,1];ax.plot(0,0,'r*',ms=14,label='TIC 382044802')
    for n in neighbors:
        if n['source_id']=='4763604543604790272':continue
        if n['separation_arcsec']>90:continue
        ax.scatter(n['east_arcsec'],n['north_arcsec'],s=max(8,100*10**(-.15*(n['g_mag']-12))),facecolors='none',edgecolors='0.4')
        if n['separation_arcsec']<60:ax.annotate(f"G={n['g_mag']:.1f}",(n['east_arcsec'],n['north_arcsec']),fontsize=7)
    g=groups['all'];ax.add_patch(plt.Circle(g['observed']['offset_arcsec'],g['mock_radius95_arcsec'],fill=False,color='C0',label='Mock radial 95% scale'))
    ax.legend(fontsize=8);ax.set_aspect('equal');ax.set(xlim=(-70,70),ylim=(-70,70),xlabel='East (arcsec)',ylabel='North (arcsec)',title='Gaia DR4 field (reference epoch 2017.5)')
    fig.suptitle('TIC 382044802: difference-image / PRF localization; empirical diagnostics, not a false-alarm probability')
    fig.savefig(OUT/'centroid_offsets.png',dpi=170);fig.savefig(OUT/'centroid_offsets.pdf');plt.close(fig)
    n=len(records);fig,axes=plt.subplots(int(np.ceil(n/6)),6,figsize=(15,2.55*int(np.ceil(n/6))),layout='constrained')
    for ax,r in zip(axes.flat,records):
        with np.load(OUT/f"s{r['sector']:04d}.npz") as z:a=dict(z)
        limit=max(1e-8,float(np.percentile(abs(a['difference']),98)))
        ax.imshow(a['difference'],origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.plot(*r['reference_pixel'],'+',color='lime',ms=10,mew=2);ax.plot(*r['difference_pixel'],'kx',ms=7)
        ax.set_title(f"S{r['sector']} / {r['event_count']} pulse(s)",fontsize=9);ax.set_xticks([]);ax.set_yticks([])
    for ax in list(axes.flat)[n:]:ax.axis('off')
    fig.suptitle('All retained sector difference images: reference (+), positive PRF centroid (x)')
    fig.savefig(OUT/'difference_montage.png',dpi=145);plt.close(fig)


def main():
    run=json.loads((OUT/'run_summary.json').read_text())
    if run['failures']:raise RuntimeError('Incomplete sector analysis: '+str(run['failures']))
    records=[json.loads(p.read_text()) for p in sorted(OUT.glob('s[0-9][0-9][0-9][0-9].json'))]
    records=[r for r in records if r['event_count']]
    assert sum(r['event_count'] for r in records)==run['events']
    groups={}
    for name,subset in [('all',records),('early',[r for r in records if r['sector']<60]),('late',[r for r in records if r['sector']>=60])]:
        groups[name]=evaluate_group(name,subset)
        dump(OUT/'joint_partial.json',groups)
    neighbors=[];target=SkyCoord(RA*u.deg,DEC*u.deg)
    for r in csv.DictReader((RAW/'candidate_382044802_pixel_neighbors.csv').open()):
        pos=SkyCoord(float(r['ra'])*u.deg,float(r['dec'])*u.deg);east,north=target.spherical_offsets_to(pos)
        neighbors.append(dict(source_id=r['source_id'],g_mag=float(r['phot_g_mean_mag']),
                              separation_arcsec=float(target.separation(pos).arcsec),east_arcsec=float(east.arcsec),north_arcsec=float(north.arcsec)))
    write_csv(OUT/'neighbors.csv',neighbors)
    columns=['sector','event_count','offset_radius_pixels','peak_fraction_ppm','formal_amplitude_snr','reduced_chi2','empirical_radial_tail_fraction','mock_radius95_arcsec','fit_boundary','fit_success']
    write_csv(OUT/'centroid_summary.csv',[{k:r[k] for k in columns}|dict(east_arcsec=r['offset_arcsec'][0],north_arcsec=r['offset_arcsec'][1]) for r in records])
    write_csv(OUT/'event_summary.csv',[e for r in records for e in r['events']])
    summary=dict(source_id='4763604543604790272',tic_id='382044802',sector_count=len(records),event_count=run['events'],excluded=run['excluded'],
        groups=groups,nearest_other_gaia_source=min((n for n in neighbors if n['source_id']!='4763604543604790272'),key=lambda n:n['separation_arcsec']),
        method='Kawahara et al. 2018 Appendix A.1, adapted to TESS: symmetric adjacent baselines, PRF centroids and 67 real-pixel injection stacks per sector. Full-image combination profiles a common positive pulse fraction and per-sector planar backgrounds.',
        selection='All coverage-selected events with complete quality-zero image windows; no amplitude, S/N, observed-centroid or residual cut.',
        limitations=['Mock trial windows can overlap across trials; empirical ranks are localization diagnostics, not calibrated detection p-values.',
          'Injection at the fitted reference PRF does not calibrate PRF model error, common detector systematics or unresolved blends.',
          'The joint fit assumes a common relative pulse amplitude and diagonal formal pixel errors; injections preserve real image structure but do not certify that noise model.',
          'The Gaia field uses G < 20.5 within 180 arcsec; absent catalogue entries and unresolved sources are not excluded.',
          'On-target localization does not establish self-lensing, companion type or novelty.'],
        code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('scripts/pixels/inspect_382044802_pixels.py'),Path(__file__).relative_to(ROOT),Path('scripts/pixels/inspect_prf_centroids.py')]})
    dump(OUT/'summary.json',summary);plots(records,groups,neighbors)
    print('COMPLETE',summary['event_count'],'events',summary['sector_count'],'sectors',flush=True)


if __name__=='__main__':main()

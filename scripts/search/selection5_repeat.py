"""Evaluate the TIC 52869343 periodic trigger at its measured TESS ephemeris."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from scipy.optimize import least_squares
from scripts.search.selection5_run import OUT, paths
from scripts.search.selection4_parent import read, ROOT, dump, sha
from scripts.search.selection3_review import write_table, clean
from scripts.search.expand_compact import mass_root
from scripts.common.pulse_search import PROCESSED, fit_pulse, bin_series, template
from scripts.pixels import pixel_vet as pv
from scripts.fitting import fetch_candidate_epochs as get

SID='5583084926455785728'
DEST=OUT/'followup'/SID
ROW=next(r for r in read(OUT/'targets.csv') if r['source_id']==SID)
EVENT=json.loads((OUT/'screen/targets'/(SID+'.json')).read_text())['periodic']
P=EVENT['period_days']
T0=EVENT['center_btjd']
W=EVENT['duration_days']
M=float(ROW['primary_mass_msun'])
R=float(ROW['primary_radius_rsun'])


def rv_fit():
    rows=read(DEST/'epoch_rv.csv')
    t,v,s=np.array([[float(r[k]) for k in ['obs_time_rv','radial_velocity','radial_velocity_error']]
                    for r in rows if r['rv_validity_flag']=='true' and r['rv_invalid_reason']=='0'
                    and float(r['radial_velocity_error'])>0]).T
    t=Time(2455197.5,t,format='jd',scale='tcb').tdb.jd-2457000
    def residual(x):
        gamma,k,tc,p=x
        return (v-gamma+k*np.sin(2*np.pi*(t-tc)/p))/s
    fit=least_squares(residual,[-14,62,T0,P],x_scale='jac')
    gamma,k,tc,p=fit.x
    cov=np.linalg.inv(fit.jac.T@fit.jac)
    forced=least_squares(lambda a:residual([*a,T0,P]),[gamma,k])
    f=1.036149e-7*p*k**3
    m2=mass_root(np.array([f]),np.array([M]))[0]
    a=((M+m2)*(p/365.25)**2)**(1/3)
    duration=p/np.pi*np.arcsin(R*.00465047/a)
    write_table(DEST/'rv_fit.csv',[dict(btjd=tt,rv_kms=vv,err_kms=ss,residual_kms=rr*ss)
                                    for tt,vv,ss,rr in zip(t,v,s,fit.fun)])
    return dict(rows=len(rows),used=len(t),circular=True,parameters=['gamma_kms','K1_kms','Tconj_btjd','P_days'],
                values=fit.x.tolist(),errors=np.sqrt(np.diag(cov)).tolist(),covariance=cov.tolist(),
                chi2=fit.fun@fit.fun,dof=len(t)-4,tess_fixed_chi2=forced.fun@forced.fun,tess_fixed_dof=len(t)-2,
                mass_function_msun=f,primary_mass_msun=M,minimum_mass_msun=m2,axis_au=a,
                central_duration_days=duration,uniform_point_peak_ppm=3650.5*m2*a/R**2)


def astrometry():
    tab=Table.read(DEST/'epoch_astrometry.vot',format='votable')
    ccd=[]
    for i,r in enumerate(tab):
        for h in range(1,10):
            vals=[r[k][h] for k in ['obs_time_tcb','scan_pos_angle','centroid_pos_al','centroid_pos_error_al']]
            if not r['used_by_agis_al'][h] or not np.all(np.isfinite(vals)) or vals[3]<=0:continue
            ccd.append((i,(int(vals[0])+int(r['obs_time_bary_corr']))/86400e9,*vals[1:],r['parallax_factor_al']))
    fov,ns,angle,y,sig,pf=np.array(ccd).T
    t=Time(2455197.5,ns,format='jd',scale='tcb').tdb.jd-2457000
    tim=(t-900)/365.25
    sa=np.sin(np.deg2rad(angle));ca=np.cos(np.deg2rad(angle))
    u=2*np.pi*(t-T0)/P
    X=np.column_stack([sa,ca,tim*sa,tim*ca,pf,np.sin(u)*sa,np.sin(u)*ca,np.cos(u)*sa,np.cos(u)*ca])
    def solve(idx):
        return np.linalg.lstsq(X[idx]/sig[idx,None],y[idx]/sig[idx],rcond=None)[0]
    def derive(b):
        orbit=b[5:].reshape(2,2)
        a=np.linalg.svd(orbit,compute_uv=False)[0]
        return np.array([a,np.degrees(np.arccos(np.clip(np.linalg.det(orbit)/a**2,-1,1))),b[4]])
    indices=np.arange(len(y))
    b=solve(indices)
    groups=[indices[fov==i] for i in np.unique(fov)]
    rng=np.random.default_rng(20261219)
    samples=np.array([derive(solve(np.concatenate([groups[k] for k in rng.integers(len(groups),size=len(groups))])))
                      for _ in range(1500)])
    return dict(downloaded=len(tab),used_transits=len(groups),af_ccds=len(y),parameters=['a0_mas','i_deg','plx_mas'],
                values=derive(b).tolist(),cluster_bootstrap_sd=np.std(samples,axis=0).tolist(),
                residual_rms_sigma=np.std((y-X@b)/sig),coefficients=b.tolist(),
                scope='Along-scan linear circular orbit at fixed TESS period. Transit-level bootstrap. No Gaia calibration refit.')


def get_pixels(path,sid=SID,t0=T0,p=P,w=W,tic=EVENT['tic_id']):
    item=json.loads(path.read_text())
    if not item['complete']:return
    m=item['sector']
    with np.load(PROCESSED/(m['label']+'.npz')) as d:t=d['time']
    for n in np.unique(np.rint((t-t0)/p).astype(int)):
        tc=t0+n*p
        if np.min(abs(t-tc))>w/2:continue
        s=m['sector']
        pv.inspect(dict(source_id=sid,tic_id=tic,sector=s,center_btjd=tc,duration_days=w,
                        event_id=f'{sid}_s{s:04d}_n{n:03d}'))


def images(folder=None,cadence=1/48):
    files={}
    for f in sorted((folder or pv.PIX).glob('*_s*.json')):
        r=json.loads(f.read_text())
        files[r['sector']]=r
    series=[]
    for s,r in files.items():
        with fits.open(ROOT/r['cutout_path']) as h:
            d=h[1].data
            good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&np.all(np.isfinite(d['FLUX']),axis=(1,2))
            good &= np.any(d['FLUX']!=0,axis=(1,2))
            t=d['TIME'][good].astype(float)
            y=d['FLUX'][good].astype(float)
        yy,xx=np.indices(y.shape[1:])
        x0,y0=r['target_pixel']
        radius=np.hypot(xx-x0,yy-y0)
        bg=np.median(y[:,radius>3],axis=1)
        y-=bg[:,None,None]
        arrays={}
        for a in (1.1,1.6,2.1):
            ap=y[:,radius<a].sum(axis=1)
            arrays[str(a)]=ap/np.median(ap)-1
        bt,data=bin_series(t,arrays,cadence)
        series.append((s,bt,data))
    return series


def measure(series,width,shift=0.,radius='1.6',p=P,epoch=T0,cadence=1/48):
    results=[]
    for sector,t,d in series:
        for n in np.unique(np.rint((t-epoch-shift)/p).astype(int)):
            tc=epoch+shift+n*p
            row=fit_pulse(t,d[radius],tc,width,bin_days=cadence)
            if not row:continue
            results.append(dict(sector=sector,cycle=int(n),center=tc,height=row['amplitude_ppm'],
                                error=row['error_ppm'],baseline=row['baseline'].tolist()))
    return results


def stack(rows):
    a=np.array([r['height'] for r in rows])
    w=np.array([r['error']**-2 for r in rows])
    if not len(a):return dict(n=0)
    mean=np.average(a,weights=w)
    return dict(n=len(a),positive=int((a>0).sum()),height=mean,error=w.sum()**-.5,
                snr=mean*np.sqrt(w.sum()),chi2=np.sum(w*(a-mean)**2))


def photometry(series,central):
    windows=measure(series,central)
    write_table(DEST/'cycles.csv',windows)
    diagnostics={}
    for name,width in [('central',central),('survey',W),('nominal',float(ROW['duration_days']))]:
        rows=measure(series,width)
        diagnostics[name]=dict(hours=24*width,full=stack(rows),
            early=stack([r for r in rows if r['sector']<100]),late=stack([r for r in rows if r['sector']>=100]),
            other=stack(sorted(rows,key=lambda r:r['height']/r['error'])[:-1]),
            secondary_circular=stack(measure(series,width,P/2)),
            apertures={a:stack(measure(series,width,radius=a)) for a in ['1.1','2.1']})
    tests=[dict(offset_days=shift,**stack(measure(series,central,shift))) for shift in np.arange(-P/2,P/2,.04)
           if abs(shift)>.35]
    write_table(DEST/'other_phases.csv',tests)
    snr=np.array([r['snr'] for r in tests if r['n']>=6])
    diagnostics['off_phase']=dict(n=len(snr),sigma=snr.std(),mad_sigma=1.4826*np.median(abs(snr-np.median(snr))),max=snr.max(),min=snr.min(),
        above=int((snr>=diagnostics['central']['full']['snr']).sum()),
        scope='Correlated trial phases at fixed period and width. Not a survey false-alarm probability.')
    return diagnostics


def run():
    pv.PIX=DEST/'pixels'
    pv.PIX.mkdir(parents=True,exist_ok=True)
    get.SID=SID
    get.OUT=get.RAWOUT=DEST
    for args in [('epoch_rv','EPOCH_PARAMETERS_RVS_SINGLE','CSV'),('epoch_astrometry','EPOCH_ASTROMETRY','VOTABLE')]:
        assert get.fetch(*args)['complete']
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(get_pixels,(OUT/'sectors').glob(SID+'_s*.json')))
    rv=rv_fit()
    result=dict(source_id=SID,tic_id=EVENT['tic_id'],period_days=P,epoch_btjd=T0,rv=rv,astrometry=astrometry(),
                photometry=photometry(images(),rv['central_duration_days']),
                scope='Exploratory re-extraction of the discovery exposures. Circular orbit, adopted FLAME primary, no joint fit.')
    dump(DEST/'diagnostics.json',clean(result))
    print(result['photometry']['central'],result['photometry']['off_phase'])


if __name__=='__main__':
    run()

"""Gaia DR4 epoch-RV orbit checks for TIC 272090787.

obs_time_rv already includes the Roemer correction: add JD 2455197.5 and
convert TCB to TDB, without applying obs_time_bary_corr again. Published RVs
already include barycentric and pipeline systematic corrections.
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar,least_squares,brentq
from scipy.signal import find_peaks
from astropy import constants as const
from astropy.time import Time
from astropy.timeseries import LombScargle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT
from scripts.common.pulse_search import write_csv

BASE=ROOT/'results/full_sample/candidate_272090787'
OUT=BASE/'epoch_rv'
EP=1488.7621670007884
PHOT_PERIOD=79.60225038873266
DOC='https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_parameters_single.html'


def model(x,time,eccentric=False):
    period,longitude,amp,gamma=x[:4]
    lam=2*np.pi*(time-EP)/period+longitude
    if not eccentric:return gamma+amp*np.cos(lam)
    h,k=x[4:];ecc=np.hypot(h,k);omega=np.arctan2(k,h);mean=lam-omega;E=mean.copy()
    for _ in range(12):E-=(E-ecc*np.sin(E)-mean)/(1-ecc*np.cos(E))
    nu=2*np.arctan2(np.sqrt(1+ecc)*np.sin(E/2),np.sqrt(1-ecc)*np.cos(E/2))
    return gamma+amp*(np.cos(nu+omega)+h)


def linear_fit(period,t,y,error):
    phi=2*np.pi*(t-EP)/period;X=np.column_stack([np.ones(len(t)),np.sin(phi),np.cos(phi)])
    b=np.linalg.lstsq(X/error[:,None],y/error,rcond=None)[0]
    x=np.array([period,np.arctan2(-b[1],b[2]),np.hypot(b[1],b[2]),b[0]])
    chi=float(np.sum(((y-X@b)/error)**2))
    return x,chi


def orbit_fit(t,y,error,start,eccentric=False):
    lower=[78.5,-10,0,-100];upper=[80.5,10,100,150]
    if eccentric:lower += [-.6,-.6];upper += [.6,.6]
    fit=least_squares(lambda x:(y-model(x,t,eccentric))/error,start,bounds=(lower,upper),
                      xtol=1e-10,ftol=1e-10,gtol=1e-10)
    if not fit.success:raise RuntimeError('RV least-squares fit failed')
    chi=float(fit.fun@fit.fun);dof=len(t)-len(start)
    covariance=np.linalg.inv(fit.jac.T@fit.jac)*max(1.,chi/dof)
    return fit.x,dict(parameters=fit.x.tolist(),errors=np.sqrt(np.diag(covariance)).tolist(),covariance=covariance.tolist(),
                      chi2=chi,dof=dof,reduced_chi2=chi/dof,bic=chi+len(start)*np.log(len(t)),
                      residual_rms_kms=float(np.std(y-model(fit.x,t,eccentric))),success=bool(fit.success))


def conjunctions(x):
    period,longitude=x[:2];h,k=x[4:] if len(x)>4 else (0.,0.)
    e=np.hypot(h,k);omega=np.arctan2(k,h);nu=np.array([np.pi/2,3*np.pi/2])-omega
    E=2*np.arctan2(np.sqrt(1-e)*np.sin(nu/2),np.sqrt(1+e)*np.cos(nu/2));lam=E-e*np.sin(E)+omega
    shift=((lam[0]-longitude+np.pi)%(2*np.pi)-np.pi)*period/(2*np.pi)
    separation=(lam[1]-lam[0])%(2*np.pi)*period/(2*np.pi)
    return dict(primary_epoch_btjd=EP+shift,primary_offset_days=shift,secondary_epoch_btjd=EP+shift+separation,
                secondary_phase_on_tess_ephemeris=(shift+separation)/PHOT_PERIOD)


def mass_function(x):
    e=np.hypot(*x[4:]) if len(x)>4 else 0.
    return float(x[0]*86400*(x[2]*1000)**3*(1-e*e)**1.5/(2*np.pi*const.G.value*const.M_sun.value))


def companion_mass(f,m1,inc):
    return brentq(lambda m:m**3*np.sin(np.deg2rad(inc))**3/(m1+m)**2-f,.001,5.)


def quantiles(a):
    q=np.quantile(a,[.16,.5,.84]);return dict(p16=float(q[0]),median=float(q[1]),p84=float(q[2]))


def main():
    OUT.mkdir(exist_ok=True)
    raw=list(csv.DictReader((ROOT/'data/raw/candidate_272090787_rv/single.response').open()))
    rows=[r for r in raw if r['rv_validity_flag'].lower()=='true' and np.isfinite(float(r['radial_velocity'])) and float(r['radial_velocity_error'])>0]
    assert len({r['transit_id'] for r in rows})==len(rows)
    t=Time(np.array([float(r['obs_time_rv']) for r in rows])+2455197.5,format='jd',scale='tcb').tdb.jd-2457000
    y=np.array([float(r['radial_velocity']) for r in rows]);error=np.array([float(r['radial_velocity_error']) for r in rows])
    blended=np.array([bool(int(r['radial_velocity_status'])&((1<<55)|(1<<56))) for r in rows])
    ls=LombScargle(t,y,error);frequency,power=ls.autopower(minimum_frequency=1/2000,maximum_frequency=1,samples_per_peak=10)
    peaks=find_peaks(power)[0];best=peaks[np.argsort(power[peaks])[-8:][::-1]]
    coarse_period=1/frequency[np.argmax(power)]
    assert 78.5<coarse_period<80.5
    p=minimize_scalar(lambda p:linear_fit(p,t,y,error)[1],bounds=(78.5,80.5),method='bounded').x
    start,_=linear_fit(p,t,y,error);circle,cr=orbit_fit(t,y,error,start)
    elliptic,er=orbit_fit(t,y,error,np.r_[circle,.001,.001],True)
    fixed=[]
    for label,period in [('TESS',PHOT_PERIOD),('Gaia_astrometry',79.56693599625054)]:
        x,chi=linear_fit(period,t,y,error)
        fixed.append(dict(label=label,period_days=period,chi2=chi,dof=len(t)-3,parameters=x.tolist(),conjunctions=conjunctions(x)))
    sensitivity=[]
    for label,mask in [('without_deblended_or_reblended',~blended),('without_nonzero_outlier_status',np.array([int(r['outlier_status'])==0 for r in rows]))]:
        x,result=orbit_fit(t[mask],y[mask],error[mask],circle)
        sensitivity.append(dict(label=label,n=int(mask.sum()),**result))
    rng=np.random.default_rng(272090787);draws=[];eccdraws=[]
    noise_scale=np.sqrt(max(1.,cr['reduced_chi2']))
    for j in range(500):
        simulated=model(circle,t)+rng.normal(0,error*noise_scale)
        x,_=orbit_fit(t,simulated,error,circle);draws.append(x)
        simulated_e=model(elliptic,t,True)+rng.normal(0,error*noise_scale)
        xe,_=orbit_fit(t,simulated_e,error,elliptic,True);eccdraws.append(xe)
    draws=np.array(draws);eccdraws=np.array(eccdraws)
    star=json.loads((BASE/'star_parameters.json').read_text());m1=star['gaia']['mass_flame'];incl=star['orbit']['inclination']
    functions=np.array([mass_function(x) for x in draws]);m_fixed=np.array([companion_mass(f,m1,incl) for f in functions])
    m1_draw=np.maximum(.1,rng.normal(m1,.15*m1,len(draws)));i_draw=rng.normal(incl,star['orbit']['inclination_error'],len(draws))
    m_systematic=np.array([companion_mass(f,m,i) for f,m,i in zip(functions,m1_draw,i_draw)])
    con=[conjunctions(x) for x in draws];econ=[conjunctions(x) for x in eccdraws]
    a1=circle[2]*circle[0]*86400/(2*np.pi)/const.au.to('km').value/np.sin(np.deg2rad(incl))
    gaia_a0=star['orbit']['semi_major_axis']/(star['gaia']['parallax']-star['gaia']['tentative_parallax_bias'])
    summary=dict(source_id='5213080743808714112',tic_id='272090787',input_epochs=len(raw),valid_epochs=len(rows),
        deblended_or_reblended_epochs=int(blended.sum()),time_span_days=float(np.ptp(t)),
        dates_utc=Time(t[[np.argmin(t),np.argmax(t)]]+2457000,format='jd',scale='tdb').utc.isot.tolist(),
        rv_range_kms=[float(y.min()),float(y.max())],median_epoch_error_kms=float(np.median(error)),
        time_handling='obs_time_rv + 2455197.5 is already barycentric JD(TCB); convert TCB to TDB. Do not add the Roemer correction again.',
        rv_handling='Use published calibrated radial_velocity and radial_velocity_error; no second barycentric/systematic correction.',
        datamodel=DOC,periodogram_peaks=[dict(period_days=float(1/frequency[i]),power=float(power[i])) for i in best],
        parameter_order=['period_days','mean_longitude_at_primary_epoch_rad','K_kms','gamma_kms','e_cos_omega','e_sin_omega'],
        circular=cr,eccentric=er,delta_bic_eccentric_minus_circular=er['bic']-cr['bic'],eccentricity_best=float(np.hypot(*elliptic[4:])),
        adopted_model='Circular: the extra eccentricity parameters do not improve the fit enough to justify them.',
        bootstrap_samples=500,bootstrap_parameter_intervals={k:quantiles(draws[:,j]) for j,k in enumerate(['period_days','longitude_rad','K_kms','gamma_kms'])},
        circular_conjunctions=conjunctions(circle),eccentric_conjunctions=conjunctions(elliptic),
        circular_conjunction_intervals={k:quantiles([c[k] for c in con]) for k in con[0]},
        eccentric_conjunction_intervals={k:quantiles([c[k] for c in econ]) for k in econ[0]},
        conjunction_convention='Positive RV is receding. A dark lens in front of the primary corresponds to the primary at its far conjunction and a descending RV crossing for a circular orbit.',
        fixed_period_checks=fixed,quality_sensitivity=sensitivity,mass_function_msun=mass_function(circle),mass_function_interval=quantiles(functions),
        primary_mass_msun=m1,inclination_deg=incl,companion_mass_msun=companion_mass(mass_function(circle),m1,incl),
        companion_mass_fixed_primary_interval=quantiles(m_fixed),companion_mass_with_15pct_primary_mass_floor=quantiles(m_systematic),
        primary_orbit_semimajor_axis_au=float(a1),gaia_photocenter_semimajor_axis_au=gaia_a0,
        limitations=['RV data constrain a mass function, not the companion spectral type.',
                     'The adopted inclination and primary mass are external catalogue estimates; the 15% primary-mass floor is an assumption.',
                     'No joint Gaia astrometric refit or full physical TESS pulse fit was performed.',
                     'Bootstrap uncertainties are conditional on the orbit family and independent Gaussian measurement errors.',
                     'Light-travel delays within the binary and the tiny departure from exactly edge-on conjunction timing are neglected.',
                     'Gaia NSS and these RVs are not fully independent products; no combined formal significance is claimed.'])
    (OUT/'rv_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(OUT/'rv_bootstrap.npz',circular=draws,eccentric=eccdraws,primary_mass=m1_draw,inclination=i_draw,companion_mass=m_systematic)
    write_csv(OUT/'epoch_rv.csv',[dict(source_id=r['source_id'],transit_id=r['transit_id'],obs_time_rv_tcb_jd_offset=r['obs_time_rv'],
        btjd_tdb=float(ti),radial_velocity_kms=float(yi),radial_velocity_error_kms=float(ei),rv_validity_flag=r['rv_validity_flag'],
        radial_velocity_status=r['radial_velocity_status'],outlier_status=r['outlier_status'],deblended_or_reblended=bool(b),
        circular_model_kms=float(mi),residual_kms=float(yi-mi)) for r,ti,yi,ei,b,mi in zip(rows,t,y,error,blended,model(circle,t))])
    fig,axs=plt.subplots(2,2,figsize=(12,7),gridspec_kw={'height_ratios':[3,1]},layout='constrained')
    phase=((t-EP)/PHOT_PERIOD)%1;xf=np.array(fixed[0]['parameters'])
    for mask,color,label in [(~blended,'C0','Other valid transits'),(blended,'C1','Deblended/reblended')]:
        for ax,xx,yy in [(axs[0,0],t,y),(axs[1,0],t,y-model(circle,t)),(axs[0,1],phase,y),(axs[1,1],phase,y-model(xf,t))]:
            ax.errorbar(xx[mask],yy[mask],yerr=error[mask],fmt='o',ms=4,color=color,label=label)
    grid=np.linspace(t.min(),t.max(),10000);axs[0,0].plot(grid,model(circle,grid),color='.6',lw=.6)
    ph=np.linspace(0,1,500);axs[0,1].plot(ph,model(xf,EP+ph*PHOT_PERIOD),color='k',lw=1.2)
    for ax in axs[:,1]:
        ax.axvline(0,color='C3',ls='--',lw=1);ax.axvline(.5,color='C4',ls='--',lw=1)
    axs[0,1].axhline(xf[3],color='.6',ls=':',lw=.8)
    axs[0,0].set(title=f'RV-only circular fit: P = {circle[0]:.5f} d',ylabel='Radial velocity (km/s)');axs[0,0].legend(fontsize=8)
    axs[0,1].set(title='Folded at the TESS period; red = pulse, purple = secondary',ylabel='Radial velocity (km/s)')
    axs[1,0].set(xlabel='BJD(TDB) - 2457000',ylabel='Residual (km/s)');axs[1,1].set(xlabel='TESS orbital phase',ylabel='Residual (km/s)')
    for ax in axs[1]:ax.axhline(0,color='.6',lw=.8)
    fig.suptitle('TIC 272090787 / Gaia DR4 source 5213080743808714112: 40 valid epoch RVs')
    fig.savefig(OUT/'epoch_rv_orbit.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    axes[0].semilogx(1/frequency,power,lw=.7);axes[0].axvline(PHOT_PERIOD,color='C3',ls='--');axes[0].set(xlabel='Period (days)',ylabel='Weighted Lomb-Scargle power',xlim=(1,2000))
    periods=np.linspace(79.48,79.74,501);chis=[linear_fit(p,t,y,error)[1] for p in periods]
    axes[1].plot(periods,np.array(chis)-cr['chi2']);axes[1].axvline(PHOT_PERIOD,color='C3',ls='--',label='TESS');axes[1].axvline(79.56693599625,color='C2',ls='--',label='Gaia astrometry')
    axes[1].set(xlabel='Period (days)',ylabel='Profile delta chi2 (circular RV fit)',ylim=(0,35));axes[1].legend()
    fig.savefig(OUT/'rv_period_search.png',dpi=150);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['circular','eccentric','quality_sensitivity']},indent=2),flush=True)

if __name__=='__main__':main()

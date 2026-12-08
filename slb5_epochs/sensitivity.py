"""Validated posterior transport for spectral and stellar-prior comparisons.

Temperature is transported by holding the companion's TESS luminosity fixed.
The new likelihood is evaluated, and the physical-coordinate Jacobian and
temperature prior are included in importance weights. This is not an HMC run.
"""
import json
import argparse
import numpy as np
import jax
import jax.numpy as jnp
import arviz as az
from .data import OUT,ROOT,load_data,save,sha
from .likelihood import Likelihood
from . import model
from .analyze import batch,quantiles


def luminosity(temp,mass,kind):
    radius=model.core.radius_solar(mass,temp)
    from astropy.constants import G,M_sun,R_sun
    logg=jnp.log10((G*M_sun/R_sun**2).cgs.value*mass/radius**2)
    return radius**2*model.surface_flux(temp,logg,'TESS',kind)


def transport(p,kind):
    target=luminosity(p['t2'],p['m2'],'DA')
    lower=3500.01 if kind=='He' else 3000.01;upper=39999.9
    def step(_,bounds):
        lo,hi=bounds;mid=(lo+hi)/2;less=luminosity(mid,p['m2'],kind)<target
        return jnp.where(less,mid,lo),jnp.where(less,hi,mid)
    lo,hi=jax.lax.fori_loop(0,45,step,(lower,upper));temp=(lo+hi)/2
    fnew=luminosity(temp,p['m2'],kind)
    old_slope=jax.grad(lambda t:luminosity(t,p['m2'],'DA'))(p['t2'])
    new_slope=jax.grad(lambda t:luminosity(t,p['m2'],kind))(temp)
    valid=(target>=luminosity(lower,p['m2'],kind))&(target<=luminosity(upper,p['m2'],kind))&(old_slope>0)&(new_slope>0)
    return dict(temp=temp,log_jacobian=jnp.log(old_slope/new_slope),relative_flux_error=fnew/target-1,valid=valid)


def weight_summary(logw,reff):
    logw=np.asarray(logw);finite=np.isfinite(logw)
    assert finite.any()
    raw=np.where(finite,np.exp(logw-np.max(logw[finite])),0.);raw/=raw.sum()
    lw,k=az.psislw(logw,reff=reff);weight=np.exp(lw);weight/=weight.sum()
    kish=1/np.sum(raw**2);effective=1/np.sum(weight**2)
    return weight,dict(pareto_k=float(k),raw_kish_ess=float(kish),smoothed_kish_ess=float(effective),
        maximum_weight=float(max(weight)),finite_fraction=float(finite.mean()),
        autocorrelation_adjusted_ess_estimate=float(effective*reff),
        acceptable=bool(k<.7 and kish>1000 and effective*reff>400),
        scope='Kish ESS counts weighted draws, not independent HMC draws; reff correction uses the minimum source bulk ESS / draw count.')


def write_weighted(name,params,derived,weights,checks,extra=None):
    summaries={k:quantiles(v,weights) for k,v in {**params,**derived}.items()}
    result=dict(name=name,diagnostics=checks,posterior=summaries,**(extra or {}))
    save(OUT/'sensitivity'/f'{name}.json',result)
    np.savez_compressed(OUT/'sensitivity'/f'{name}_samples.npz',**params,**{f'derived_{k}':v for k,v in derived.items()},weights=weights)
    return result


def validate_weights():
    checks={}
    for path in sorted((OUT/'sensitivity').glob('*_samples.npz')):
        with np.load(path) as a:
            w=a['weights'];assert np.isfinite(w).all() and (w>=0).all() and abs(w.sum()-1)<1e-12
            checks[path.stem]=dict(finite_normalized_weights=True,sum=float(w.sum()),
                positive=int((w>0).sum()),samples_sha256=sha(path))
    for kind in ['BB','He']:
        with np.load(OUT/'sensitivity'/f'{kind}_transport_checks.npz') as a:lw=a['logweight']
        raw=np.exp(lw-lw.max());raw/=raw.sum()
        with np.load(OUT/'sensitivity'/f'full_{kind}_transport_samples.npz') as a:
            temp=a['t2'];qraw=quantiles(temp,raw);qsmooth=quantiles(temp,a['weights'])
            difference=max(abs(qraw[k]-qsmooth[k]) for k in ['q16','median','q84'])
            assert difference<1.,(kind,difference)
            checks['full_'+kind+'_transport_samples'].update(
                max_raw_vs_PSIS_16_50_84_temperature_difference_K=float(difference),
                range_K=[float(temp.min()),float(temp.max())])
    result=dict(checks=checks,passes=True,
        note='Validation of final importance weights, including checks after an ArviZ internal exponential-overflow warning in this run. All weights are finite and normalized; raw and PSIS spectral temperature quantiles agree within 1 K. No importance-sampling acceptance criterion is relaxed.')
    save(OUT/'sensitivity/numerical_validation.json',result)
    return result


def main():
    source=OUT/'full_DA';run=json.loads((source/'nuts_gpu_summary.json').read_text())
    assert run['status']=='complete' and run['diagnostics']['passes_scoped_thresholds']
    da=Likelihood(load_data(True),'DA');keys=da.transform.keys
    with np.load(source/'nuts_gpu_samples.npz') as a:params={k:a[k].ravel().copy() for k in keys}
    n=len(params['m2']);reff=min(1.,run['diagnostics']['min_bulk_ess']/n)
    source_hash=sha(source/'nuts_gpu_samples.npz');(OUT/'sensitivity').mkdir(exist_ok=True)
    def logdensity(like,p):
        c=like.components(p)
        return c['phot']+c['rv']+c['astrometry']+like.log_prior(p)
    logsource=batch(lambda p:logdensity(da,p),params,16)
    derived_da=batch(lambda p:model.derived(p,'DA'),params)
    report={}
    for kind in ['BB','He']:
        mapped=batch(lambda p:transport(p,kind),params)
        target={**params,'t2':mapped['temp']};like=Likelihood(da.data,kind)
        logtarget=batch(lambda p:logdensity(like,p),target,16)
        logw=np.where(mapped['valid'],logtarget-logsource+mapped['log_jacobian'],-np.inf)
        weight,checks=weight_summary(logw,reff)
        checks['max_relative_TESS_luminosity_transport_error']=float(np.max(abs(mapped['relative_flux_error'][mapped['valid']])))
        assert checks['max_relative_TESS_luminosity_transport_error']<1e-9
        drv=batch(lambda p:model.derived(p,kind),target)
        report[kind]=write_weighted('full_'+kind+'_transport',target,drv,weight,checks,
            dict(source_samples_sha256=source_hash,method='TESS luminosity preserving temperature map; full new epoch/photometric likelihood, log-uniform temperature prior and dTnew/dTDA Jacobian included.',
                cooling='Same thick-H CO cooling relation in all spectral variants; He is spectral-only sensitivity, not a thin-H evolution fit.'))
        np.savez_compressed(OUT/'sensitivity'/f'{kind}_transport_checks.npz',logweight=logw,**mapped)
        print(kind,checks,'T',report[kind]['posterior']['t2'],flush=True)
    # This is a conditional prior comparison, not evidence that the imported
    # stellar constraints are independent of the present observations.
    s=da.data['star'];oldmeans=[s['mass'],s['radius'],s['teff']];oldsigma=s['prior_sigma']
    archive_path=ROOT/'zenodo/tic272090787-self-lensing-binary/products/slb_paper/joint_v4/v02_results.json'
    literature=json.loads(archive_path.read_text())['meta']
    for name,which in [('tight_MR',[0,1]),('tight_MRT',[0,1,2])]:
        newmeans=[literature['M1_broad'][0],literature['R1'][0],5575.]
        newsigma=[literature['M1_broad'][1],literature['R1'][1],56.];pkeys=['m1','r1','t1'];logw=np.zeros(n)
        for j in which:
            x=params[pkeys[j]];logw+=-.5*((x-newmeans[j])/newsigma[j])**2+.5*((x-oldmeans[j])/oldsigma[j])**2
        weight,checks=weight_summary(logw,reff)
        report[name]=write_weighted(name,params,derived_da,weight,checks,
            dict(source_samples_sha256=source_hash,literature_metadata_sha256=sha(archive_path),changed_priors={pkeys[j]:dict(mean=newmeans[j],sigma=newsigma[j]) for j in which},
                interpretation='Illustrative replacement by Zenodo stellar-prior widths/means; no SED or FEROS likelihood imported. Not an independent replication of that analysis.'))
        print(name,checks,'M2',report[name]['posterior']['m2'],flush=True)
    # Wider QLP amplitude calibration: exact prior-ratio importance weights.
    q=params['log_qlp_signal_scale'];logw=-.5*(q/.2)**2+.5*(q/.1)**2
    weight,checks=weight_summary(logw,reff)
    report['qlp_scale_20percent']=write_weighted('qlp_scale_20percent',params,derived_da,weight,checks,
        dict(source_samples_sha256=source_hash,interpretation='QLP log signal-scale prior widened from sigma=0.10 to 0.20.'))
    # The OU time scale is weakly identified over two-day windows. Transport
    # BOTH tau and amplitude so the short-lag structure function A^2/tau and
    # its prior are unchanged. The push-forward priors cover the transformed
    # support exactly; no unsupported upper-tail extrapolation is performed.
    # This is a defined alternative prior, not an upper-bound-only extension.
    factor=5.;shifted={k:v.copy() for k,v in params.items()}
    for stem in ['red','qlp_red']:
        shifted['log_'+stem+'_tau']+=np.log(factor)
        shifted['log_'+stem+'_amp']+=.5*np.log(factor)
    logratio=batch(lambda p:jnp.sum(da.phot_loglikes({**p,
        'log_red_tau':p['log_red_tau']+jnp.log(factor),
        'log_red_amp':p['log_red_amp']+.5*jnp.log(factor),
        'log_qlp_red_tau':p['log_qlp_red_tau']+jnp.log(factor),
        'log_qlp_red_amp':p['log_qlp_red_amp']+.5*jnp.log(factor)}))-jnp.sum(da.phot_loglikes(p)),params,16)
    weight,checks=weight_summary(logratio,reff)
    report['longer_ou_matched_diffusion']=write_weighted('longer_ou_matched_diffusion',shifted,derived_da,weight,checks,
        dict(source_samples_sha256=source_hash,
            prior_mapping='tau_new=5*tau_old and amplitude_new=sqrt(5)*amplitude_old for PDCSAP and QLP. Log-tau support changes from 0.02–2 to 0.1–10 days; amplitude half-normal scales and bounds are scaled by sqrt(5). This preserves the prior on short-lag A^2/tau.',
            method='Exact push-forward prior mapping: prior densities and transformation Jacobian cancel. Importance weights are the complete changed photometric likelihood ratio; other likelihood terms are invariant.',
            interpretation='Sensitivity to longer correlation times at the same short-lag noise prior; not an extension of only the time-scale upper bound.'))
    save(OUT/'sensitivity/overview.json',{k:dict(diagnostics=v['diagnostics'],posterior={x:v['posterior'][x] for x in ['m2','rwd_solar','t2','period','secondary_depth_ppm']}) for k,v in report.items()})
    validate_weights()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only',action='store_true');args=parser.parse_args()
    if args.validate_only:print(json.dumps(validate_weights(),indent=2))
    else:main()
